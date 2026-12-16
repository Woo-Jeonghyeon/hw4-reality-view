"""Fit a road Gaussian field, track the leading truck, render a local 5s shot.

Dependencies: numpy, scipy, opencv-python, moderngl, glcontext, imageio-ffmpeg.
Run splat_depth.py first. Camera dimensions and offsets are estimated.
"""
import csv
import argparse
import json
from functools import lru_cache
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.ndimage import gaussian_filter1d
from gaussian_view import Renderer, pack, WIDTH, HEIGHT
from chase_car import Vehicle
from render_hw4_chase import RIG

ROOT=Path(__file__).resolve().parent/"tesla_hw4"
SCENE=ROOT/"gaussian_scene"
CACHE=SCENE/"observations"
CAMS=("front","left_pillar","right_pillar","left_repeater","right_repeater")
SEQS=np.arange(372,552,2)
U,V=np.meshgrid(np.arange(640,dtype='f'),np.arange(416,dtype='f'))
MODELS={}


@lru_cache(None)
def optics(cam):
    from refit_hw4_public import CENTER, rays
    model=MODELS[cam]
    pixels=np.stack((U,V),-1)
    z=1-model[5]*np.sum(((pixels-CENTER)/model[0])**2,axis=-1)
    if np.min(z)<.01:
        raise ValueError(f"{cam} requires a non-axial depth model")
    directions=(rays(model,pixels)/z[...,None]).astype('f')
    return directions,np.array([*model[6:8],model[4]],dtype='f')


@lru_cache(28)
def picture(cam,seq):
    return cv2.imread(str(CACHE/cam/f"{seq}.jpg"))


def trajectory():
    with (ROOT/"chase_motion.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if int(r['frame_seq_no'])>=372]
    pos=np.zeros(2)
    out={}
    for r in rows:
        seq=int(r['frame_seq_no'])
        ang=np.deg2rad(float(r['heading_change_deg']))
        speed=float(r['vehicle_speed_mps'])
        rot=np.array([[np.cos(ang),np.sin(ang)],[-np.sin(ang),np.cos(ang)]])
        if out: pos+=rot[:,1]*speed/36
        out[seq]=pos.copy(),rot
    return out


def camera(cam):
    x,y,h,yaw,f,v,c=RIG[cam]
    a=np.deg2rad(yaw)
    return x,y,h,np.cos(a),np.sin(a),f*640/480,v*416/311,c*640/480


@lru_cache(35)
def key(cam,seq):
    q=np.load(CACHE/cam/f"{seq}.npy").astype('f')
    q=cv2.resize(q,(640,416),interpolation=cv2.INTER_CUBIC)
    _,_,h,_,_,f,v,_=camera(cam)
    # Fit inverse-depth scale on road strips, robust to vehicles in some strips.
    ys=np.arange(270,379,7)
    qs=np.array([np.median(q[k,145:495]) for k in ys])
    target=(ys-v)/(f*h)
    if MODELS:
        rays,origin=optics(cam)
        target=np.median(-rays[ys,145:495,2]/origin[2],axis=1)
    slope,intercept=np.polyfit(qs,target,1)
    slope=np.clip(slope,.012,.35)
    intercept=np.median(target-slope*qs)
    return np.clip(q*slope+intercept,1/110,1/.55).astype('f')


def nearest_key(cam,seq):
    keys=KEYS[cam]
    return int(keys[np.argmin(abs(keys-seq))])


def depth(cam,seq):
    k=nearest_key(cam,seq)
    d=key(cam,k)
    if k==seq: return d
    curr=cv2.resize(cv2.cvtColor(picture(cam,seq),cv2.COLOR_BGR2GRAY),(320,208))
    prev=cv2.resize(cv2.cvtColor(picture(cam,k),cv2.COLOR_BGR2GRAY),(320,208))
    flow=cv2.calcOpticalFlowFarneback(curr,prev,None,.5,3,17,2,5,1.1,0)
    flow=cv2.resize(flow,(640,416))*2
    return cv2.remap(d,U+flow[:,:,0],V+flow[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def box(seq):
    # Rear/side silhouette key boxes marked on this five-second source clip.
    times=[372,408,444,480,516,550]
    anchors=np.array([[-8,115,87,205],[91,118,162,196],[210,120,268,188],
                      [228,128,278,187],[230,130,275,183],[234,132,274,181]])
    return np.array([np.interp(seq,times,col) for col in anchors.T])*640/480


def measure_truck(seq):
    l,t,r,b=box(seq)
    inv=depth('front',seq)
    region=inv[int(t+7):int(b-12),max(0,int(l+7)):int(r-5)]
    _,cy,h,_,_,f,v,cx=camera('front')
    dm=1/max(.015,np.median(region))
    if MODELS:
        rays,origin=optics('front')
        ray=rays[round(b),max(0,round((l+r)/2))]
        contact=origin[2]/max(.008,-ray[2])
        return origin[:2]+ray[:2]*np.clip(.65*dm+.35*contact,6,60)
    contact=f*h/max(6,b-v)
    z=float(np.clip(.65*dm+.35*contact,6,60))
    return ((l+r)*.5-cx)*z/f,z+cy


def field(cam,seq,step,truck=None):
    pic=picture(cam,seq)
    sx,sy,h,ca,sa,f,vy,cx=camera(cam)
    inv=depth(cam,seq)
    d=1/inv
    if MODELS:
        rays,origin=optics(cam)
        sx,sy,h=origin
        f=MODELS[cam][0]
        below=-rays[:,:,2]*f
    else:
        below=V-vy
    # Weak parallax prior for the distant skyline; suppress unstable relative
    # depth changes on sky/tree boundaries without flattening the near truck.
    far=np.clip((d-16)/20,0,1)*np.clip((8-below)/32,0,1)
    d=(1-.73*far)*d+.73*far*75
    ground_inv=below/(h*f)
    dz=h-below*d/f
    floor=(abs(dz)<.36)&(below>13)
    if cam=='front' and truck is not None:
        l,t,r,b=box(seq)
        mask=(U>=max(0,l))&(U<=r)&(V>=t)&(V<=b)&(abs(d-(truck[1]-sy))<max(4,truck[1]*.32))
        d[mask]=.25*d[mask]+.75*(truck[1]-sy)
        floor[mask]=False
    d[floor]=1/np.maximum(.005,ground_inv[floor])
    sl=np.s_[step//2::step,step//2::step]
    d=d[sl];u=U[sl];v=V[sl]
    if MODELS:
        p=origin+rays[sl]*d[...,None]
    else:
        lateral=(u-cx)*d/f
        p=np.stack((sx+ca*lateral+sa*d,sy-sa*lateral+ca*d,h+(vy-v)*d/f),-1)
    is_ground=floor[sl]
    p[:,:,2]=np.where(is_ground,0,p[:,:,2])
    # Splat tangents follow the depth surface; limit footprints at discontinuities.
    a=np.gradient(p,axis=1); b=np.gradient(p,axis=0)
    size=step*d/f
    for axis,limit in ((a,2.1),(b,4.2)):
        axis*=np.minimum(1,limit*size/np.maximum(.0001,np.linalg.norm(axis,axis=-1)))[...,None]
        axis*=1.02
    color=pic[sl][:,:,::-1].astype('f')/255
    edge=np.minimum(u,639-u)
    alpha=.98*np.clip((edge-3)/22,0,1)
    if cam!='front':
        # Discard extreme side-camera edges and near-body reflections.
        alpha*=np.clip((v-7)/16,0,1)*np.clip((390-v)/22,0,1)
        alpha*=np.clip((d-1.10)/.7,0,1)
    valid=(alpha>.01)&(p[:,:,2]>-.75)
    return p,a,b,color,alpha,valid,is_ground


def fit_road(poses):
    points,colors=[],[]
    for seq in SEQS[::5]:
        pos,rot=poses[seq]
        for cam in CAMS:
            p,_,_,c,_,valid,floor=field(cam,seq,7)
            ok=valid&floor&(np.linalg.norm(p[:,:,:2],axis=-1)<31)
            xy=p[ok,:2]@rot.T+pos
            points.append(xy);colors.append(c[ok])
    xy=np.concatenate(points); rgb=np.concatenate(colors)
    spacing=.12
    origin=xy.min(0)-.5
    coords=(xy-origin)/spacing
    ij=np.floor(coords).astype(int)
    wh=ij.max(0)+3
    offsets=np.array([[0,0],[0,1],[1,0],[1,1]])
    corners=ij[:,None,:]+offsets
    ids=corners[:,:,0]*wh[1]+corners[:,:,1]
    weights=np.exp(-.5*np.sum((corners-coords[:,None,:])**2,axis=2)/.61**2)
    weights/=weights.sum(1,keepdims=True)
    n=int(wh.prod())
    def scatter(w,val):
        return np.stack([np.bincount(ids.ravel(),(w*val[:,k,None]).ravel(),minlength=n) for k in range(3)],1)
    mass=np.bincount(ids.ravel(),weights.ravel(),minlength=n)
    scale=np.maximum(mass,.0001)[:,None]
    color=scatter(weights,rgb)/scale
    # Optimize appearance coefficients against multi-frame RGB observations.
    for _ in range(8):
        prediction=np.sum(color[ids]*weights[:,:,None],axis=1)
        error=np.clip(rgb-prediction,-.12,.12)
        color+=.75*scatter(weights,error)/scale
    ix=np.nonzero(mass>.08)[0]
    pt=np.zeros((len(ix),3),'f')
    pt[:,:2]=origin+spacing*np.array(np.unravel_index(ix,wh)).T
    pt[:,2]=-.055
    g=pack(pt,[spacing*.82,0,0],[0,spacing*.82,0],np.clip(color[ix],0,1),.97)
    print("Fitted road Gaussians",len(g),"RGB observations",len(xy),flush=True)
    return g


def to_local(ground,pos,rot):
    sel=np.sum((ground[:,:2]-pos)**2,axis=1)<65**2
    g=ground[sel].copy()
    g[:,:2]=(g[:,:2]-pos)@rot
    for i in (3,6):
        g[:,i:i+2]=g[:,i:i+2]@rot
    # Soft contact shadow, fixed to the ego model.
    shadow=np.exp(-((g[:,0]/1.12)**4+(g[:,1]/2.43)**4))
    g[:,9:12]*=(1-.38*shadow[:,None])
    return g


def main(calibration=None, parameter_set="model"):
    global KEYS, SCENE, MODELS
    if calibration:
        calibration_doc=json.loads(Path(calibration).read_text())
        models=calibration_doc["cameras"]
        MODELS={cam:np.array(models[cam][parameter_set]) for cam in CAMS}
        SCENE=ROOT/("gaussian_public_refit" if parameter_set=="model" else "gaussian_previous_fit")
        if parameter_set=="model" and "cross_camera_train_observations" in calibration_doc:
            SCENE=ROOT/"gaussian_overlap_refit"
        SCENE.mkdir(exist_ok=True)
    KEYS={c:np.array(sorted(int(p.stem) for p in (CACHE/c).glob("*.npy"))) for c in CAMS}
    poses=trajectory()
    world_tracks=[]
    for seq in SEQS:
        pos,rot=poses[seq]
        world_tracks.append(np.asarray(measure_truck(seq))@rot.T+pos)
    world_tracks=gaussian_filter1d(world_tracks,2,axis=0,mode='nearest')
    np.savetxt(SCENE/"lead_track.csv",np.c_[SEQS,world_tracks],delimiter=',',
               header='frame_seq_no,estimated_world_x_m,estimated_world_y_m',comments='')
    road=fit_road(poses)
    np.savez_compressed(SCENE/"road_gaussians.npz",gaussians=road)
    renderer=Renderer()
    hero=Vehicle(renderer.ctx,ROOT/"models"/"CarConcept.glb")
    # Background observations from different positions fill disocclusions.
    background={}
    for seq in SEQS[::10]:
        pos,rot=poses[seq]
        p,a,b,c,alpha,valid,_=field("front",seq,4)
        l,t,r,bot=box(seq)
        u,v=U[2::4,2::4],V[2::4,2::4]
        valid&=~((u>l-5)&(u<r+5)&(v>t-5)&(v<bot+5))
        valid&=p[:,:,1]>5
        g=pack(p[valid],a[valid]*1.25,b[valid]*1.25,c[valid],alpha[valid])
        g[:,:2]=g[:,:2]@rot.T+pos
        for k in (3,6): g[:,k:k+2]=g[:,k:k+2]@rot.T
        background[seq]=g
    print("Render device",renderer.ctx.info["GL_RENDERER"],flush=True)
    out=ROOT/("hw4_gaussian_public_refit_5s.mp4" if MODELS else "hw4_gaussian_chase_5s.mp4")
    if MODELS and parameter_set=="previous":
        out=ROOT/"hw4_gaussian_previous_fit_5s.mp4"
    if SCENE.name=="gaussian_overlap_refit":
        out=ROOT/"hw4_gaussian_overlap_refit_5s.mp4"
    ff=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y',
        '-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}','-r','18','-i','-',
        '-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p',
        '-metadata','title=HW4 | Gaussian chase view',
        '-metadata','comment=Driving footage: cfahlgren1/tesla-fsd-drive-5min (CC BY 4.0). Car Concept: Eric Chadwick, Darmstadt Graphics Group GmbH (2024), CC BY 4.0. Reconstructed camera view, custom shading.',
        '-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    try:
        for i,seq in enumerate(SEQS):
            pos,rot=poses[seq]
            tr=(world_tracks[i]-pos)@rot
            groups=[to_local(road,pos,rot)]
            for cam in CAMS:
                if not (CACHE/cam/f"{seq}.jpg").exists(): continue
                p,a,b,c,alpha,valid,floor=field(cam,seq,2 if cam=="front" else 4,tr)
                if cam!="front":
                    # Prefer the front reconstruction in the common central frustum.
                    ratio=abs(p[:,:,0]) / np.maximum(.01,p[:,:,1]-1.4)
                    alpha*=np.where(p[:,:,1]>1.5,np.clip((ratio-.58)/.16,0,1),1)
                shadow=np.exp(-((p[:,:,0]/1.13)**4+(p[:,:,1]/2.5)**4))
                c*=np.where(floor,1-.42*shadow,1)[...,None]
                valid&=alpha>.015
                groups.append(pack(p[valid],a[valid],b[valid],c[valid],alpha[valid]))
            scene=np.vstack(groups)
            if i==45: np.savez_compressed(SCENE/"midframe_gaussians.npz",gaussians=scene)
            phase=i/(len(SEQS)-1)
            eye=np.array([1.18-.52*phase,-7.7,3.65+.12*phase])
            aim=np.array([0.,6.8,.54])
            neighbors=sorted(background,key=lambda other:abs(other-seq))
            bg=np.vstack([background[k] for k in neighbors if abs(k-seq)>=16][:3]).copy()
            bg[:,:2]=(bg[:,:2]-pos)@rot
            for k in (3,6): bg[:,k:k+2]=bg[:,k:k+2]@rot
            hero.environment(picture("front",seq))
            im=renderer.draw(scene,eye,aim,737.,bg,hero)
            missing=np.max(np.abs(im.astype('int16')-np.array([143,158,166])),axis=2)<=2
            if missing.any():
                small=cv2.resize(im,(WIDTH//2,HEIGHT//2))
                m=cv2.resize(missing.astype('uint8'),(WIDTH//2,HEIGHT//2))
                repaired=cv2.resize(cv2.inpaint(small,m,4,cv2.INPAINT_TELEA),(WIDTH,HEIGHT))
                im[missing]=repaired[missing]
            # Gentle contrast curve applied uniformly to rendered pixels.
            lut=np.clip((np.arange(256)/255-.46)*1.09+.47,0,1)
            im=cv2.LUT(im,np.uint8(255*lut))
            ff.stdin.write(im.tobytes())
            if i in (0,45,89):
                cv2.imwrite(str(SCENE/f"render_{i:02}.jpg"),im[:,:,::-1])
            if i%25==0: print("rendered",i+1,"of",len(SEQS),flush=True)
    finally:
        ff.stdin.close()
        if ff.wait(): raise RuntimeError("H.264 encode failed")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--calibration",type=Path)
    parser.add_argument("--parameter-set",choices=("model","previous"),default="model")
    args=parser.parse_args()
    main(args.calibration,args.parameter_set)
