"""Replace the observed pickup in the existing chase shot, preserving the other layers."""
import argparse
import csv
import json
from functools import lru_cache
import cv2
import numpy as np
import render_hw4_sides as side
import fit_hw4_gaussians as gs
from pickup_track import BOXES, CAMERAS, OUT, POSES, fit, pose, project, source_mask
from pickup_mesh import PickupRenderer

H,W=side.H,side.W
Y,X=np.indices((H,W),dtype="f")
def camera(i):
    eye=np.array([1.18-.52*i/89,-7.7,3.65+.12*i/89])
    f=np.array([0,6.8,.54])-eye;f/=np.linalg.norm(f)
    r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r)
    return eye,np.array([r,np.cross(r,f),f])

@lru_cache(128)
def matte(cam,s):
    return cv2.cvtColor(source_mask(cam,s)*255,cv2.COLOR_GRAY2BGR)

def base_matte(s,eye,view):
    mask=np.zeros((H,W),np.uint8)
    for c in ("left_pillar","left_repeater"):
        keep=source_mask(c,s)[2::4,2::4].astype(bool)
        if not np.any(keep):continue
        p,*_,valid,floor=gs.field(c,s,4)
        q=(p-eye)@view.T
        select=keep&valid&(q[:,:,2]>1)
        pts=q[select]
        uv=np.rint([W/2,H/2]+pts[:,:2]/pts[:,2,None]*[737,-737]).astype(int)
        inside=(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)
        mask[uv[inside,1],uv[inside,0]]=255
    return cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)))

def influence(s,i,ids,eye,view):
    base=base_matte(s,eye,view)
    # Both the proxy's inverse lookup and the surface rasterizer sample the same
    # object-ID textures through the original geometry and original blend weights.
    original,_=side.assemble(ids,POSES,i,cv2.cvtColor(base,cv2.COLOR_GRAY2BGR))
    mask=np.uint8(original[:,:,0]>9)*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour)>140:
            cv2.drawContours(mask,[cv2.convexHull(contour)],-1,255,-1)
    return cv2.GaussianBlur(cv2.dilate(mask,np.ones((13,13),np.uint8)),(15,15),3.7)

def prepare_rear():
    directory=OUT/"back"
    directory.mkdir(exist_ok=True)
    with (gs.ROOT/"chase_frame_map.csv").open() as stream:
        index={int(r["frame_seq_no"]):int(r["frame_index"]) for r in csv.DictReader(stream) if r["camera"]=="back"}
    cap=cv2.VideoCapture(str(gs.ROOT/"videos/clip_00/back.mp4"))
    prev=-2
    for s in gs.SEQS:
        path=directory/f"{s}.jpg"
        if path.exists():continue
        ix=index[s]
        if prev<0:cap.set(cv2.CAP_PROP_POS_FRAMES,ix)
        else:
            for _ in range(ix-prev-1):cap.grab()
        ok,img=cap.read()
        if not ok:raise EOFError(("back",ix))
        cv2.imwrite(str(path),cv2.resize(img,(800,520),interpolation=cv2.INTER_AREA))
        prev=ix
    cap.release()

@lru_cache(164)
def reference(cam,s):
    if cam=="back":
        return cv2.imread(str(OUT/"back"/f"{s}.jpg")),np.zeros((416,640),np.uint8)
    img=side.texture(cam,s)
    img=cv2.resize(img,(800,520),interpolation=cv2.INTER_AREA)
    mask=source_mask(cam,s).copy()
    if cam in BOXES:
        b=np.array(BOXES[cam]);coords=[np.interp(s,b[:,0],v) for v in b[:,1:].T]
        if b[0,0]<=s<=b[-1,0]:
            l,t,r,bot=np.rint(np.array(coords)/.5625).astype(int)
            cv2.rectangle(mask,(l-8,t-8),(r+8,bot+7),1,-1)
    return img,mask

def clean_pixels(s,eye,view,mask,base):
    y,x=np.where(mask>0)
    if not len(x):return base.copy()
    ray=np.column_stack(((x-(W-1)/2)/737,((H-1)/2-y)/737,np.ones(len(x))))@view
    distance=np.minimum(75/np.maximum(.01,np.linalg.norm(ray[:,:2],axis=1)),eye[2]/np.maximum(.001,-ray[:,2]))
    target=eye+ray*distance[:,None]
    pos,axes=POSES[s]
    world=target[:,:2]@axes.T+pos
    rgb=[];weights=[]
    for k in sorted(set([int(np.clip(s+d,372,550)) for d in (0,-6,6,-18,18,-32,32,-50,50,-72,72)])):
        origin,rot=POSES[k]
        p=np.column_stack(((world-origin)@rot,target[:,2]))
        for c in ("left_pillar","front","left_repeater","back"):
            m=CAMERAS[c];uv,z=project(m,p)
            good=(z>1)&(uv[:,0]>9)&(uv[:,0]<631)&(uv[:,1]>13)&(uv[:,1]<381)
            if np.count_nonzero(good)<10:continue
            ids=np.flatnonzero(good)
            u,v=np.rint(uv[ids]).astype(int).T
            img,truck=reference(c,k)
            available=truck[v,u]==0
            if c=="back":
                available&=v<330
            if c=="front":
                l,t,r,b=gs.box(k)
                available&=~((u>=l-8)&(u<=r+8)&(v>=t-6)&(v<=b+5))
            # Reject sources where foreground depth occludes the candidate ground.
            if c=="left_pillar":
                geom=side.geometry(c,k,True)[1]
                obs=geom[np.clip((v-1)//3,0,geom.shape[0]-1),np.clip((u-1)//3,0,geom.shape[1]-1)]
                available&=~((obs<.75*z[ids])&(obs<25))
            edge=np.minimum.reduce([u-8,632-u,(v-8)*2,385-v])
            score=np.clip(edge/45,.04,1)*np.exp(-abs(k-s)/52)*np.where(c=="left_pillar",1.,.78)
            colors=np.zeros((len(x),3),np.uint8);wt=np.zeros(len(x),'f')
            # cv2.remap limits destination dimensions to 32766 in each axis.
            mx=(uv[ids,0]+.5)*1.25-.5;my=(uv[ids,1]+.5)*1.25-.5
            for a in range(0,len(ids),24000):
                sl=slice(a,a+24000)
                colors[ids[sl]]=cv2.remap(img,mx[sl].astype('f').reshape(-1,1),my[sl].astype('f').reshape(-1,1),cv2.INTER_LINEAR)[:,0]
            wt[ids]=score*available
            rgb.append(colors);weights.append(wt)
    out=base.copy()
    if not rgb:return out
    colors=np.array(rgb);weight=np.array(weights)
    filled=np.zeros((H,W),np.uint8)
    for a in range(0,len(x),8192):
        sl=slice(a,a+8192)
        col=colors[:,sl].astype('f');wt=weight[:,sl]
        # A robust reference suppresses moving cars in temporally adjacent photos.
        luminance=col@np.array([.114,.587,.299],dtype='f')
        order=np.argsort(luminance,axis=0)
        sw=np.take_along_axis(wt,order,axis=0)
        med_rank=np.argmax(np.cumsum(sw,axis=0)>=sw.sum(0)*.5,axis=0)
        idx=order[med_rank,np.arange(len(med_rank))]
        med=col[idx,np.arange(len(idx))]
        wt=wt*np.exp(-np.mean(abs(col-med),axis=2)/10)
        best=wt.argmax(axis=0);j=np.arange(len(best))
        good=wt[best,j]>.0001
        out[y[sl][good],x[sl][good]]=side.LUT[col[best,j].astype('uint8')[good]]
        filled[y[sl][good],x[sl][good]]=255
    holes=np.uint8((mask>12)&(filled==0))
    if np.any(holes):out=cv2.inpaint(out,holes,4,cv2.INPAINT_TELEA)
    alpha=mask[y,x,None].astype('f')/255
    out[y,x]=np.rint(base[y,x]*(1-alpha)+out[y,x]*alpha).astype('uint8')
    return out

def render(i,s,base,params,mesh,ids):
    eye,view=camera(i)
    xy,orient=pose(params,s)
    center=np.r_[xy,params[7]-.414]
    rgba=mesh.draw(center,orient,eye,view,s)
    # Behind the chase camera after the pass; preserve the original remainder.
    if i>39 and not np.any(rgba[:,:,3]):return base,0,0
    mask=influence(s,i,ids,eye,view)
    # The foreground ego vehicle is nearer than the pickup throughout this pass.
    # Earlier compositing protects its silhouette; do not replace it with a plate.
    clean=clean_pixels(s,eye,view,mask,base)
    # Contact shadow is projected with the same pose and the same chase camera.
    t=np.arange(64)*2*np.pi/64
    outline=np.column_stack((1.08*np.cos(t),2.78*np.sin(t)))@orient+xy
    pts=(np.column_stack((outline,np.full(len(t),center[2]+.022)))-eye)@view.T
    if np.min(pts[:,2])>.6 and np.any(rgba[:,:,3]):
        uv=np.rint([W/2,H/2]+pts[:,:2]/pts[:,2,None]*[737,-737]).astype("i4")
        shadow=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(shadow,uv,255,cv2.LINE_AA)
        shadow=cv2.GaussianBlur(shadow,(0,0),4)/255
        clean=np.uint8(clean*(1-.25*shadow[:,:,None]))
    alpha=rgba[:,:,3:].astype('f')/255
    # Supersampled transparent pixels already contain premultiplied RGB.
    out=np.uint8(np.clip(clean*(1-alpha)+rgba[:,:,2::-1],0,255))
    return out,int(np.count_nonzero(alpha)),int(np.count_nonzero(mask>128))

def main(probe):
    side.setup(use_parallax=True);cv2.setNumThreads(2);prepare_rear()
    params,metrics=fit()
    mesh=PickupRenderer(params)
    ids=side.SurfaceRenderer(matte,mesh.ctx)
    cap=cv2.VideoCapture(str(gs.ROOT/"hw4_chase_side_detail_5s.mp4"))
    if not cap.isOpened():raise OSError("source render unavailable")
    writers=[] if probe else [side.writer(gs.ROOT/"hw4_pickup_object_5s.mp4",f"{W}x{H}"),
                              side.writer(gs.ROOT/"hw4_pickup_comparison_5s.mp4","1440x438")]
    rows=[]
    try:
        for i,s in enumerate(gs.SEQS):
            ok,base=cap.read()
            if not ok:raise EOFError(i)
            if probe and i not in (0,9,17,24,30,36,42,89):continue
            out,vehicle,removed=render(i,int(s),base,params,mesh,ids)
            rows.append(dict(frame=i,model_pixels=vehicle,plate_pixels=removed))
            if i in (0,9,17,24,30,36,42):cv2.imwrite(str(OUT/f"result_{i:02}.jpg"),out)
            if i%10==0 or probe:print(rows[-1],flush=True)
            if writers:
                writers[0].stdin.write(out.tobytes())
                panels=[]
                for title,im in [("Previous reconstruction",base),("Tracked pickup mesh",out)]:
                    head=np.full((33,720,3),31,np.uint8)
                    cv2.putText(head,title,(12,23),0,.60,(238,238,238),1,cv2.LINE_AA)
                    panels.append(np.vstack((head,cv2.resize(im,(720,405),interpolation=cv2.INTER_AREA))))
                writers[1].stdin.write(np.hstack(panels).tobytes())
    finally:
        cap.release()
        for w in writers:
            w.stdin.close()
            if w.wait():raise RuntimeError("encoder failed")
    (OUT/("probe_metrics.json" if probe else "render_metrics.json")).write_text(json.dumps(dict(track=metrics,frames=rows),indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--probe",action="store_true")
    main(parser.parse_args().probe)
