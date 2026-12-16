"""Compare the same transparent WebGL road/GS pass over black and over a three-camera panorama."""
from pathlib import Path
import json,sys,subprocess
from collections import deque
import cv2,numpy as np, duckdb
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0,str(Path.cwd()))
from hw4_fixed_calibration import physical_models
from hw4_frame_tracking import Reader,project

cv2.setNumThreads(2)
root=Path('tesla_hw4')
work=Path('.orbit-review')
fixed=root/'gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/fixed_calibration'
out=fixed/'panorama_road'
out.mkdir(exist_ok=True)
tl=json.loads((fixed/'playback_30.js').read_text().split('=',1)[1].strip().rstrip(';'))
assert tl['sourceSeq']==json.loads((work/'pano-road-seq.json').read_text())
CAMS=('front','left_pillar','right_pillar')
K=physical_models()
H,W=186,640
R=85.
F=180/np.tan(np.deg2rad(25))
tilt,elev=np.deg2rad([11.6,16.9])
eye=np.array([-.42,-16.2*np.cos(elev),.8+16.2*np.sin(elev)])
yy,xx=np.indices((H,W))
u,v=(xx-319.5)/F,(yy-179.5)/F
ray=np.stack([u,np.cos(tilt)-v*np.sin(tilt),-np.sin(tilt)-v*np.cos(tilt)],-1)
aa=(ray[:,:,:2]**2).sum(2);bb=ray[:,:,:2]@eye[:2]
t=(np.sqrt(bb**2+aa*(R**2-eye[:2]@eye[:2]))-bb)/aa
# Intersect the cylinder at distance and the ground where it is hit first.
plane=-eye[2]/np.minimum(ray[:,:,2],-.000001)
world=eye+np.minimum(t,plane)[:,:,None]*ray
distance=np.linalg.norm(world[:,:,:2],axis=-1)
def ramp(x):
    a=np.clip(x,0,1)
    return a*a*(3-2*a)
weight=ramp((distance-15)/12).astype('f')
clear=np.array([19,16,14],'f')
delta=np.array([255,0,255],'f')-clear
def remap(im,grid,nearest=False):
    return cv2.remap(im,grid,None,cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)

# Calibrated cylindrical atlas. Its angular extent also includes observations
# outside the displayed frustum, to support later frames during a turn.
scale=470
pw,ph=1120,218
ph0=165
py,px=np.indices((ph,pw))
az=(px-(pw-1)/2)/scale
tan_alt=(ph0-py)/scale
shell=np.stack([R*np.sin(az),R*np.cos(az),1.6+R*tan_alt],-1)
def uv_pano(x,y,z):
    return np.stack([np.arctan2(x,y)*scale+(pw-1)/2,ph0-(z-1.6)*scale/np.maximum(.01,np.hypot(x,y))],-1).astype('f')
grid=uv_pano(*world.transpose(2,0,1))
maps={}
for name in CAMS:
    uv,z=project(K[name],shell)
    ux,uy=uv.transpose(2,0,1)
    valid=(z>1)&(ux>=1)&(uy>=1)&(ux<638)&(uy<414)
    edge=np.minimum.reduce([ux-1,638-ux,uy-1,414-uy])
    ok=np.flatnonzero(valid.any(0))
    sl=np.s_[:,ok.min():ok.max()+1]
    maps[name]=sl,uv[sl].astype('f'),valid[sl],edge[sl]
veh=json.loads((root/'vehicle_tracks20_contact/traffic_masks.json').read_text())
def inputs():
    rows=duckdb.sql("select camera,frame_seq_no,frame_index from read_parquet(?) where clip_id='clip_00'",params=[str(root/'data/camera_frames.parquet')]).fetchall()
    return {cam:Reader(cam,{s:i for n,s,i in rows if n==cam}) for cam in CAMS}
def sources(reader,seq):
    pictures=[]
    for cam in CAMS:
        im=reader[cam].read(seq)
        labels=cv2.imread(str(work/'raw-camera-classes'/f'{cam}_{seq}.png'),0)
        assert labels.shape==im.shape[:2]
        dynamic=np.zeros_like(labels)
        for det in veh[cam].get(str(seq),veh[cam].get(str(seq-1),[])):
            x0,y0,x1,y1=det['box']
            if x1-x0>23 or y1-y0>23:cv2.fillPoly(dynamic,[np.int32(det['poly'])],255)
        dynamic=cv2.dilate(dynamic,np.ones((5,5),'u1'))
        labels[dynamic!=0]=254
        pictures.append((im,labels))
    return pictures

class Panorama:
    def __init__(self):
        self.hist=deque(maxlen=24)
        self.adjust=np.zeros((3,3),'f')
    def observed(self,pictures):
        pano=np.zeros((ph,pw,3),'u1');kind=np.full((ph,pw),255,'u1')
        owner=np.zeros((ph,pw),'u1')
        for j,(cam,(im,lab)) in enumerate(zip(CAMS,pictures)):
            sl,m,ok,edge=maps[cam]
            color=remap(im,m); cls=remap(lab,m,True)
            good=ok&(cls!=254)&(color.max(2)>8)&(owner[sl]==0)
            sky=good&(cls==2)&(m[:,:,1]<180)&(color.min(2)>86)
            if sky.sum()>200:
                avg=cv2.mean(color,mask=sky.astype('u1'))[:3]
                if j==0:self.reference=np.array(avg)
                elif hasattr(self,'reference'):
                    self.adjust[j]+=.12*(np.clip(self.reference-avg,-20,20)-self.adjust[j])
            if j:
                s=(.28+.72*ramp((color.mean(2)-56)/70))[:,:,None]
                color=np.clip(color+self.adjust[j]*s,0,255).astype('u1')
            pano[sl][good]=color[good];kind[sl][good]=cls[good];owner[sl][good]=j+1
        return pano,kind,owner

    def draw(self,k,pictures,pose):
        pano,kind,owner=self.observed(pictures)
        xy=pose[:2];yaw=pose[2]
        # Inverse-warp only gaps. Never make a historical fill a new observation.
        pic=remap(pano,grid);src=remap(owner,grid,True);cls=remap(kind,grid,True)
        valid=src>0
        hist=np.zeros_like(valid)
        wanted=(~valid)&(weight>0)
        y,x=np.where(wanted)
        for old,oldkind,oldpose in reversed(self.hist):
            if not len(x):break
            dx,dy=xy-oldpose[:2]
            if dx*dx+dy*dy>53**2:break
            a=yaw-oldpose[2];c,s=np.cos(a),np.sin(a)
            q=world[y,x]
            ca,sa=np.cos(oldpose[2]),np.sin(oldpose[2])
            x0=c*q[:,0]+s*q[:,1]+ca*dx-sa*dy
            y0=-s*q[:,0]+c*q[:,1]+sa*dx+ca*dy
            uv=uv_pano(x0,y0,q[:,2])
            ix,iy=np.rint(uv).astype('i4').T
            ok=(ix>=1)&(iy>=1)&(ix<pw-1)&(iy<ph-1)&(y0>0)
            idx=np.flatnonzero(ok)
            types=oldkind[iy[idx],ix[idx]]
            idx=idx[~np.isin(types,[255,254,12,20,76,80,83,102,127])]
            if not len(idx):continue
            j,i=y[idx],x[idx]
            pic[j,i]=old[iy[idx],ix[idx]]
            cls[j,i]=oldkind[iy[idx],ix[idx]]
            hist[j,i]=True
            keep=np.ones(len(x),bool);keep[idx]=False
            x,y=x[keep],y[keep]
        if k%4==0:self.hist.append((pano,kind,np.array(pose[:3])))
        # Bridge short blind strips only if both endpoints are measured sky.
        seen=valid|hist
        l=np.maximum.accumulate(np.where(seen,xx,-1),axis=1)
        r=np.minimum.accumulate(np.where(seen,xx,W)[:,::-1],axis=1)[:,::-1]
        sky=(~seen)&(l>=0)&(r<W)&(r-l<145)&(ray[:,:,2]>0)
        sy,sx=np.where(sky)
        a,b=l[sy,sx],r[sy,sx]
        ok=(cls[sy,a]==2)&(cls[sy,b]==2)
        sy,sx,a,b=sy[ok],sx[ok],a[ok],b[ok]
        f=((sx-a)/(b-a))[:,None]
        pic[sy,sx]=np.rint((1-f)*pic[sy,a]+f*pic[sy,b])
        seen[sy,sx]=True
        return pic,seen,src,hist,cls

def writer(path,width,height):
    ff=next(Path('.gs_runtime/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
    return subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}','-r','30','-i','pipe:0','-an','-c:v','libx264','-crf','14','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
def run(sample=False):
    reader=inputs();layers=cv2.VideoCapture(str(work/'pano-road-passes.mkv'))
    assert (layers.get(3),layers.get(4),layers.get(5),layers.get(7))==(1280,360,30,600)
    comp=out/'panorama_road_compare.partial.mp4';single=out/'panorama_road.partial.mp4'
    if not sample:ab,clean=writer(comp,1280,404),writer(single,640,360)
    head=Image.new('RGB',(1280,44),(18,23,26));draw=ImageDraw.Draw(head)
    font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',18)
    draw.text((14,7),'3DGS + 사진 노면',font=font,fill='white')
    draw.text((654,7),'같은 장면 + 전방·좌우 필러 파노라마와 하늘',font=font,fill='#9cead7')
    hdr=np.asarray(head)[:,:,::-1]
    stats=[];p=Panorama();cases=(0,42,75,148,210,232,251,290,329,405,510,590,599)
    for k,(seq,pose) in enumerate(zip(tl['sourceSeq'],tl['poses'])):
        if sample and k%4!=0 and k not in cases:continue
        views=sources(reader,seq)
        if sample and k not in cases:
            pano,kind,owner=p.observed(views);p.hist.append((pano,kind,np.array(pose[:3])))
            continue
        if sample:layers.set(1,k)
        ok,frame=layers.read();assert ok
        base,tint=np.hsplit(frame,2)
        photo,seen,src,history,cls=p.draw(k,views,np.array(pose[:3]))
        trans=np.clip(((tint[:H].astype('f')-base[:H])@delta)/(delta@delta),0,1)
        trans[trans<.012]=0
        a=trans*weight*seen
        new=base.copy();new[:H]=np.clip(np.rint(base[:H]+a[:,:,None]*(photo-clear)),0,255)
        assert np.array_equal(base[:H][trans==0],new[:H][trans==0])
        assert np.array_equal(base[H:],new[H:])
        both=np.vstack((hdr,np.hstack((base,new))))
        cv2.putText(both,f'{k/30:05.2f} s   /   HW4 #{seq}',(391,29),0,.54,(212,227,232),1,cv2.LINE_AA)
        if k in cases:
            cv2.imwrite(str(work/f'pano-shot-{k}.png'),both)
            cv2.imwrite(str(work/f'pano-bg-{k}.png'),photo)
        if not sample:
            ab.stdin.write(both.tobytes());clean.stdin.write(new.tobytes())
        active=a>.5
        stats.append([k,seq,*[int((active&(src==j)).sum()) for j in (1,2,3)],int((active&history).sum()),int((active&~history&(src==0)).sum()),int((active&(cls==2)).sum()),*[int((abs(im[:145].astype('i2')-clear).max(2)<=1).sum()) for im in (base,new)]])
        if k%100==0:print(k,stats[-1],flush=True)
    for r in reader.values():r.cap.release()
    layers.release()
    if sample:return
    for enc in (ab,clean):enc.stdin.close();assert enc.wait()==0
    for path,width,height in [(comp,1280,404),(single,640,360)]:
        cap=cv2.VideoCapture(str(path))
        assert (cap.get(3),cap.get(4),cap.get(5))==(width,height,30)
        assert sum(1 for _ in iter(cap.grab,False))==600
        cap.release()
        path.replace(out/path.name.replace('.partial','_20s'))
    stats=np.array(stats)
    print('all sources and blanks',stats[:,2:].sum(0),'frames',np.sum(stats[:,2:5]>0,axis=0))
    (work/'panorama-road-metrics.json').write_text(json.dumps(stats.tolist()))
if __name__=='__main__':run('--sample' in sys.argv)
