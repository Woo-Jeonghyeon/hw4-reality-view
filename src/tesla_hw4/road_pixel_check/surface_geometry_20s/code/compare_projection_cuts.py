"""Compare instantaneous road cutouts in the pinned six-camera calibration pose.
Both sides read the same six images. No texture atlas, history or GS render.
Use RegisteredFloor directly, including the right pillar's local calibration.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,subprocess
from clip import CACHE,HW,FIXED,SEQ,MODELS,np,cv2,duckdb,Reader,labels,project
from fixed_floor import RegisteredFloor
from hw4_fixed_calibration import ROAD, original_floor_xy
from right_movie import font
from PIL import Image,ImageDraw
import render_hw4_left_coverage as legacy
import imageio_ffmpeg
from pathlib import Path

OUT=FIXED/'joint_fit'
WORK=CACHE/'joint_geometry/audit'
WORK.mkdir(parents=True,exist_ok=True)
NAME='road_projection_cuts'
BG=(21,19,17)
ORDER=('front','right_pillar','left_pillar','left_repeater','right_repeater','back')
W,H=640,360
h,w=np.indices((H,W))
ray=np.stack([(w-319.5)/ROAD['focal_px'],(179.5-h)/ROAD['focal_px'],np.ones_like(h)],-1)@ROAD['view_rows']
eye=np.array(ROAD['eye_m'])
depth=eye[2]/np.maximum(.001,-ray[:,:,2])
xy=eye[:2]+ray[:,:,:2]*depth[:,:,None]
points=np.c_[xy.reshape(-1,2),np.zeros(H*W)]
inview=depth.ravel()<60
roi=(w.ravel()>=320)&(h.ravel()>=110)&(h.ravel()<270)
models={c:np.array(m) for c,m in ROAD['base_models'].items()}
axes=legacy.road.AX
cv2.setNumThreads(2)

def remap(pic,uv,nearest=False):
    n=len(uv)
    if not n:return np.empty((0,)+pic.shape[2:],pic.dtype)
    grid=np.zeros((((n+255)//256)*256,2),'f')
    grid[:n]=uv
    ref=cv2.remap(pic,grid.reshape(-1,256,2),None,cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
    return ref.reshape((-1,)+pic.shape[2:])[:n]

def open_sources():
    rows=duckdb.sql("select camera,frame_seq_no,frame_index,t_s from read_parquet(?) where clip_id='clip_00'",params=[str(HW/'data/camera_frames.parquet')]).fetchall()
    readers={};ts=[]
    for c in ORDER:
        m={s:(i,t) for cam,s,i,t in rows if cam==c}
        readers[c]=Reader(c,{s:t[0] for s,t in m.items()})
        ts.append([m[s][1] for s in SEQ])
    assert np.ptp(ts,axis=0).max()<.001
    return readers

def bounds(c,uv,z,dist):
    u,v=uv.T
    if c in ('front','right_pillar'):
        lo=248 if c=='front' else 238
        edge=np.minimum.reduce((u-12,627-u,v-lo,400-v))
        weight=np.clip(edge/36,0,1)*np.clip((37-dist)/12,0,1)/(1+.013*dist**2)
        return (weight>.018)&(z>=1.2)&~((c=='right_pillar')&(v<252)&(u>567))
    if c=='left_pillar':
        return (z>1.2)&(u>12)&(u<626)&(v>249)&(v<395)&(dist<29)
    if c=='back':
        return (z>.25)&(u>40)&(u<600)&(v>158)&(v<330-.00094*(u-320)**2)
    lo,hi=(52,626) if c=='left_repeater' else (14,588)
    return (z>.25)&(u>lo)&(u<hi)&(v>298)&(v<405)

class Cuts:
    def __init__(self,drive):
        self.d=drive
        self.maps={}
        self.slow={}
        for side in (0,1):
            for c in ORDER:
                ref=original_floor_xy(c,points[:,:2]) if side else points[:,:2]
                m=models[c] if side else MODELS[c]
                uv,z=project(m,np.c_[ref,np.zeros(len(ref))])
                if side:uv=drive.floor_uv(c,int(SEQ[0]),points[:,:2])
                idx=np.flatnonzero(inview&(z>.1)&(uv[:,0]>-80)&(uv[:,0]<720)&(uv[:,1]>145)&(uv[:,1]<520))
                if c=='right_pillar' and side:
                    # Both models contribute inside a short calibrated patch.
                    other,oz=project(np.array(ROAD['local_right_model']),points)
                    idx=np.flatnonzero(inview&(points[:,0]>-2)&(points[:,0]<22)&(points[:,1]>-5)&(points[:,1]<45))
                    self.slow[side,c]=(idx,z[idx],oz[idx])
                else:
                    self.maps[side,c]=self.extract(c,idx,uv[idx],z[idx],ref[idx])
    def extract(self,c,idx,uv,z,ref):
        ok=bounds(c,uv,z,np.linalg.norm(ref,axis=1))
        ext=roi[idx]&(c in ('front','right_pillar'))&(uv[:,0]>8)&(uv[:,0]<631)&(uv[:,1]>202)&(uv[:,1]<405)&(z>1.2)
        keep=ok|ext
        return idx[keep],uv[keep].astype('f'),ref[keep],ok[keep],ext[keep]
    def get(self,side,c,s):
        if (side,c) in self.maps:return self.maps[side,c]
        idx,z,oz=self.slow[side,c]
        q=points[idx,:2]
        uv=self.d.floor_uv(c,s,q)
        return self.extract(c,idx,uv,np.minimum(z,oz),q)
    def render(self,k,pics,sides=(0,1)):
        s=int(SEQ[k])
        pos=self.d.pos[s-self.d.first]
        rot=self.d.world_axes(s)[:2,:2]
        masks={c:cv2.dilate((labels(k,c)==6).astype('u1'),np.ones((5,5),'u1')) for c in ('front','right_pillar')}
        results=[]
        for side in sides:
            owner=np.full(H*W,-1,'i1')
            zoom=np.full(H*W,-1,'i1')
            im=np.full((H*W,3),BG,'u1')
            close=im.copy()
            for i,c in enumerate(ORDER):
                idx,uv,q,ok,ext=self.get(side,c,s)
                use=ok&(owner[idx]<0)
                if c in ('front','left_pillar','right_pillar'):
                    lateral=q@(axes[1]@rot)+pos@axes[1]
                    use&=(lateral>(-13 if c=='left_pillar' else -3))&(lateral<15.4)
                if c in masks:
                    use&=remap(masks[c],uv,True)>0
                if c in ('left_pillar','left_repeater'):
                    boxes=np.array(legacy.BOXES[c])
                    if boxes[0,0]<=s<=boxes[-1,0]:
                        l,t,r,b=[np.interp(s,boxes[:,0],a)/.5625 for a in boxes[:,1:].T]
                        u,v=uv.T
                        use&=~((u>=l-8)&(u<=r+8)&(v>=t-6)&(v<=b+8))
                usezoom=ext&(zoom[idx]<0)
                if c in masks:
                    usezoom&=remap(masks[c],uv,True)>0
                both=use|usezoom
                if not both.any():continue
                rgb=remap(pics[c],uv[both])
                owner[idx[use]]=i
                im[idx[use]]=rgb[use[both]]
                if usezoom.any():
                    zoom[idx[usezoom]]=i
                    close[idx[usezoom]]=rgb[usezoom[both]]
            results.append((im.reshape(H,W,3),close[roi].reshape(160,320,3),np.bincount(owner[owner>=0],minlength=6)))
        return results

def template():
    image=Image.new('RGB',(1296,812),(14,20,24))
    draw=ImageDraw.Draw(image)
    def label(x,y,s,color='#dde7e8',size=18):
        draw.text((x,y),s,font=font(size,True),fill=color,anchor='lm')
    label(16,21,'물리 캘리', '#9be9df',21)
    label(657,21,'기존 사진 노면 보정','#ffda91',21)
    label(16,423,'전방과 오른쪽 필러 접합부    ·    2배 확대','#9be9df')
    label(657,423,'같은 위치    ·    2배 확대','#ffda91')
    label(16,787,'위는 6개 카메라의 노면 조각입니다. 아래는 실선이 보이도록 두 카메라의 위쪽 자르기 범위를 넓혔습니다.','#b7c5c9',16)
    return np.array(image)[:,:,::-1].copy()

def compose(k,views,base):
    image=base.copy()
    for x,(im,zoom,counts) in zip([5,651],views):
        image[43:403,x:x+W]=im
        image[445:765,x:x+W]=cv2.resize(zoom,(640,320),interpolation=cv2.INTER_LINEAR)
    stamp=f'{k/30:05.2f} s    /    HW4 #{SEQ[k]}'
    width=cv2.getTextSize(stamp,0,.58,1)[0][0]
    cv2.putText(image,stamp,(1278-width,28),0,.58,(213,224,230),1,cv2.LINE_AA)
    return image

def run(probe):
    rig=RegisteredFloor(legacy_ground=True)  # The historical comparison side uses the original warp.
    readers=open_sources()
    enc=None
    try:
        renderer=Cuts(rig.drive)
        base=template()
        if not probe:
            tmp=WORK/(NAME+'.partial.mp4')
            enc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','rawvideo',
                '-vcodec','rawvideo','-pix_fmt','bgr24','-s','1296x812','-r','30','-i','pipe:0','-an','-c:v','libx264',
                '-threads','4','-preset','veryfast','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
        observed=[]
        for k in ([37,79,173,255,394,515] if probe else range(len(SEQ))):
            pics={c:reader.read(int(SEQ[k])) for c,reader in readers.items()}
            result=renderer.render(k,pics)
            shown=compose(k,result,base)
            observed.append([r[2] for r in result])
            if probe or k in [79,173,255,394]:
                assert cv2.imwrite(str(WORK/f'cut_{k}.png'),shown)
            if enc:enc.stdin.write(memoryview(shown))
            if probe or k%100==0:print(k,np.array(observed[-1]).tolist(),flush=True)
    finally:
        rig.close()
        for reader in readers.values():reader.cap.release()
        if enc:
            enc.stdin.close()
            if enc.wait():raise RuntimeError('ffmpeg error')
    if not probe:
        assert np.asarray(observed).shape==(600,2,6) and np.all(np.sum(observed,axis=0)>0)
        np.save(WORK/'pixels_by_cut.npy',observed)
        tmp.replace(OUT/(NAME+'.mp4'))
        (OUT/(NAME+'.png')).write_bytes((WORK/'cut_255.png').read_bytes())

if __name__=='__main__':run('--probe' in sys.argv)
