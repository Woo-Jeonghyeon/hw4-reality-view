"""Same chase camera, exposure ownership and focal length on both road panels."""
import argparse
import subprocess
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from clip import CACHE,CAMS,DISPLAY_POSE,SEQ,source_clock,frame,labels,to_ego
from fixed_floor import RegisteredFloor
from surface_trial import Surface
from handoff import unique_targets,lk_step
import imageio_ffmpeg


SIZE=(1280,772)
FONT='C:/Windows/Fonts/malgun.ttf'
TILT,ELEV=np.deg2rad([11.6,16.9])
EYE=np.array([-.42,-16.2*np.cos(ELEV),.8+16.2*np.sin(ELEV)])
FOCAL=180/np.tan(np.deg2rad(25))
Y,X=np.indices((360,640))
U,V=(X-319.5)/FOCAL,(Y-179.5)/FOCAL
RAY=np.stack((U,np.cos(TILT)-V*np.sin(TILT),-np.sin(TILT)-V*np.cos(TILT)),-1)
T=-EYE[2]/np.minimum(RAY[:,:,2],-.00001)
LOCAL=EYE+T[:,:,None]*RAY
USE=(RAY[:,:,2]<0)&(LOCAL[:,:,1]>-9)&(LOCAL[:,:,1]<46)&(abs(LOCAL[:,:,0])<19)
LOCAL=LOCAL[USE]
RAY=RAY[USE]
INDEX=np.flatnonzero(USE)
REGION=np.where(USE)


def textbox(image,xy,msg,size=18,color=(234,241,239),bold=False):
    draw=ImageDraw.Draw(image)
    font=ImageFont.truetype(FONT.replace('malgun.ttf','malgunbd.ttf') if bold else FONT,size)
    draw.text(xy,msg,font=font,fill=color,stroke_width=0)


def layout():
    im=Image.new('RGB',SIZE,(17,23,25))
    textbox(im,(15,3),'전방 원본',19,bold=True)
    textbox(im,(438,3),'왼쪽 필러 원본',19,bold=True)
    textbox(im,(863,3),'오른쪽 필러 원본',19,bold=True)
    textbox(im,(14,309),'기존 평면에 투영한 노면',20,bold=True)
    textbox(im,(654,309),'이전 관측으로 높이·기울기를 추정한 노면',20,bold=True)
    textbox(im,(14,709),'○ 필러에서 관측한 지점',17,(255,216,84))
    textbox(im,(252,709),'+ 전방에서 예측한 위치 · 기존 평면',17,(104,200,255))
    textbox(im,(603,709),'× 전방에서 예측한 위치 · 보정 후',17,(89,239,151))
    textbox(im,(14,740),'아래 두 화면은 같은 사진과 같은 후방 상공 시점. 원본에서 도로로 확인한 영역만 표시.',16,(188,198,199))
    return np.ascontiguousarray(np.asarray(im)[:,:,::-1])


def display_world(k,local):
    x,y,yaw=DISPLAY_POSE[k]
    c,s=np.cos(yaw),np.sin(yaw)
    rot=np.array([[c,s],[-s,c]])
    p=local.copy()
    p[:,:2]=p[:,:2]@rot.T+[x,y]
    return p


def dem(surface,k,floor):
    xy=floor[:,:2]
    ix=np.floor(xy.min(0)-3).astype(int)
    mx=np.ceil(xy.max(0)+3).astype(int)
    gx,gy=np.meshgrid(np.arange(ix[0],mx[0]+1),np.arange(ix[1],mx[1]+1))
    probe=np.c_[gx.ravel(),gy.ravel()]
    # Finite support: prefilter the lattice to nodes near existing witnesses.
    # Zero outside the measured region is the same as Surface.node's fallback.
    near=surface.tree.query(probe,k=1,distance_upper_bound=9)[0]<9
    z=np.zeros(len(probe),'f')
    z[near]=[surface.node(k,int(a),int(b),False)[0] for a,b in probe[near]]
    return z.reshape(gx.shape),ix


def lookup(image,uv,nearest=False):
    # remap dimensions must stay below SHRT_MAX even for long point lists.
    n=len(uv)
    if not n:return np.empty((0,)+image.shape[2:],image.dtype)
    m=np.zeros(((n+255)//256*256,2),'f');m[:n]=uv
    return cv2.remap(image,m.reshape(-1,256,2),None,cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR).reshape((-1,)+image.shape[2:])[:n]


def chase(k,rig,surface):
    flat=display_world(k,LOCAL)
    zmap,origin=dem(surface,k,flat)
    dh=display_world(k,LOCAL+RAY/ RAY[:,2,None])-flat
    corrected=flat
    for _ in range(3):
        height=lookup(zmap,corrected[:,:2]-origin)
        corrected=flat+dh*height[:,None]
    changed=abs(corrected[:,2])>.002
    a=np.zeros((len(flat),3),'u1');b=a.copy()
    best=np.zeros(len(a),'f')
    for j,cam in [(max(0,k-lag),'front') for lag in (0,9,21,36)]+[(k,c) for c in CAMS[1:]]:
        xy=to_ego(j,flat)[:,:2]
        if cam=='front':
            good=(xy[:,1]>2)&(xy[:,1]<44)&(abs(xy[:,0])<.65*xy[:,1]+3)
        else:
            side=1 if cam=='right_pillar' else -1
            good=(xy[:,0]*side>.2)&(np.linalg.norm(xy,axis=1)<29)
        ids=np.flatnonzero(good)
        if not len(ids):continue
        uv=rig.project(j,cam,flat[ids])
        u,v=uv.T
        edge=np.minimum.reduce([u-3,636-u,v-202,410-v])
        score=np.clip(edge/24,0,1)/(1+(np.linalg.norm(xy[ids],axis=1)/14)**2)
        if cam=='front':score*=1.6
        mask=score>best[ids]
        ids,uv,score=ids[mask],uv[mask],score[mask]
        if not len(ids):continue
        road=labels(j,cam)
        keep=lookup(road,uv,True)==6
        ids,uv,score=ids[keep],uv[keep],score[keep]
        best[ids]=score
        pic=frame(j,cam)
        a[ids]=lookup(pic,uv);b[ids]=a[ids]
        take=ids[changed[ids]]
        if len(take):
            q=rig.project(j,cam,corrected[take])
            ok=(q[:,0]>1)&(q[:,0]<638)&(q[:,1]>2)&(q[:,1]<414)&(lookup(road,q,True)==6)
            b[take[ok]]=lookup(pic,q[ok])
    result=[]
    for rgb in (a,b):
        im=np.full((360,640,3),(17,21,22),'u1');im[REGION]=rgb
        im.reshape(-1,3)[INDEX[best==0]]=(17,21,22)
        result.append(im)
    supported=(best>0)&changed
    return result,(int((best>0).sum()),int(supported.sum()),int((np.max(abs(a.astype(float)-b),axis=1)>8).sum()))


def target_stream(rows):
    all_marks={}
    for k in range(0,len(SEQ),3):
        for ci,cam in enumerate(CAMS[1:],1):
            batch=unique_targets(rows[(rows[:,0]==k)&(rows[:,2]==ci)])
            if not len(batch):continue
            # Spread indicators over the image; selection uses appearance only.
            kept=[]
            for r in batch:
                if all(np.linalg.norm(r[5:7]-old[5:7])>48 for old in kept):kept.append(r)
                if len(kept)>=3:break
            batch=np.asarray(kept)
            pts=batch[:,5:7].astype('f')
            for f in range(k,min(k+3,len(SEQ))):
                if not len(batch):break
                all_marks[f,cam]=list(zip(batch.copy(),pts.copy()))
                if f+1<min(k+3,len(SEQ)):
                    nxt,ok=lk_step(cam,f,f+1,pts)
                    pts,batch=nxt[ok],batch[ok]
    return all_marks


def camera_images(k,marks,rig,surface):
    result=[]
    for cam in CAMS:
        im=frame(k,cam).copy()
        for row,observed in marks.get((k,cam),[]):
            j=int(row[1]);uv=row[3:5]
            flat=rig.from_front(j,uv)
            q0=rig.project(k,cam,flat)[0]
            q1=surface.draw(k,j,cam,uv,rig)[0][0]
            for point,color,typ in [(q0,(255,200,104),cv2.MARKER_CROSS),(q1,(151,239,89),cv2.MARKER_TILTED_CROSS)]:
                if np.isfinite(point).all() and np.max(abs(point))<2000:
                    cv2.drawMarker(im,tuple(np.rint(point).astype(int)),color,typ,13,2,cv2.LINE_AA)
            cv2.circle(im,tuple(np.rint(observed).astype(int)),7,(84,216,255),2,cv2.LINE_AA)
        result.append(cv2.resize(im,(426,277),interpolation=cv2.INTER_AREA))
    return result


def run(test=False):
    rig=RegisteredFloor()
    surface=Surface(np.load(CACHE/'registered_witness.npy'),12)
    rows=np.load(CACHE/'observations.npz')['pairs']
    stills=(78,210,255,298,510)
    target=CACHE/'geometry_base.mp4'
    tmp=target.with_name('road_geometry_partial.mp4')
    base=layout()
    stats=[];started=time.monotonic()
    try:
        with source_clock(True):
            track=target_stream(rows) if not test else {}
            if not test:
                ff=imageio_ffmpeg.get_ffmpeg_exe()
                proc=subprocess.Popen([ff,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x772','-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
            try:
                for k in (stills if test else range(len(SEQ))):
                    pair,counts=chase(k,rig,surface)
                    output=base.copy()
                    for i,im in enumerate(camera_images(k,track,rig,surface)):
                        output[31:308,426*i:426*(i+1)]=im
                    for i,im in enumerate(pair):output[342:702,i*640:i*640+640]=im
                    cv2.putText(output,f'{k/30:.2f} s   HW4 #{SEQ[k]}',(998,737),0,.59,(223,230,230),1,cv2.LINE_AA)
                    if k in stills:cv2.imwrite(str(CACHE/f'review_{k:03}.jpg'),output,[cv2.IMWRITE_JPEG_QUALITY,94])
                    if not test:proc.stdin.write(output.tobytes())
                    stats.append([k,*counts])
                    if k%60==0:print('render',k,int(time.monotonic()-started),flush=True)
            finally:
                if not test:proc.stdin.close();code=proc.wait()
            if not test:
                assert code==0 and len(stats)==600
                tmp.replace(target)
                np.save(CACHE/'render_counts.npy',stats)
    finally:
        rig.close()
    print('rendered',len(stats),'in',round(time.monotonic()-started,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true')
    run(p.parse_args().preview)
