"""Bake front-camera sky and distant static surfaces supported by temporal parallax."""
import base64
import gzip
import json
from collections import deque
from pathlib import Path

from render_hw4_fixed_scene import DEST, source_drive
from compare_drive_gaussians import session
from scipy.spatial import cKDTree
import cv2
import numpy as np

BINS=np.array([18.,25.,35.,50.,70.,100.,145.,210.,300.])
STATIC=(0,1,4,17,25,32)
STEP=6

def classes(im,net):
    rgb=cv2.resize(im,(512,512))[:,:,::-1].astype('f')/255
    rgb=(rgb-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
    logits=net.run(None,{net.get_inputs()[0].name:np.ascontiguousarray(rgb.transpose(2,0,1)[None])})[0][0]
    return cv2.resize(np.argmax(logits,axis=0).astype('u1'),im.shape[1::-1],interpolation=cv2.INTER_NEAREST)

def flow(a,b,p):
    q,status,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(19,19),maxLevel=4)
    return q,status[:,0].astype(bool)

def supported_depth(cur,mid,old):
    im,view,labels=cur
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    older,prev,oldlabels=old
    middle,mview,_=mid
    allowed=np.isin(labels,STATIC).astype('u1')
    pts=cv2.goodFeaturesToTrack(gray,2200,.003,3,mask=allowed)
    if pts is None:return None
    past=cv2.cvtColor(older,cv2.COLOR_BGR2GRAY);middle=cv2.cvtColor(middle,cv2.COLOR_BGR2GRAY)
    m,ok=flow(gray,middle,pts);q,status=flow(middle,past,m);back,bok=flow(past,gray,q)
    xy=pts[:,0];q=q[:,0];m=m[:,0]
    a=view.rays(xy);a/=np.linalg.norm(a,axis=1)[:,None]
    b=prev.rays(q);b/=np.linalg.norm(b,axis=1)[:,None]
    off=prev.eye-view.eye
    dot=(a*b).sum(1);den=1-dot**2
    t=(a@off-dot*(b@off))/np.maximum(1e-9,den)
    xyz=view.eye+a*t[:,None]
    prev_px,pz=prev.project(xyz);mid_px,mz=mview.project(xyz);_,z=view.project(xyz)
    ix,iy=np.rint(xy).astype(int).T;jx,jy=np.rint(q).astype(int).T
    ok &= status&bok&(np.linalg.norm(back[:,0]-xy,axis=1)<1.)&(den>.00005)&(z>=16)&(z<330)&(pz>0)&(mz>0)
    ok &= (np.linalg.norm(prev_px-q,axis=1)<1.5)&(np.linalg.norm(mid_px-m,axis=1)<1.8)
    ok &= (jx>=0)&(jx<gray.shape[1])&(jy>=0)&(jy<gray.shape[0])
    kinds=labels[iy,ix];ok &= kinds==oldlabels[jy.clip(0,gray.shape[0]-1),jx.clip(0,gray.shape[1]-1)]
    return xy[ok],z[ok],kinds[ok]

def bake(camera):
    d=source_drive();net=session('segformer_b0_ade.onnx');frames=[];poses=[];history=deque(maxlen=5)
    counts=[]
    try:
        for s in d.ids[::STEP]:
            im=d.frame(camera,s);v=d.view(camera,s);labels=classes(im,net)
            history.append((im,v,labels))
            small=cv2.resize(im,(320,180),interpolation=cv2.INTER_AREA)
            kinds=cv2.resize(labels,(320,180),interpolation=cv2.INTER_NEAREST);depth=np.zeros(kinds.shape,'u1')
            valid=cv2.erode((small.max(2)>5).astype('u1'),np.ones((3,3),'u1')).astype(bool)
            sky=cv2.erode((kinds==2).astype('u1'),np.ones((3,3),'u1')).astype(bool)
            depth[sky&valid]=255
            if len(history)>=3:
                pts=supported_depth(history[-1],history[-(len(history)//2+1)],history[0])
                if pts is not None:
                    xy,z,category=pts
                    for kind in STATIC:
                        use=category==kind
                        if use.sum()<3:continue
                        mask=cv2.erode((kinds==kind).astype('u1'),np.ones((3,3),'u1')).astype(bool)&valid
                        yy,xx=np.where(mask)
                        if not len(xx):continue
                        source=(np.column_stack((xx,yy))+.5)*[im.shape[1]/320,im.shape[0]/180]-.5
                        dist,ix=cKDTree(xy[use]).query(source,k=3)
                        neighbours=z[use][ix]
                        consistent=(dist[:,0]<24)&(dist[:,-1]<46)&(neighbours.max(1)<neighbours.min(1)*1.42)
                        best=np.argmin(abs(np.log(neighbours).mean(1)[:,None]-np.log(BINS)),axis=1)+1
                        depth[yy[consistent],xx[consistent]]=best[consistent]
            rgba=np.dstack([small[:,:,::-1],depth]);rgba[depth==0]=0;frames.append(rgba)
            poses.append([v.eye.tolist(),v.axes.T.flatten().tolist()])
            counts.append(int(((depth>0)&(depth<255)).sum()))
            if len(frames)%30==0:print(camera,'exposures',len(frames),'supported static pixels',counts[-1],flush=True)
        h,w=im.shape[:2]
        data=dict(width=320,height=180,count=len(frames),first=d.ids[0],step=STEP,poses=poses,bins=BINS.tolist(),
                  focal=v.focal,center=v.center.tolist(),size=[w,h],packed=base64.b64encode(gzip.compress(np.stack(frames).tobytes(),compresslevel=2,mtime=0)).decode())
        out=DEST/f'{camera}_background.js';tmp=out.with_suffix('.part');tmp.write_text(f'window.cameraBackgrounds[{json.dumps(camera)}]='+json.dumps(data,separators=(',',':'))+';',encoding='ascii');tmp.replace(out)
        print('supported exposures',sum(n>0 for n in counts),'of',len(frames),flush=True)
    finally:d.close()
if __name__=='__main__':
    import sys
    cv2.setNumThreads(2)
    for cam in sys.argv[1:] or ['front','left_pillar','right_pillar']:bake(cam)
