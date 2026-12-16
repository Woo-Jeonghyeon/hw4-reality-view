"""Compare short-period vertical motion in the HW4 cameras with a road-only chase view."""
import json
from functools import lru_cache
import cv2
import duckdb
import numpy as np
from scipy.ndimage import gaussian_filter1d
import check_hw4_road_pixels as road
from fit_hw4_gaussians import ROOT, SEQS
from render_hw4_sides import writer

DEST=ROOT/"road_pixel_check"
NAMES=("front","right_pillar")

def tracks(prev,im):
    roi=np.zeros_like(prev);roi[38:174,30:610]=255
    p=cv2.goodFeaturesToTrack(prev,550,.008,7,mask=roi)
    if p is None:raise ValueError("no image landmarks")
    opt=dict(winSize=(23,23),maxLevel=3)
    q,ok,_=cv2.calcOpticalFlowPyrLK(prev,im,p,None,**opt)
    b,valid,_=cv2.calcOpticalFlowPyrLK(im,prev,q,None,**opt)
    p,q,b=[a[:,0] for a in (p,q,b)]
    keep=(ok[:,0]>0)&(valid[:,0]>0)&(np.linalg.norm(b-p,axis=1)<.7)&(q[:,1]>25)&(q[:,1]<185)
    return p[keep],q[keep]

def vertical_at(p,q,split):
    # Same reference location in disjoint training and measurement image tiles.
    # The other coefficients absorb local roll, scale and perspective changes.
    grid=(p//[60,36]).astype(int).sum(axis=1)%2
    keep=grid==split
    x,y=((p[keep]-[319.5,111.5])/[300,100]).T
    A=np.stack((np.ones_like(x),x,y,x*x,x*y),axis=1)
    dy=(q-p)[keep,1]
    if len(dy)<12:raise ValueError(("insufficient independent landmarks",len(dy)))
    w=np.ones(len(dy))
    for _ in range(6):
        beta=np.linalg.lstsq(A*w[:,None],dy*w,rcond=None)[0]
        err=np.abs(dy-A@beta)
        w=1/np.sqrt(np.maximum(1,err/max(.25,1.5*np.median(err))))
    return beta[0]

def image_motion(cam):
    delta=[];counts=[]
    prev=None
    for s in SEQS:
        im=cv2.resize(road.photo(cam,int(s)),(640,416),interpolation=cv2.INTER_AREA)
        im=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        if prev is not None:
            p,q=tracks(prev,im);delta.append([vertical_at(p,q,i) for i in (0,1)]);counts.append(len(p))
        prev=im
    path=np.vstack((np.zeros(2),np.cumsum(delta,axis=0)))
    # Keep the slow change in view through the turn. Remove short excursions
    # relative to a centered (offline) 0.25 s Gaussian smoothing window.
    fast=path-gaussian_filter1d(path,4.5,axis=0,mode="nearest")
    correction=fast[:,0]
    held=fast[:,1]
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    return correction,dict(raw_fast_rms_px=rms(held),remaining_rms_px=rms(held-correction),
        max_correction_px=float(np.max(abs(correction))),median_tracked_points=float(np.median(counts)))

def main():
    cv2.setNumThreads(2)
    raw=road.photo
    road.MODELS["right_pillar"]=np.array(json.loads((DEST/"measurements.json").read_text())["local_right_model"])
    shifts={};metrics={}
    for c in NAMES:
        shifts[c],metrics[c]=image_motion(c)
    acc=np.array(duckdb.sql("select linear_acceleration_mps2_z from 'tesla_hw4/data/telemetry.parquet' where clip_id='clip_00' and frame_seq_no between 372 and 551 order by frame_seq_no").fetchnumpy()['linear_acceleration_mps2_z'])
    metrics["logged_z_accel_mps2"]={"min":float(acc.min()),"max":float(acc.max())}
    metrics["chase_camera_height_m"]=[3.65,3.77]
    print(json.dumps(metrics),flush=True)
    @lru_cache(12)
    def steady(c,s):
        img=raw(c,s)
        dy=shifts[c][(s-372)//2]*img.shape[0]/416
        return cv2.warpAffine(img,np.float32([[1,0,0],[0,1,-dy]]),(img.shape[1],img.shape[0]),
                    flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    # Current exposures on both sides. No changes to the virtual camera path,
    # image support or the earlier static calibration.
    w,h=680,382
    y,x=np.indices((h,w),dtype="f")
    sensor=np.stack(((x-(w-1)*.5)/(737*w/1152),((h-1)*.5-y)/(737*w/1152),np.ones_like(x)),axis=-1)
    title=road.label_canvas(1360,58,[(15,8,"기존 투영",22,(240,240,240)),(695,8,"원본 상하 흔들림 보정 후",22,(240,240,240))])
    foot=road.label_canvas(1360,42,[(16,8,"위 = 전방 원본   ·   아래 = 같은 시각의 전방과 오른쪽 필러 노면 투영   ·   좌우 가상 카메라 경로 동일",16,(210,218,218))])
    proc=writer(ROOT/"hw4_vertical_stability_5s.mp4","1360x778")
    try:
        for i,seq in enumerate(SEQS):
            s=int(seq);eye,V=road.camera(i);ray=sensor@V
            depth=eye[2]/np.maximum(.001,-ray[:,:,2]);pos,rot=road.POSES[s]
            world=(eye[:2]+ray[:,:,:2]*depth[:,:,None])@rot.T+pos
            tiles=[]
            for fn in (raw,steady):
                road.photo=fn
                render=np.full((h,w,3),(35,38,39),np.uint8)
                for c in reversed(NAMES):
                    pixels,wt=road.road_photo(c,s,world);ok=(wt>.018)&(depth<60);render[ok]=pixels[ok]
                src=cv2.resize(fn("front",s),(680,442),interpolation=cv2.INTER_AREA)[64:360]
                tiles.append(np.vstack((src,render)))
            frame=np.vstack((title,np.hstack(tiles),foot))
            proc.stdin.write(frame.tobytes())
    finally:
        road.photo=raw;proc.stdin.close()
        if proc.wait():raise RuntimeError("video encoder failed")
    (DEST/"vertical_stability.json").write_text(json.dumps(metrics,indent=2))

if __name__=="__main__":main()
