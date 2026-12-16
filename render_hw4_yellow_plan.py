"""Measure the vehicle-side yellow stripe in past front and current left-pillar images."""
import json
import cv2
import numpy as np

from check_hw4_road_pixels import DST, label_canvas, photo
from fit_hw4_gaussians import ROOT, SEQS
from fit_hw4_left_yellow import centers, road_coords, PILLAR_MODEL
from pickup_track import POSES, project
from render_hw4_road_pass import AX, FRONT, YL
from render_hw4_sides import writer

# Station is distance along the exit road. Exclude the split at the median nose.
STATIONS = np.arange(17.0, 81.01, .1)
OFFSETS = np.arange(-1.10, 1.101, .02)
S,L = np.meshgrid(STATIONS,YL+OFFSETS,indexing="ij")
WORLD = np.stack((S,L),axis=-1) @ AX
TRAIN_END = 492
CLIP = ROOT / "hw4_yellow_plan_5s.mp4"


def front_stripe(seq):
    pos,rot = POSES[seq]
    xy = (WORLD-pos) @ rot
    uv,z = project(FRONT,np.dstack((xy,np.zeros_like(S))))
    u,v = uv.transpose(2,0,1).astype("f")
    im = photo("front",seq)
    patch = cv2.remap(im,(u+.5)*im.shape[1]/640-.5,(v+.5)*im.shape[0]/416-.5,cv2.INTER_LINEAR)
    b,g,r = patch.astype("f").transpose(2,0,1)
    yellow = (r+g)*.5-b
    eligible = (z>1)&(u>4)&(u<635)&(v>256)&(v<411)&(xy[:,:,1]<22)
    peaks = np.full(len(STATIONS),np.nan)
    # Require yellow paint with two darker flanks and a visible centre.
    k=10
    strength = yellow[:,k:-k] - np.maximum(yellow[:,:-2*k],yellow[:,2*k:])
    mid = yellow[:,k:-k]
    strength[~(eligible[:,k:-k]&eligible[:,:-2*k]&eligible[:,2*k:]) | (mid<19)] = -100
    for row in np.flatnonzero(strength.max(axis=1)>9):
        j = strength[row].argmax()
        ix = np.arange(max(0,j-4),min(strength.shape[1],j+5))
        weight = np.maximum(0,strength[row,ix]-.35*strength[row,j])
        peaks[row] = YL+np.average(OFFSETS[ix+k],weights=weight)
    # Ignore isolated paint or car highlights that do not form a longitudinal stripe.
    for ids in np.split(np.flatnonzero(np.isfinite(peaks)),np.where(np.diff(np.flatnonzero(np.isfinite(peaks)))>1)[0]+1):
        for run in np.split(ids,np.where(abs(np.diff(peaks[ids]))>.11)[0]+1):
            if len(run)<6:
                peaks[run]=np.nan
    return peaks


def observations():
    past = []
    all_frames = []
    for seq in SEQS:
        uv = centers("left_pillar",seq)
        side = road_coords(PILLAR_MODEL,seq,uv) if len(uv)>=3 else np.empty((0,2))
        side = side[side[:,0]>=17]
        past = [(s,f) for s,f in past if seq-s<=90]
        stack = np.array([f for _,f in past]) if past else np.empty((0,len(STATIONS)))
        # Each station uses the three most recent preceding front observations
        # that saw it. No extrapolation between disjoint measured road segments.
        hist = np.full(len(STATIONS),np.nan)
        for j in np.flatnonzero(np.isfinite(stack).sum(axis=0)>=3):
            col = stack[:,j]
            hist[j]=np.median(col[np.isfinite(col)][-3:])
        delta=None
        if len(side)>=3:
            d=[]
            for ss,ll in side:
                i=int(np.searchsorted(STATIONS,ss))
                if 0<i<len(STATIONS) and np.isfinite(hist[i-1:i+1]).all():
                    d.append(ll-np.interp(ss,STATIONS[i-1:i+1],hist[i-1:i+1]))
            if len(d)>=3:
                delta=float(np.median(d))
        all_frames.append((int(seq),hist,side,delta))
        past.append((seq,front_stripe(seq)))
    return all_frames


def main():
    cv2.setNumThreads(2)
    frames=observations()
    train=[d for s,h,p,d in frames if s<=TRAIN_END and d is not None]
    test=[d for s,h,p,d in frames if s>TRAIN_END and d is not None]
    if len(train)<8 or len(test)<8:
        raise ValueError((len(train),len(test)))
    correction=float(np.median(train))
    print("train/test",len(train),len(test),"fit",correction,"test",np.percentile(test,[0,50,100]),flush=True)
    render(frames,correction)
    report=dict(train_frames=len(train),test_frames=len(test),offset_m=correction,
                heldout_median_signed_m=float(np.median(test)),
                heldout_median_abs_after_m=float(np.median(abs(np.array(test)-correction))),
                heldout_p90_abs_after_m=float(np.percentile(abs(np.array(test)-correction),90)),
                frames=[dict(seq=s,time_s=(s-int(SEQS[0]))/36,delta_m=d) for s,h,p,d in frames])
    (DST/"yellow_plan_check.json").write_text(json.dumps(report,indent=2))


W,H,PPM = 476,532,35
OX,OY = 269,377
PAST=(244,198,82)
PILLAR=(58,217,252)
BODY=(184,192,192)


def pixels(local):
    return np.rint(np.array([OX,OY])+local*[PPM,-PPM]).astype("int32")


def footprint(x):
    return np.array([[-.96,2.35],[.96,2.35],[.96,-2.35],[-.96,-2.35]]) + [x,0]


def dashed(image,pts,color):
    for a,b in zip(pts,np.roll(pts,-1,axis=0)):
        length=np.linalg.norm(b-a)
        for t in np.arange(0,length,11):
            start=a+(b-a)*t/length
            end=a+(b-a)*min(length,t+5)/length
            cv2.line(image,tuple(np.rint(start).astype(int)),tuple(np.rint(end).astype(int)),color,1,cv2.LINE_AA)


CANDIDATE=(180,225,57)
YELLOW=(62,212,246)


def panel(seq,hist,shift):
    image=np.full((H,W,3),(26,31,32),np.uint8)
    for x in np.arange(OX%PPM,W,PPM):
        cv2.line(image,(int(x),0),(int(x),H),(39,46,46),1)
    for y in np.arange(OY%PPM,H,PPM):
        cv2.line(image,(0,int(y)),(W,int(y)),(39,46,46),1)
    pos,rot=POSES[seq]
    car=pixels(footprint(shift))
    color=CANDIDATE if shift else BODY
    cv2.fillPoly(image,[car],(45,55,52))
    cv2.polylines(image,[car],True,color,2,cv2.LINE_AA)
    if shift:
        dashed(image,pixels(footprint(0)),BODY)
    center=pixels(np.array([shift,0]))
    cv2.drawMarker(image,tuple(center),color,cv2.MARKER_CROSS,13,1)
    cv2.arrowedLine(image,tuple(center-[0,28]),tuple(center-[0,53]),color,1,cv2.LINE_AA,tipLength=.25)
    valid=np.flatnonzero(np.isfinite(hist))
    for ids in np.split(valid,np.flatnonzero((np.diff(valid)>1)|(abs(np.diff(hist[valid]))>.14))+1):
        if len(ids)>1:
            world=np.c_[STATIONS[ids],hist[ids]]@AX
            pts=pixels((world-pos)@rot)
            cv2.polylines(image,[pts],False,YELLOW,3,cv2.LINE_AA)
    cv2.line(image,(18,H-19),(18+PPM,H-19),BODY,2)
    cv2.putText(image,"1 m",(20,H-26),0,.45,BODY,1,cv2.LINE_AA)
    return image


def render(frames,correction):
    headers=label_canvas(W*2,51,[(16,9,"현재 자차 위치",22,(230,238,237)),(W+16,9,f"자차를 왼쪽으로 {correction*100:.0f} cm 옮긴 경우",22,(230,238,237))])
    legend=label_canvas(W*2,35,[(16,3,"노란색  과거 전방에서 본 차선",17,(246,212,62)),(345,3,"회색  기존 차체",17,(192,192,184)),(600,3,"청록  필러 간격에 맞춘 차체",17,(90,225,186))])
    video=writer(CLIP,f"{W*2}x{51+H+35+44}")
    try:
        for i,(seq,hist,side,delta) in enumerate(frames):
            left=panel(seq,hist,0)
            right=panel(seq,hist,-correction)
            if delta is None:
                msg="같은 노란 차선 관측 없음 · 위치 가설만 표시"
            elif seq<=TRAIN_END:
                msg="두 카메라가 같은 노란 차선을 본 구간 · 간격 추정"
            else:
                msg="고정 횡이동량 검증 구간"
            footer=label_canvas(W*2,44,[(16,7,f"{i/18:.2f}초     {msg}",16,(232,235,228)),(W+16,7,"동일한 노면 · 1 m 격자",16,(232,235,228))])
            frame=np.vstack((headers,np.hstack((left,right)),legend,footer))
            video.stdin.write(frame.tobytes())
            if i==78:
                assert cv2.imwrite(str(DST/"yellow_plan_comparison.png"),frame)
    finally:
        video.stdin.close()
        if video.wait():
            raise RuntimeError("encoder failed")


if __name__=="__main__":
    main()
