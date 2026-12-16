"""Fixed-calibration yellow-lane handoff on the following 20 seconds, clip_00."""
import csv
from collections import deque

import cv2
import duckdb
import numpy as np
from hw4_frame_tracking import Reader

from check_hw4_road_pixels import label_canvas
from fit_hw4_left_yellow import PILLAR_MODEL
from pickup_track import project
from refit_hw4_public import ground
from render_hw4_road_pass import FRONT
from render_hw4_surface_locked import ROOT
from render_hw4_sides import writer

FIRST, STOP, WARM = 552, 1272, 450
OUT = ROOT/"hw4_next20_yellow_alignment.mp4"
TABLE = ROOT/"road_pixel_check"/"next20_yellow_measurements.csv"
STATIONS = np.arange(-7.,14.01,.10)
CYAN, YELLOW = (244,203,73), (56,216,252)
SHIFT = -.42
STATE = {"ok":"공통 차선 관측", "no_pillar":"필러 차선 미검출", "no_front":"과거 전방 관측 부족",
         "no_overlap":"공통 노면 관측 부족", "ambiguous":"동일 차선 확인 어려움"}


def read_metadata():
    path=(ROOT/"data/telemetry.parquet").as_posix()
    rows=duckdb.sql(f"select frame_seq_no,vehicle_speed_mps,heading_change_deg from '{path}' where clip_id='clip_00' and frame_seq_no between 372 and {STOP-1} order by frame_seq_no").fetchall()
    poses={};origin=np.zeros(2);angles={}
    for seq,speed,deg in rows:
        c,s=np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
        rot=np.array([[c,s],[-s,c]])
        if poses:origin+=rot[:,1]*speed/36
        poses[seq]=origin.copy(),rot
        angles[seq]=deg
    assert list(poses)==list(range(372,STOP))
    path=(ROOT/"data/camera_frames.parquet").as_posix()
    rows=duckdb.sql(f"select camera,frame_seq_no,frame_index from '{path}' where clip_id='clip_00' and camera in ('front','left_pillar') and frame_seq_no between {WARM} and {STOP-1} order by frame_seq_no").fetchall()
    mapping={c:{} for c in ('front','left_pillar')}
    for cam,seq,i in rows:mapping[cam][seq]=i
    return poses,angles,mapping


def split_paths(xy):
    if not len(xy):return []
    cuts=(np.linalg.norm(np.diff(xy,axis=0),axis=1)>1.3)
    return [p for p in np.split(xy,np.flatnonzero(cuts)+1) if len(p)>=3]


def detect(im,cam):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    lower=55 if cam=='left_pillar' else 36
    mask=cv2.inRange(hsv,(10,lower,80),(40,255,255))
    b,g,r=im.astype("float32").transpose(2,0,1)
    chroma=(r+g)*.5-b
    brightness=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype("float32")
    mask[:225 if cam=='front' else 205]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    model=FRONT if cam=='front' else PILLAR_MODEL
    paths=[]
    for j in range(1,n):
        x,y,w,h,area=stats[j]
        if area<25 or (h<14 if cam=='front' else w<12):continue
        component=labels[y:y+h,x:x+w]==j
        if cam=='front': rows=component; across=x; along=y
        else: rows=component.T; across=y; along=x
        uv=[];ends=[]
        for k in range(0,len(rows),2):
            idx=np.flatnonzero(rows[k])
            if not len(idx) or idx[-1]-idx[0]>50 or idx[-1]-idx[0]+1<2:continue
            lo,hi=across+idx[0],across+idx[-1]
            if lo<1 or hi>=(638 if cam=='front' else 414):continue
            coord=along+k; mid=(lo+hi)*.5
            # Require paint to stand out on both sides, not just yellowish
            # curb or tree mulch. The intervals are in the native detection view.
            cross=chroma[coord] if cam=="front" else chroma[:,coord]
            light=brightness[coord] if cam=="front" else brightness[:,coord]
            if lo<4 or hi+4>=len(cross):continue
            center=int(round(mid))
            dc=cross[center]-max(cross[lo-4:lo-1].mean(),cross[hi+2:hi+5].mean())
            dl=light[center]-max(light[lo-4:lo-1].mean(),light[hi+2:hi+5].mean())
            if cross[center]<18 or dc<7 or (dl<3 and dc<15):continue
            uv.append((mid,coord) if cam=='front' else (coord,mid))
            ends.append([(lo,coord),(hi,coord)] if cam=='front' else [(coord,lo),(coord,hi)])
        if len(uv)<5:continue
        uv=np.array(uv);xy=ground(model,uv)
        end=ground(model,np.array(ends).reshape(-1,2)).reshape(-1,2,2)
        width=abs(end[:,1,0]-end[:,0,0])
        valid=np.isfinite(xy).all(axis=1)&(xy[:,0]<-.8)&(xy[:,0]>-17)&(width>.025)&(width<.46)
        ymin,ymax=(3,32) if cam=='front' else (-7,8)
        valid&=(xy[:,1]>ymin)&(xy[:,1]<ymax)
        for ids in np.split(np.flatnonzero(valid),np.flatnonzero(np.diff(np.flatnonzero(valid))>1)+1):
            for path in split_paths(xy[ids]):
                if len(path)<(5 if cam=="front" else 9):continue
                a=path[:,1];b=path[:,0]
                if np.ptp(a)<(2.4 if cam=='front' else .22):continue
                slope,intercept=np.polyfit(a,b,1)
                if abs(slope)>.65 or np.percentile(abs(b-(a*slope+intercept)),85)>.22:continue
                paths.append(path[np.argsort(a)])
    return paths


def interp_path(path,ys):
    return np.interp(ys,path[:,1],path[:,0],left=np.nan,right=np.nan)


def closest_curves(paths,ys):
    near=np.full(ys.shape,np.nan);far=near.copy()
    if not paths:return near,far
    values=np.stack([interp_path(p,ys) for p in paths])
    for line in values:near=np.fmax(near,line)
    for line in values:
        far=np.fmax(far,np.where(line<near-1.45,line,np.nan))
    return near,far


def history_curves(history,seq,poses):
    pos,rot=poses[seq]
    samples=[];keys=[]
    for key,world in history:
        if key>=seq:raise ValueError("noncausal source")
        samples.append(closest_curves([(p-pos)@rot for p in world],STATIONS))
        keys.append(key)
    out=np.full((2,len(STATIONS)),np.nan);age=out.copy()
    if samples:
        matrix=np.array(samples)
        for track,i in zip(*np.where(np.isfinite(matrix).sum(axis=0)>=3)):
            idx=np.flatnonzero(np.isfinite(matrix[:,track,i]))[-5:]
            v=matrix[idx,track,i]
            if np.ptp(v)>.85:continue
            out[track,i]=np.median(v)
            age[track,i]=(seq-np.median(np.asarray(keys)[idx]))/36
    return out,age


def measure(pillars,hist,age):
    if not pillars:return "no_pillar",None,None,""
    # Prefer a well-supported marking. Each comparison is evaluated at
    # the same forward stations, with no shift fitted on this clip.
    side=max(pillars,key=lambda p:np.ptp(p[:,1]))
    if not np.isfinite(hist).any():return "no_front",side,None,""
    candidates=[]
    for path in pillars:
        for track,line in enumerate(hist):
            front=np.interp(path[:,1],STATIONS,line)
            keep=np.isfinite(front)
            if keep.sum()<5 or np.ptp(path[keep,1])<.17:continue
            err=path[keep,0]-front[keep]
            med=float(np.median(err))
            lag=float(np.nanmedian(np.interp(path[keep,1],STATIONS,age[track])))
            span=np.ptp(path[keep,1])
            ambiguous=(abs(med)>1.35 or np.percentile(abs(err-med),90)>.4)
            double=np.isfinite(np.interp(path[keep,1],STATIONS,hist[1])).mean()>.6
            name="outer" if track==1 else ("inner" if double else "single")
            if ambiguous:name=""
            result=(med,float(np.median(abs(err))),lag)
            candidates.append((ambiguous, track, -min(span,3),abs(med),path,result,name))
    if not candidates:return "no_overlap",side,None,""
    # Do not choose an arbitrary identity if both front tracks fall within
    # the association gate for the same pillar trace.
    valid=[c for c in candidates if not c[0]]
    trusted=[c for c in valid if not any(other[4] is c[4] and other[1]!=c[1]
             and abs(other[3]-c[3])<.55 for other in valid)]
    c=min(trusted or candidates,key=lambda it:it[:4])
    return ("ok" if trusted else "ambiguous"),c[4],c[5],(c[6] if trusted else "")


def paths_from_samples(x,y):
    ids=np.flatnonzero(np.isfinite(x))
    if not len(ids):return []
    cuts=(np.diff(ids)>1)|(abs(np.diff(x[ids]))>.5)
    return [np.c_[x[p],y[p]] for p in np.split(ids,np.where(cuts)[0]+1) if len(p)>1]


def draw_path(im,uv,color,width=2):
    if len(uv)<2:return
    cv2.polylines(im,[np.rint(uv).astype('int32')],False,color,width,cv2.LINE_AA)


def draw_image(im,path,color):
    uv,z=project(PILLAR_MODEL,np.c_[path,np.zeros(len(path))])
    valid=(z>.2)&(uv[:,0]>-1)&(uv[:,0]<641)&(uv[:,1]>-1)&(uv[:,1]<417)
    ids=np.flatnonzero(valid)
    for group in np.split(ids,np.where(np.diff(ids)>1)[0]+1):
        draw_path(im,uv[group],color)


def bev(hist,side):
    panel=np.full((416,340,3),(28,32,33),np.uint8)
    # Ego axes: +x right, +y forward. The body-only shift is applied once.
    scale=21;origin=np.array([244,233])
    xy=lambda path:origin+path*[scale,-scale]
    for x in range(origin[0]%scale,340,scale):cv2.line(panel,(x,0),(x,415),(42,47,47),1)
    for y in range(origin[1]%scale,416,scale):cv2.line(panel,(0,y),(339,y),(42,47,47),1)
    body=np.array([[-.96,-2.35],[-.96,2.35],[.96,2.35],[.96,-2.35]])+[SHIFT,0]
    cv2.polylines(panel,[np.rint(xy(body)).astype('int32')],True,(211,213,214),1,cv2.LINE_AA)
    cx,cy=np.rint(xy(np.array([SHIFT,0]))).astype(int)
    cv2.arrowedLine(panel,(cx,cy+11),(cx,cy-16),(211,213,214),1,cv2.LINE_AA,tipLength=.25)
    for p in hist:draw_path(panel,xy(p),CYAN)
    if side is not None:draw_path(panel,xy(side),YELLOW,3)
    cv2.putText(panel,"1 m",(10,403),0,.48,(200,206,208),1,cv2.LINE_AA)
    cv2.line(panel,(11,380),(32,380),(200,206,208),2)
    return panel


def run():
    cv2.setNumThreads(2)
    poses,angles,mapping=read_metadata()
    readers={cam:Reader(cam,m) for cam,m in mapping.items()}
    proc=writer(OUT,"980x540")
    header=label_canvas(980,40,[(12,4,"현재 왼쪽 필러",20,(232,235,233)),(654,4,"자차 기준 노면 · 위가 전방",18,(232,235,233))])
    legend=label_canvas(980,37,[(12,5,"하늘색  과거 전방 차선",17,(73,203,244)),(260,5,"노란색  현재 필러 차선 후보",17,(252,216,56)),(654,5,"자차 · 왼쪽 42 cm 고정",16,(210,215,215))])
    history=deque();records=[]
    try:
        for seq in range(WARM,STOP,2):
            front=readers['front'].read(seq)
            fp=detect(front,'front')
            while history and seq-history[0][0]>100:history.popleft()
            if seq>=FIRST:
                left=readers['left_pillar'].read(seq)
                sp=detect(left,'left_pillar')
                h,age=history_curves(history,seq,poses)
                state,side,res,identity=measure(sp,h,age)
                hp=[p for line in h for p in paths_from_samples(line,STATIONS)]
                overlay=left.copy()
                for path in hp:draw_image(overlay,path,CYAN)
                if side is not None:draw_image(overlay,side,YELLOW)
                t=(seq-FIRST)/36
                status=STATE[state]
                if state=="ok":
                    delta=res[0];direction="오른쪽" if delta>=0 else "왼쪽"
                    which={"outer":"바깥선","inner":"안쪽선","single":"단일 대응선"}[identity]
                    status=f"{which}   필러가 전방보다 {direction} {abs(delta)*100:.0f} cm"
                bar=label_canvas(980,47,[(12,7,f"{t:05.2f}초     {status}",18,(237,237,227))])
                frame=np.vstack((header,np.hstack((overlay,bev(hp,side))),legend,bar))
                proc.stdin.write(frame.tobytes())
                records.append([seq,round(t,4),state,identity,*([round(v,4) for v in res] if res else ['','','']),round(angles[seq],3)])
            pos,rot=poses[seq]
            # Keep separate visible segments; don't fill unobserved stations.
            if fp:history.append((seq,[p@rot.T+pos for p in fp]))
    finally:
        for reader in readers.values():reader.cap.release()
        proc.stdin.close()
        if proc.wait():raise RuntimeError("encoding failed")
    with TABLE.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["seq","elapsed_s","state","matched_stripe","pillar_minus_front_m","median_abs_m","front_age_s","heading_deg"]);w.writerows(records)
    print(OUT,len(records))


if __name__=="__main__":run()
