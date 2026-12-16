import csv
from collections import deque
import cv2
import numpy as np
from validate_hw4_next20_yellow import (
    FIRST, STOP, WARM, FRONT, PILLAR_MODEL, ROOT, Reader, read_metadata,
    detect, history_curves, measure, STATIONS, draw_image, bev, label_canvas,
    writer, project, paths_from_samples,
)

# Road grid: lateral axis, right positive; longitudinal axis, forward positive.
X = np.arange(-19, 0, .025)
Y = np.arange(-4, 6.01, .10)
xx, yy = np.meshgrid(X, Y)
GRID = np.stack([xx, yy], axis=-1)
def road_patch(im, model, local):
    uv, depth = project(model, np.dstack((local, np.zeros(local.shape[:2]))))
    u, v = uv.transpose(2, 0, 1)
    ok = (depth > 0.5) & (u > 2) & (u < 637) & (v > 210) & (v < 413)
    pix = cv2.remap(im, u.astype('f'), v.astype('f'), cv2.INTER_LINEAR)
    pix[~ok] = 0
    return pix, ok

def white_pair(front, side, poses, key, seq):
    p, r = poses[seq]
    fp, fr = poses[key]
    front_grid = ((GRID @ r.T + p) - fp) @ fr
    return road_patch(front, FRONT, front_grid), road_patch(side, PILLAR_MODEL, GRID)

def source_lag(t):
    return 52 if t < 5 else 20

# Hand-identified solid border on the vehicle side of each hatched area.
# Search windows follow its approximate pixel location separately in the two
# rectified views. The fitted positions come solely from image gradients.
def border_guide(t, camera):
    if 0 <= t <= 3.55:
        ts = [0, 1.25, 2.5, 3, 3.55]
        if camera == 'front':
            at_one = [-8.85, -9.0, -9.48, -9.55, -9.36]
            slope = -.045
        else:
            at_one = [-10.3, -10.35, -10.35, -10.35, -10.55]
            slope = .18
    elif 7.65 <= t <= 9.95:
        ts = [7.65, 8, 8.5, 9, 9.5, 9.95]
        if camera == 'front':
            at_one = [-3.12, -3.53, -4.05, -4.78, -5.37, -5.73]
            slope = -.080
        else:
            at_one = [-2.72, -3.06, -3.77, -4.44, -5.08, -5.65]
            slope = -.045
    else:
        return None
    return np.interp(t, ts, at_one) + slope * (Y - 1)

def extract_white(patch, guess, front):
    pix, ok = patch
    gray = cv2.cvtColor(pix, cv2.COLOR_BGR2GRAY).astype('f')
    gray = cv2.GaussianBlur(gray,(5,3),1.)
    b,g,r = pix.astype('f').transpose(2,0,1)
    delta = 4
    fall = np.roll(gray,delta,axis=1) - np.roll(gray,-delta,axis=1)
    yellow = np.roll((r+g)*.5-b, delta, axis=1)
    allowed = (np.abs(X[None,:]-guess[:,None]) < 1.02) & (yellow < 21)
    # Both sides of the paint-to-asphalt edge must lie inside the source frame.
    valid = cv2.erode(ok.astype('uint8'),np.ones((3,17),np.uint8)).astype(bool)
    score = np.where(allowed & valid, fall, -10000.)
    idx = score.argmax(axis=1)
    strength = score[np.arange(len(Y)),idx]
    use = strength >= (6 if front else 10)
    if use.sum() < 10:
        return np.full_like(Y,np.nan)
    # Remove isolated competing markings (arrows, hatch bars). Constrain only
    # to a locally smooth edge in this camera, independent of the other one.
    y, x = Y[use], X[idx[use]]
    pairs = np.linspace(0,len(y)-1,min(15,len(y))).astype(int)
    best_count = 0
    model = None
    for j,i in enumerate(pairs):
        for k in pairs[j+1:]:
            if y[k]-y[i] < 1.:continue
            slope=(x[k]-x[i])/(y[k]-y[i])
            if abs(slope)>.55:continue
            intercept=x[i]-slope*y[i]
            count=np.count_nonzero(abs(x-(intercept+slope*y))<.105)
            if count>best_count:
                best_count=count
                model=(slope,intercept)
    if model is None:return np.full_like(Y,np.nan)
    use &= abs(X[idx]-np.polyval(model,Y)) < .13
    return np.where(use,X[idx],np.nan)

def consecutive(mask):
    indices=np.flatnonzero(mask)
    if not len(indices):return indices
    return max(np.split(indices,np.where(np.diff(indices)>1)[0]+1),key=len)

def comparison(stations, front, side):
    ids=consecutive(np.isfinite(front)&np.isfinite(side))
    if len(ids)<21:return None
    y=stations[ids]
    ff=np.polyfit(y,front[ids],1)
    sf=np.polyfit(y,side[ids],1)
    for samples,fit in [(front[ids],ff),(side[ids],sf)]:
        if np.percentile(abs(samples-np.polyval(fit,y)),90)>.09:return None
    mid=y.mean()
    delta=np.polyval(sf,mid)-np.polyval(ff,mid)
    angle=np.degrees(np.arctan(sf[0])-np.arctan(ff[0]))
    return (float(delta),float(angle),np.c_[front[ids],y],np.c_[side[ids],y])

def yellow_comparison(side,hist,age):
    state,path,_,identity=measure(side,hist,age)
    if state!='ok':return None,state
    ref=hist[int(identity=='outer')]
    side_x=np.interp(STATIONS,path[:,1],path[:,0],left=np.nan,right=np.nan)
    for a,b in zip(path[:-1],path[1:]):
        if b[1]-a[1]>.35:
            side_x[(STATIONS>a[1])&(STATIONS<b[1])]=np.nan
    res=comparison(STATIONS,ref,side_x)
    return res,identity if res else 'short_or_irregular'

def white_comparison(front,side,poses,key,seq,t):
    guesses=[border_guide(t,c) for c in ['front','pillar']]
    if guesses[0] is None:return None,'unverified_identity'
    patches=white_pair(front,side,poses,key,seq)
    fx=extract_white(patches[0],guesses[0],True)
    sx=extract_white(patches[1],guesses[1],False)
    res=comparison(Y,fx,sx)
    return res,'hatch_outer_edge' if res else 'short_or_irregular'

OUT=ROOT/'hw4_next20_yellow_white.mp4'
TABLE=ROOT/'road_pixel_check/next20_yellow_white.csv'
def run():
    cv2.setNumThreads(2)
    poses,_,maps=read_metadata()
    rf=Reader('front',maps['front'])
    rs=Reader('left_pillar',maps['left_pillar'])
    history=deque()
    images={}
    labels=[(12,5,'현재 왼쪽 필러',21,(230,236,240)),(650,5,'자차 기준 노면 · 왼쪽 42 cm 고정',17,(230,236,240))]
    header=label_canvas(980,38,labels)
    legend=label_canvas(980,32,[(12,4,'하늘색  과거 전방',16,(73,203,244)),(224,4,'노란색  필러 노란선',16,(252,216,56)),(475,4,'흰색  필러 흰 실선',16,(245,245,245)),(698,4,'+  필러가 오른쪽',16,(214,218,218))])
    proc=writer(OUT,'980x552')
    records=[]
    try:
        for seq in range(WARM,STOP,2):
            t=(seq-FIRST)/36
            front=rf.read(seq)
            images[seq]=front
            images.pop(seq-56,None)
            while history and seq-history[0][0]>100: history.popleft()
            if seq>=FIRST:
                side=rs.read(seq)
                key=seq-source_lag(t)
                ref,age=history_curves(history,seq,poses)
                yellow,ystatus=yellow_comparison(detect(side,'left_pillar'),ref,age)
                white,wstatus=white_comparison(images[key],side,poses,key,seq,t)
                panel=bev([],None)
                overlay=side.copy()
                lines=[(12,4,f'{t:05.2f}초',18,(235,235,235))]
                for name,title,res,state,color,x in [('yellow','노란선',yellow,ystatus,(56,216,252),115),('white','흰 실선',white,wstatus,(245,245,245),520)]:
                    row=[seq,round(t,4),name,state]
                    if res:
                        dx,ang,fp,sp=res
                        row.extend([round(dx,4),round(ang,3),round(sp[0,1],2),round(sp[-1,1],2),key if name=='white' else ''])
                        msg=f'{title}   {dx*100:+.0f} cm    {ang:+.1f}°'
                        for path,ink in [(fp,(244,203,73)),(sp,color)]:
                            draw_image(overlay,path,ink)
                            screen=np.rint([244,233]+path*[21,-21]).astype('int32')
                            cv2.polylines(panel,[screen],False,ink,2,cv2.LINE_AA)
                    else:
                        msg=f'{title}   비교 보류'
                        row+=['']*5
                    records.append(row)
                    lines.append((x,4,msg,18,(232,235,236)))
                footer=label_canvas(980,66,lines+[(12,36,'좌우 차이 · 방향각 차이     |     두 카메라에서 같은 선이 2 m 이상 이어지는 구간',15,(187,196,201))])
                proc.stdin.write(np.vstack((header,np.hstack((overlay,panel)),legend,footer)).tobytes())
            fp=detect(front,'front')
            if fp:
                p,r=poses[seq]
                history.append((seq,[path@r.T+p for path in fp]))
    finally:
        rf.cap.release();rs.cap.release()
        proc.stdin.close()
        if proc.wait():raise RuntimeError('encoding failed')
    with TABLE.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['pillar_seq','seconds','paint','state','pillar_minus_front_m','pillar_minus_front_deg','y_begin_m','y_end_m','white_front_seq'])
        w.writerows(records)
    print(OUT,TABLE,flush=True)

if __name__=='__main__':
    run()
