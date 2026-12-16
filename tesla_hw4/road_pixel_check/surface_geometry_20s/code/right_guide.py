"""Track the local direction of confirmed white paint in COLMAP coordinates.

A guide only adjusts where a real photo is sampled. It never generates a
white pixel. In particular a missing dash has no observation and no correction.
"""
from right_warp import corrections,sample_warp
from right_correspondence import strokes
from right_road import *
from right_marks import marks
from collections import deque
from clip import ROT,POSE


def trend(q,seed):
    if not len(q):return None
    x,y=q.T
    keep=(y>=-14.)&(y<=4.3)&(abs(x-seed)<.44+.105*abs(y))
    x,y=x[keep],y[keep]
    if len(x)<6 or np.ptp(y)<4.:return None
    # Robustly remove isolated fragments and the outer edge of a gutter.
    for _ in range(3):
        slope,bias=np.polyfit(y,x,1,w=1./(1.+np.abs(y)*.043))
        err=x-(slope*y+bias)
        keep=abs(err)<max(.10,2.5*np.median(abs(err)))
        x,y=x[keep],y[keep]
        if len(x)<5 or np.ptp(y)<4.:return None
    if abs(slope)>.18 or abs(bias-seed)>.60 or np.median(abs(x-slope*y-bias))>.12:return None
    return np.array([slope,bias])


def guide_residual(model,observed_x,y,slope):
    if model is None or abs(model[0]-slope)>.23:return 0.
    residual=float(observed_x-np.polyval(model,y))
    if abs(residual)>.405:return 0.
    return float(np.clip(residual,-.285,.285))


def near_points(k,group,edge):
    tracks=[[],[]]
    for c,y,x,a,length,start,end in group[0]:
        if .15<=y<=4.15 and x<edge-1.05:tracks[0].append(c)
    for line,a in group[1]:
        q=local_from_world(k,line)
        ok=(q[:,1]>=.20)&(q[:,1]<=3.7)&(abs(q[:,0]-edge)<.53)
        if ok.sum()>=5:tracks[1].extend(line[ok][::6])
    return tracks


def build_guide():
    previous=deque()
    src=marks();models=corrections()
    out=np.zeros((len(SEQ),2,2))
    for k in frame_split()[0]:
        edge=models[k,0]
        group=strokes(k,src[k][1],1)
        now=near_points(k,group,edge)
        while previous and k-previous[0][0]>50:previous.popleft()
        previous.append((k,now))
        for typ in [0,1]:
            obs=[v for _,g in previous for v in g[typ]]
            if len(obs)<6:continue
            q=local_from_world(k,np.asarray(obs))
            close=q[q[:,1]>-4.]
            seed=edge if typ else (np.median(close[:,0]) if len(close) else None)
            if seed is None:continue
            model=trend(q,seed)
            if model is not None:out[k,typ]=model
    return out


def guides(rebuild=False):
    fn=RDIR/'lane_guides.npy'
    if not fn.exists() or rebuild:
        with source_clock(True):g=build_guide()
        np.save(fn,g)
    return np.load(fn)


def residuals(k,view,model,lead,gain,front_weight,lateral_gain):
    # Closest point on each actually observed stroke at this sampling depth.
    # Unknown portions are never completed with synthetic paint.
    values=np.zeros(2)
    for kind in (0,1):
        if not model[k,kind,1]:continue
        slope,bias=model[k,kind]
        x=slope*lead+bias
        u,v=sample_warp(x,lead,view[k],gain,front_weight,lateral_gain)
        choices=[]
        for p in residuals.source[k][1]:
            px,py,power,width=p.T
            if kind==0 and (np.ptp(py)>2.96 or np.median(power)<21):continue
            if kind==1 and np.ptp(py)<2.65:continue
            if np.median(width)<.095:continue
            if py.min()>v+.77 or py.max()<v-1.2:continue
            h=np.clip(v,py.min()+.1,py.max()-.1)
            anchor=np.interp(h,py,px)
            dif=anchor-u
            if abs(dif)>.42:continue
            support=abs(py-h)<.79
            if support.sum()<4:continue
            orient=np.polyfit(py[support],px[support],1)[0]
            if abs(orient)>.24:continue
            target=anchor+(v-h)*orient
            delta=guide_residual([slope,bias],target+(x-u),lead,orient)
            if delta:choices.append((abs(target-u)+.16*abs(v-h),delta))
        if choices:values[kind]=min(choices)[1]
    return values


def adjustments(lead,gain,front_weight,lateral_gain):
    model=guides()
    view=corrections()
    residuals.source=marks()
    rows=np.zeros((len(SEQ),2))
    with source_clock(True):
        for k in frame_split()[0]:
            rows[k]=residuals(k,view,model,lead-.4,gain,front_weight,lateral_gain)
    return rows


def guided_uv(u,v,x,row,delta,amount):
    edge=row[0]
    t=np.clip((x-edge+2.3)/1.85,0.,1.)
    t=t*t*(3.-2.*t)
    # Smooth displacement through the asphalt between the two independent lines.
    return u+amount*(delta[0]*(1.-t)+delta[1]*t),v


if __name__=='__main__':
    a=guides(True)
    print('Guides',np.sum(a[:,:,1]>0,axis=0))
    for y in [3.7,6.4,8.5]:
        q=adjustments(y,1.,1.,.6)
        print(y,'residuals',np.sum(q!=0,axis=0),np.round(np.percentile(q,[5,95],axis=0),3))
