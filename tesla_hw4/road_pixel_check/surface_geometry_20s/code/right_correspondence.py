"""Causal correspondence of camera-observed dash ends and longitudinal white edges.

No rendered image, hand-specified scene position or future exposure is read. The
camera-to-pavement map is fixed; this estimates residuals only in photo sampling.
"""
from right_road import *
from clip import POSE,ROT
from right_marks import marks
from collections import deque
from functools import lru_cache
import json


def strokes(k,group,cam):
    result=[[],[]]
    for p in group:
        x,y,quality,width=p.T
        span=np.ptp(y)
        mid_x=np.median(x)
        if not (2.9<mid_x<9.4 and np.median(width)>=.105):continue
        if span<.56 or np.median(quality)<(14 if cam==0 else 17):continue
        w=world_from_local(k,p[:,:2])
        slope=np.polyfit(y,x,1)[0]; angle=np.arctan(slope)+POSE[k,2]
        if abs(slope)>.26:continue
        if span<=2.65 and mid_x<6.75 and np.median(quality)>(17 if cam==0 else 22):
            if cam==1 and y[0]<-1.32:continue
            if y[-1]>22.3:continue
            # The midpoint, tangent, length and both endpoints remain attached.
            result[0].append((w.mean(0),y.mean(),mid_x,angle,span,w[0],w[-1]))
        elif span>3.32 and mid_x>4.35:
            result[1].append((w,angle))
    return result


def correspondence():
    src=marks()
    prior=deque()
    pairs=[]
    with source_clock(True):
        for k in frame_split()[0]:
            now=[strokes(k,group,cam) for cam,group in enumerate(src[k])]
            while prior and prior[0][0]<k-64:prior.popleft()
            dashes,solids=now[1]
            for c,y,x,a,length,start,end in dashes:
                if not .35<y<3.8:continue
                for j,old in prior:
                    for cam,groups in enumerate(old):
                        candidates=[]
                        for m,u,v,b,L,beg,fin in groups[0]:
                            if u<=y+.75 or abs(a-b)>.24 or abs(L-length)>.95:continue
                            dx,dy=(c-m)@ROT[j]
                            if abs(dx)>.58 or abs(dy)>1.75:continue
                            ds=((start-beg)@ROT[j])[1];de=((end-fin)@ROT[j])[1]
                            if max(abs(ds),abs(de))>1.95:continue
                            score=(dx/.32)**2+(dy/1.28)**2+((a-b)/.16)**2
                            candidates.append((score,[k,j,cam,0,u,v,dx,dy,a-b,ds,de]))
                        if candidates:pairs.append(min(candidates,key=lambda a:a[0])[1])
            for line,a in solids:
                xy=local_from_world(k,line)
                keep=(xy[:,1]>.5)&(xy[:,1]<3.8)
                if keep.sum()<8:continue
                world=line[keep][::3]
                for j,old in prior:
                    if not (old[0][1] or old[1][1]):continue
                    q=local_from_world(j,world)
                    if q[:,1].min()>22.3:continue
                    for cam,groups in enumerate(old):
                        best=None
                        for w,b in groups[1]:
                            if abs(a-b)>.20:continue
                            l=local_from_world(j,w)
                            valid=(q[:,1]>=l[0,1])&(q[:,1]<=l[-1,1])
                            if valid.sum()<3:continue
                            ref=q[valid]
                            ix=np.interp(ref[:,1],l[:,1],l[:,0])
                            d=ref[:,0]-ix
                            dx=float(np.median(d))
                            if abs(dx)>.67 or np.median(abs(d-dx))>.075:continue
                            score=abs(dx)+.25*abs(a-b)
                            record=[k,j,cam,1,ref[:,1].mean(),ix.mean(),dx,0.,a-b,0.,0.]
                            if best is None or best[0]>score:best=(score,record)
                        if best:pairs.append(best[1])
            prior.append((k,now))
    return np.asarray(pairs)


def matched(rebuild=False):
    path=RDIR/'pairs.npy'
    if not path.exists() or rebuild:np.save(path,correspondence())
    return np.load(path)


if __name__=='__main__':
    m=matched(True)
    for cam in (0,1):
        for typ in (0,1):
            b=m[(m[:,2]==cam)&(m[:,3]==typ)]
            print('Camera',cam,'type',typ,'pairs',len(b),'close frames',len(np.unique(b[:,0])))
            for y in [3,5,7,9,11,13,15,17,19,21]:
                use=b[(b[:,4]>=y-1)&(b[:,4]<y+1)]
                if len(use)<10:continue
                q=use[:,6:8];med=np.median(q,axis=0)
                print(y,len(q),'median / MAD',np.round(med,3),np.round(np.median(abs(q-med),axis=0),3))
