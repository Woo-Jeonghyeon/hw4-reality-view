"""Independent pixel-space stripe centerlines, including mark-only validation."""
from functools import lru_cache
import pickle
import cv2
import numpy as np
from clip import CAMS, CACHE, frame, labels, intersect, screen, to_ego, SEQ, source_clock


@lru_cache(maxsize=100)
def marks(k,cam):
    im=frame(k,cam)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
    b,g,r=im.astype('f').transpose(2,0,1)
    yellow=.5*(r+g)-b
    broad=cv2.GaussianBlur(gray,(0,0),9)
    road=cv2.dilate((labels(k,cam)==6).astype('u1'),np.ones((7,7),'u1'))>0
    road[:198]=False
    front=(cam=='front')
    result=[]
    for kind,mask in [('yellow',(yellow>18)&(r>b+12)&(g>b+9)&(gray>70)),
                      ('white',(np.ptp(im,axis=2)<39)&(yellow<20)&(gray>95)&(gray>broad+5.5))]:
        raw=(mask&road).astype('u1')
        cc=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((3,3),'u1'))
        n,component,stats,_=cv2.connectedComponentsWithStats(cc)
        for i in range(1,n):
            x,y,w,h,area=stats[i]
            if area<20 or (h if front else w)<(12 if front else 25):continue
            ref=component[y:y+h,x:x+w]==i
            mat=ref if front else ref.T
            base=x if front else y
            pts=[]
            for u,row in enumerate(mat):
                if u%3:continue
                ind=np.flatnonzero(row)+base
                if len(ind)<2 or ind[-1]-ind[0]>43 or (np.diff(ind)>1).any():continue
                lo,hi=ind[0],ind[-1]
                along=(y if front else x)+u
                feature=yellow if kind=='yellow' else gray
                values=feature[along] if front else feature[:,along]
                wing=min(9,max(3,hi-lo))
                if lo<=wing+2 or hi>=len(values)-wing-2:continue
                outside=max(values[lo-wing-1:lo-1].mean(),values[hi+2:hi+wing+2].mean())
                inside=values[lo:hi+1].mean()
                if inside-outside<(6 if kind=='yellow' else 7):continue
                weights=np.maximum(values[lo:hi+1]-outside,1)
                center=np.average(ind,weights=weights)
                pts.append([center,along] if front else [along,center])
            if len(pts)<(4 if front else 7):continue
            pts=np.array(pts)
            # Split disconnected segments. Do not connect one dash to the next.
            breaks=np.flatnonzero((np.linalg.norm(np.diff(pts,axis=0),axis=1)>14))+1
            for seg in np.split(pts,breaks):
                if len(seg)<(4 if front else 7):continue
                q=intersect(k,cam,seg)
                ego=to_ego(k,q)
                good=(np.linalg.norm(ego[:,:2],axis=1)<42)&(np.linalg.norm(ego[:,:2],axis=1)>1.0)
                if good.mean()<.7:continue
                seg=seg[good]
                if len(seg)>=(4 if front else 7):
                    result.append((kind,seg))
    return result


def interp_segments(uv):
    # Along the pillar image x the stripes must be single valued, without folds.
    if len(uv)<3:return None
    dx=np.diff(uv[:,0])
    if (dx<-.2).mean()>.78:uv=uv[::-1]
    if (np.diff(uv[:,0])<-.2).mean()>.12:return None
    uv=uv[np.argsort(uv[:,0])]
    if np.ptp(uv[:,0])<19:return None
    return uv


def normal_dist(uv,xs,ys,norm_scale):
    uv=interp_segments(uv)
    if uv is None:return np.full(len(xs),np.nan)
    vs=np.interp(xs,uv[:,0],uv[:,1],left=np.nan,right=np.nan)
    return (vs-ys)/norm_scale


def collect():
    records=[]
    # Freeze associations on the planar reference. All alternatives use these
    # same side pixels. The native side mask is independent of the front track.
    for k in range(0,len(SEQ),3):
        for cam in CAMS[1:]:
            side=marks(k,cam)
            if not side:continue
            owned={}
            for lag in (6,12,21,33,48):
                j=k-lag
                if j<0:continue
                for kind,seg in marks(j,'front'):
                    world=intersect(j,'front',seg)
                    uv,z=screen(k,cam,world)
                    uv=interp_segments(uv[(z>1)&(uv[:,0]>-30)&(uv[:,0]<670)&(uv[:,1]>160)&(uv[:,1]<465)])
                    if uv is None:continue
                    candidates=[]
                    for idx,(category,p) in enumerate(side):
                        if category!=kind:continue
                        lo=max(p[0,0]+1,uv[0,0]+1,6)
                        hi=min(p[-1,0]-1,uv[-1,0]-1,632)
                        if hi-lo<28:continue
                        xs=np.arange(lo+2,hi-1,5)
                        ys=np.interp(xs,p[:,0],p[:,1])
                        ny=np.sqrt(1+(np.gradient(ys,xs))**2)
                        residual=normal_dist(uv,xs,ys,ny)
                        d=np.median(abs(residual))
                        if not np.isfinite(d) or d>36:continue
                        if np.percentile(abs(residual-np.median(residual)),90)>9:continue
                        candidates.append((d,idx,xs,ys,ny))
                    if not candidates:continue
                    candidates.sort(key=lambda c:c[0])
                    d,idx,xs,ys,ny=candidates[0]
                    if any(abs(d2-d)<6 and max(xs[0],xs2[0])<min(xs[-1],xs2[-1])-18
                           for d2,_,xs2,_,_ in candidates[1:]):continue
                    # For one target segment use one source observation. Choose
                    # raster coverage, not the hypothesis with the smallest residual.
                    score=(len(xs),-abs(lag-21))
                    if idx not in owned or score>owned[idx][0]:
                        owned[idx]=(score,dict(k=k,j=j,cam=cam,kind=kind,seg=seg,xs=xs,ys=ys,ny=ny))
            records.extend(v[1] for v in owned.values())
        if k%90==0:print(k,len(records),flush=True)
    with (CACHE/'markings.pkl').open('wb') as f:pickle.dump(records,f)
    print('independent marking segments',len(records),flush=True)


if __name__=='__main__':
    with source_clock(False):collect()
