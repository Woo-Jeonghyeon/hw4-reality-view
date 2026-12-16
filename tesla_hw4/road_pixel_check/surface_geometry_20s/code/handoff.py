"""Blind third-view check after a physical marking is seen in front and a pillar."""
from collections import defaultdict
import cv2
import numpy as np
from clip import CAMS,CACHE,SEQ,inside,intersect,screen,source_clock,frame
from observations import gray,road_mask,sample


def unique_targets(rows):
    # One vote per physical image patch and time, irrespective of how many old
    # front exposures happen to match. Rank on appearance, not geometry error.
    chosen=[]
    for r in sorted(rows,key=lambda x:-float(x[7]+.4*x[8])):
        if all(np.linalg.norm(r[5:7]-p[5:7])>=9 for p in chosen):chosen.append(r)
    return np.array(chosen)


def matched_height(row):
    k,j,ci=row[:3].astype(int)
    cam=CAMS[ci]
    uv,vw=row[3:5],row[5:7]
    flat=intersect(k,cam,vw)
    delta=intersect(k,cam,vw,1.)-flat
    hs=np.linspace(-.40,.40,161)
    xyz=flat+delta*hs[:,None]
    front,depth=screen(j,'front',xyz)
    e=np.linalg.norm(front-uv,axis=1)
    i=e.argmin()
    # Angular conditioning and photometric distinctiveness required. Bad pairs
    # revert to the latest confirmed pillar observation on the original plane.
    ok=(i not in (0,len(hs)-1) and depth[i]>2 and e[i]<4 and row[7]>=.76
        and row[8]>=.075 and np.linalg.norm(front[min(i+1,160)]-front[max(0,i-1)])>.35)
    return xyz[i] if ok else flat, bool(ok)


def lk_step(cam,k0,k1,src):
    a,b=gray(k0,cam),gray(k1,cam)
    flat=intersect(k0,cam,src)
    guess,depth=screen(k1,cam,flat)
    ok=inside(guess,depth,11)
    safe=guess.clip([8,8],[631,407]).astype('f')
    lk=dict(winSize=(17,17),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    p,s1,e=cv2.calcOpticalFlowPyrLK(a,b,src,safe.copy(),**lk)
    back,s2,_=cv2.calcOpticalFlowPyrLK(b,a,p,src.copy(),**lk)
    # A different initial search (4 px in both axes) must reach the same raw
    # image feature. This check does not use the proposed surface in either run.
    other,s3,_=cv2.calcOpticalFlowPyrLK(a,b,src,safe+np.float32([4.,-4.]),**lk)
    ok&=(s1.ravel()!=0)&(s2.ravel()!=0)&(s3.ravel()!=0)&(e.ravel()<14)
    ok&=(np.linalg.norm(back-src,axis=1)<.75)&(np.linalg.norm(other-p,axis=1)<.65)
    ok&=inside(p,np.ones(len(p))*2,9)&(sample(road_mask(k1,cam),p)>0)
    return p,ok


def run():
    # Landmark matching is evaluated at 10 Hz in the other experiments.
    # Here all targets between witness and holdout come from the native stream
    # selected by the 30 Hz viewer. None is an input to the depth estimate.
    p=np.load(CACHE/'observations.npz')['pairs']
    rows=[]
    with source_clock(True):
        for k0 in range(0,len(SEQ),3):
            for ci,cam in enumerate(CAMS[1:],1):
                obs=unique_targets(p[(p[:,0]==k0)&(p[:,2]==ci)])
                if not len(obs):continue
                pts=obs[:,5:7].astype('f')
                estimates=[matched_height(row) for row in obs]
                xyz=np.array([a[0] for a in estimates]);use=np.array([a[1] for a in estimates])
                ground=intersect(k0,cam,pts)
                front=np.array([intersect(int(r[1]),'front',r[3:5]) for r in obs])
                ids=np.arange(len(obs))
                for k in range(k0+1,min(len(SEQ),k0+10)):
                    nxt,ok=lk_step(cam,k-1,k,pts)
                    pts=nxt[ok];ids=ids[ok]
                    if not len(ids):break
                    if k-k0 not in (1,3,6,9):continue
                    q0=screen(k,cam,front[ids])[0]
                    q1=screen(k,cam,ground[ids])[0]
                    q2=screen(k,cam,xyz[ids])[0]
                    for ix,i in enumerate(ids):
                        rows.append([k,*obs[i],*pts[ix],*q0[ix],*q1[ix],*q2[ix],int(use[i]),xyz[i,2]])
            if k0%120==0:print('third-view traces',k0,len(rows),flush=True)
    a=np.array(rows)
    np.save(CACHE/'handoff.npy',a)
    for ci in (0,1,2):
        for lag in (1,3,6,9):
            sub=a[((a[:,0]-a[:,1])==lag)&((a[:,3]==ci) if ci else True)]
            if not len(sub):continue
            es=[np.linalg.norm(sub[:,i:i+2]-sub[:,11:13],axis=1) for i in (13,15,17)]
            print(ci,lag,len(sub),int(sub[:,19].sum()),np.round(np.median(es,axis=1),2),np.round(np.percentile(es,90,axis=1),2))


if __name__=='__main__':run()
