"""Extract front temporal depth witnesses and independent front-to-pillar matches."""
from functools import lru_cache
from clip import CAMS, CACHE, SEQ, frame, labels, intersect, screen, to_world, to_ego, world_rays, inside
import cv2
import numpy as np


@lru_cache(maxsize=30)
def gray(k,c):
    return cv2.cvtColor(frame(k,c),cv2.COLOR_BGR2GRAY)


def road_mask(k,c):
    return cv2.erode((labels(k,c)==6).astype('u1'),np.ones((5,5),'u1'))


def sample(image,uv):
    u,v=np.rint(uv).astype(int).T
    return image[v.clip(0,image.shape[0]-1),u.clip(0,image.shape[1]-1)]


def triangulate(j,c,uv,k,d,vw):
    o,r=world_rays(j,c,uv)
    p,u=world_rays(k,d,vw)
    dot=(r*u).sum(1)
    den=np.maximum(1.-dot**2,1e-10)
    a=r@(p-o)
    b=u@(p-o)
    t=(a-dot*b)/den
    s=(a*dot-b)/den
    first=o+t[:,None]*r
    second=p+s[:,None]*u
    return (first+second)*.5, np.linalg.norm(first-second,axis=1), np.sqrt(den)


def temporal_pair(j,k):
    cam='front'
    mask=road_mask(j,cam)
    mask[:228]=0
    mask[404:]=0
    pts=cv2.goodFeaturesToTrack(gray(j,cam),420,.004,5,mask=mask,blockSize=5)
    if pts is None:return []
    uv=pts[:,0]
    xy=intersect(j,cam,uv)
    guess,z=screen(k,cam,xy)
    valid=inside(guess,z,10)&(to_ego(j,xy)[:,1]<45)
    uv,guess=uv[valid],guess[valid].astype('f')
    if not len(uv):return []
    lk=dict(winSize=(19,19),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.012))
    vw,ok,err=cv2.calcOpticalFlowPyrLK(gray(j,cam),gray(k,cam),uv,guess.copy(),**lk)
    back,rev,_=cv2.calcOpticalFlowPyrLK(gray(k,cam),gray(j,cam),vw,uv.copy(),**lk)
    good=ok.ravel().astype(bool)&rev.ravel().astype(bool)&(err.ravel()<14)&(np.linalg.norm(back-uv,axis=1)<.7)
    good&=(sample(road_mask(k,cam),vw)>0)&inside(vw,np.ones(len(vw))*2,7)
    uv,vw=uv[good],vw[good]
    if not len(uv):return []
    xyz,skew,sine=triangulate(j,cam,uv,k,cam,vw)
    p0,z0=screen(j,cam,xyz)
    p1,z1=screen(k,cam,xyz)
    reproj=np.maximum(np.linalg.norm(p0-uv,axis=1),np.linalg.norm(p1-vw,axis=1))
    keep=(z0>2)&(z1>2)&(abs(xyz[:,2])<.85)&(sine>.035)&(reproj<1.1)
    return np.c_[np.full(len(uv),k),np.full(len(uv),j),xyz,uv,vw,sine,reproj][keep]


STEP=.065
YY,XX=np.indices((468,370))
GRID={}
for cam,sign in [('left_pillar',-1),('right_pillar',1)]:
    GRID[cam]=np.dstack([sign*(-5+XX*STEP),-12+YY*STEP,np.zeros_like(XX)])


def warp(k,cam,world):
    uv,z=screen(k,cam,world)
    valid=(z>1)&(uv[:,:,0]>4)&(uv[:,:,0]<635)&(uv[:,:,1]>4)&(uv[:,:,1]<411)
    uv=uv.astype('f')
    pic=cv2.remap(gray(k,cam),uv,None,cv2.INTER_LINEAR)
    road=cv2.remap(road_mask(k,cam),uv,None,cv2.INTER_NEAREST)>0
    return pic,valid&road


def peak(src,dst,x,y,r,search):
    a=src[y-r:y+r+1,x-r:x+r+1]
    reach=r+search
    b=dst[y-reach:y+reach+1,x-reach:x+reach+1]
    response=cv2.matchTemplate(b,a,cv2.TM_CCOEFF_NORMED)
    iy,ix=np.unravel_index(response.argmax(),response.shape)
    if min(ix,iy)==0 or max(ix,iy)==2*search:return None
    score=response[iy,ix]
    if score<.72:return None
    yy,xx=np.ogrid[:2*search+1,:2*search+1]
    gap=score-response[(xx-ix)**2+(yy-iy)**2>25].max()
    if gap<.05:return None
    def vertex(a,b,c):
        return np.clip(.5*(a-c)/min(-.00001,a-2*b+c),-.5,.5)
    sx=vertex(response[iy,ix-1],score,response[iy,ix+1])
    sy=vertex(response[iy-1,ix],score,response[iy+1,ix])
    return np.array([ix-search+sx,iy-search+sy]),score,gap


def pair(j,k,cam,target=None):
    grid=GRID[cam]
    world=to_world(k,grid)
    a,am=warp(j,'front',world)
    b,bm=target if target is not None else warp(k,cam,world)
    valid=cv2.erode((am&bm).astype('u1'),np.ones((9,9),'u1'))
    r,search=10,23
    edge=2*search+r+1
    valid[:edge]=0;valid[-edge:]=0;valid[:,:edge]=0;valid[:,-edge:]=0
    pts=cv2.goodFeaturesToTrack(a,65,.012,10,mask=valid,blockSize=5)
    if pts is None:return []
    result=[]
    sign=-1 if cam=='left_pillar' else 1
    for x,y in np.rint(pts[:,0]).astype(int):
        p=peak(a,b,x,y,r,search)
        if p is None:continue
        d,score,gap=p
        col,row=np.rint(np.array([x,y])+d).astype(int)
        if min(am[y-r:y+r+1,x-r:x+r+1].mean(),bm[row-r:row+r+1,col-r:col+r+1].mean())<.88:continue
        reverse=peak(b,a,col,row,r,search)
        if reverse is None or np.linalg.norm(np.array([col-x,row-y])+reverse[0])>1.5:continue
        g=grid[y,x]
        q=g+np.r_[d*[sign*STEP,STEP],0]
        uv=screen(j,'front',to_world(k,g))[0]
        vw=screen(k,cam,to_world(k,q))[0]
        bgr=sample(frame(j,'front'),uv[None])[0].astype(float)
        yellow=(bgr[1]+bgr[2])*.5-bgr[0]
        result.append([k,j,CAMS.index(cam),*uv,*vw,score,gap,yellow])
    return result


def extract():
    anchors=[]
    matches=[]
    for k in range(0,len(SEQ),3):
        for lag in (6,12):
            if k>=lag:anchors.extend(temporal_pair(k-lag,k))
        for cam in CAMS[1:]:
            b=warp(k,cam,to_world(k,GRID[cam]))
            for lag in (6,12,21,33,48):
                if k>=lag:matches.extend(pair(k-lag,k,cam,b))
        if k%60==0:print(k,len(anchors),len(matches),flush=True)
    np.savez_compressed(CACHE/'observations.npz',front=np.asarray(anchors).reshape(-1,11),pairs=np.asarray(matches).reshape(-1,10))
    print('done',len(anchors),len(matches),flush=True)


if __name__=='__main__':
    extract()
