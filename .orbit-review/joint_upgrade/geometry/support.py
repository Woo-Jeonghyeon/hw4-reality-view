"""Associate thin image ridges using angular parallax in calibrated training images."""
from rig import *
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from functools import lru_cache
from collections import defaultdict
import time

@lru_cache(maxsize=None)
def basis2(k,c):
    o,R=cal(k,c)
    f=R[2,:2]/np.linalg.norm(R[2,:2])
    return o,np.array([f[1],-f[0]]),f

def angular(c):
    k=FRAMES[c][0]
    o,r,f=basis2(k,c)
    # Angular rectification aligns gravity despite the wide camera's barrel distortion.
    step=1./K[c][0]
    extent=round(1.05/step)
    t=np.arange(-extent,extent+1)*step
    z=np.arange(-60,81,2)*step
    grid=np.empty((len(z),len(t),3))
    grid[:,:,:2]=np.sin(t[:,None])*r+np.cos(t[:,None])*f
    grid[:,:,2]=z[:,None]
    coords,depth=proj(k,c,grid+o)
    coords[depth<0]=-1
    return t,z,coords.astype(np.float32)

def peaks(c,rgba,remap):
    t,z,coords=remap
    view=cv2.remap(rgba,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(130,130,130,254))
    gray=cv2.cvtColor(view[:,:,:3],cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray=cv2.GaussianBlur(gray,(7,3),1.25)
    objects=cv2.remap(rgba[:,:,3],coords,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=254)
    # A line must show two facing edges at similar bearing over multiple vertical spans.
    # Search both polarities to include dark and bright poles.
    profile=gray.mean(axis=0)
    result=[]
    for sign in (1,-1):
        peaks,prop=find_peaks(-sign*profile,prominence=10,width=(2.7,65),distance=5,wlen=146)
        for i,loc in enumerate(peaks):
            l,h=prop['left_ips'][i],prop['right_ips'][i]
            mid=(l+h)/2
            w=h-l
            if mid-w<0 or mid+w>len(t)-1: continue
            # Reject apparent edges bordering a vehicle, low-confidence border or large sign texture.
            xx=int(round(mid));p=gray[:,xx]
            if (objects[:,xx]==254).mean()>.10:continue
            a,b=gray[:,int(round(mid-.83*w))],gray[:,int(round(mid+.83*w))]
            cont=np.minimum(sign*(a-p),sign*(b-p))
            strong=(cont>12)
            if strong.mean()<.23:continue
            if ((objects[:,xx]==4)|(objects[:,xx]==17)|(objects[:,xx]==93)|(objects[:,xx]==72)|(objects[:,xx]==1)|(objects[:,xx]==87)).mean()<.18:continue
            # Prune short, broad, inconsistent structures.
            if strong.sum()*2<w*.80:continue
            score=np.clip(cont,-8,80).mean()
            if score<5:continue
            theta=np.interp(mid,np.arange(len(t)),t)
            result.append([theta,w/K[c][0],score,sign,np.median(p)])
    return np.asarray(result).reshape(-1,5)

def collect(c):
    src=read(c)
    remap=angular(c)
    records=[]
    for k,im in src.items():
        obs=peaks(c,im,remap)
        o,r,f=basis2(k,c)
        ray=np.sin(obs[:,0,None])*r+np.cos(obs[:,0,None])*f
        records.append(np.column_stack((np.full(len(obs),k),ray,obs)))
    result=np.vstack(records)
    np.save(HERE/(c+'_ridges.npy'),result)
    return result
def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def prep(c):
    rows=np.load(HERE/(c+'_ridges.npy'))
    rays=rows[:,1:3]
    eyes=np.stack([basis2(int(k),c)[0][:2] for k in rows[:,0]])
    return rows,rays,eyes

if __name__=='__main__':
    for c in ('left_pillar','right_pillar','front'):
        tick=time.time()
        result=collect(c)
        print(c,len(result),round(time.time()-tick,3))
