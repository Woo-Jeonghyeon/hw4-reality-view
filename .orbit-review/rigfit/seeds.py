"""Shared static background initialization. All support checks use fitting photos only."""
from tri import *
from scipy.spatial import cKDTree
from collections import Counter
rng=np.random.default_rng(240)
tree=cKDTree(T[:,:2])
staging=exp/'anchors';staging.mkdir(exist_ok=True)
def filename(k,c):return staging/f'{k:03}_{c}.npy'
def selects():
    return [(k,c) for k,c in ids() if k%15==0 or (k%15==6 and c in ORDER)]
def surface(sem):
    return np.isin(sem,[0,1,4,5,7,8,16,17,18,25,32,38,43,46,48,51,53,61,66,68,72,87,93,94,101,104,128,136,140])
def good_pixels(c,x,y):
    if c=='back':
        # exclude lens hood and extreme distortion.
        return ((x-319.5)**2+(y-202.)**2<208**2)&(y<160)
    if 'repeater' in c:return (x>32)&(x<608)&(y<245)
    return (x>3)&(x<636)&(y>3)&(y<340)
def inverse(t,b,uv,d):
    m=d[uv[:,1],uv[:,0]]
    v=b[0]*m+b[1]
    if len(t)<5:return v,np.zeros_like(v)
    # Local feature interpolation in x/y/relative depth, robust to bad LK tracks.
    def f(x,h):return np.c_[x[:,0],x[:,1]*.85,np.log(.10+h)*46]
    dist,idx=cKDTree(f(t[:,:2],t[:,3])).query(f(uv,m),k=min(10,len(t)))
    z=t[idx,2]
    weights=np.minimum(t[idx,4]/18,1.0)/((1.+.4*t[idx,5])*(dist+5.)**1.4)
    zorder=z.argsort(1)
    cum=np.take_along_axis(weights,zorder,axis=1).cumsum(1)
    median=np.take_along_axis(z,zorder,axis=1)[np.arange(len(uv)),(cum>=cum[:,-1,None]*.5).argmax(1)]
    inliers=np.abs(z-median[:,None])<(.002+.19*median[:,None])
    w=weights*inliers
    avg=(w*z).sum(1)/np.maximum(1.e-8,w.sum(1))
    confidence=np.exp(-dist[:,0]/60)*np.minimum(1.,w.sum(1)/weights.sum(1)*1.5)
    # Scale mono from local inliers where possible, avoiding mono bias at the horizon.
    fallback=np.clip(np.median(t[:,2]/np.maximum(.002,b[0]*t[:,3]+b[1])),.4,2.)*v
    return avg*confidence+fallback*(1-confidence),confidence
def anchor(k,c):
    rng=np.random.default_rng(240+6*k+cams.index(c))
    t=np.load(loc(k,c));im,sem,d=obs(k,c);rgb=read(k,c)[0]
    o,R=cal(k,c)
    stride=3 if c in ORDER else 4
    y,x=np.mgrid[1:416:stride,1:640:stride]
    x=x+rng.integers(0,2,x.shape);y=y+rng.integers(0,2,y.shape)
    x=x.clip(0,639);y=y.clip(0,415)
    hit=surface(sem[y,x])&good_pixels(c,x,y)&(im[y,x]>14)
    if c=='back':hit&=np.isin(sem[y,x],[4,17,72,1])
    uv=np.c_[x[hit],y[hit]]
    if not len(uv):return np.empty((0,16),'f')
    inv,confidence=inverse(t['pts'],t['b'],uv,d)
    z=1/np.clip(inv,1/170,1/2.5)
    u=rays(c,uv);q=(u@R)/u[:,2,None]
    # Bound distances by the observed ray/ground intersection.
    z=np.minimum(z,(o[2]-.25)/np.maximum(.001,-q[:,2]))
    P=o+q*z[:,None]
    center_distance,ix=tree.query(P[:,:2])
    # Exclude free space traversed by the rig, including its projected near path.
    elig=(P[:,2]>.205)&(P[:,2]<42)&(z>3.)&(center_distance>2.30)
    # Penalize seeds with little parallax, keep coverage for the difficult far field.
    color=rgb[uv[:,1],uv[:,0]].astype('f')/255
    r=np.linalg.norm(q,axis=1)
    size=(.66*stride*z/K[c][0])*np.minimum(1.6,r**.85)
    # Eliminate the near-field monocular halo against a bright sky.
    A=R[0]*size[:,None];B=R[1]*size[:,None]
    return np.c_[P,A,B,color,confidence,k+np.zeros_like(z),np.full_like(z,cams.index(c)),z][elig].astype('f')
@lru_cache(maxsize=70)
def reference(k,c):
    while not path(k,c).exists():time.sleep(1)
    rgb,sem,d=read(k,c)
    return cv2.GaussianBlur(rgb,(5,5),1),sem,surface(sem)
def supports(k,c,src):
    # Test agreement with other camera/time combinations. No validation observed.
    P=src[:,:3].astype('d')
    votes=np.zeros((len(P),4),'f')
    photo=src[:,9:12]*255
    for offset in [-60,-30,-15,-6,6,15,30,60,90]:
        j=k+offset
        if not (0<=j<600):continue
        for v in cams:
            if not train(j,v):continue
            if abs(offset)==6 and v!=c:continue
            if abs(offset)>6 and v=='back':continue
            if abs(offset)==15 and v!=c:continue
            o,R=cal(j,v)
            q=(P-o)@R.T
            z=q[:,2]
            good=(z>2)&(z<175)&(abs(q[:,0])<1.25*z)&(abs(q[:,1])<1.*z)
            ii=np.where(good)[0]
            if len(ii)<2:continue
            xy,_=proj(j,v,P[ii])
            x,y=np.rint(xy).astype('i4').T
            take=(x>=3)&(x<637)&(y>=3)&(y<413)&good_pixels(v,x,y)
            if not take.any():continue
            ii=ii[take];x=x[take];y=y[take]
            rgb,sem,surf=reference(j,v);s=sem[y,x]
            delta=np.abs(rgb[y,x]-photo[ii]).mean(1)
            agrees=surf[y,x]
            votes[ii,0]+=agrees
            votes[ii,1]+=(s==2)|(s==6)
            votes[ii,2]+=agrees*np.exp(-delta/24)
            if v!=c:votes[ii,3]+=agrees&(delta<26)
    return votes
def build():
    start=time.monotonic()
    for i,(k,c) in enumerate(selects()):
        file=filename(k,c)
        if file.exists():continue
        while not loc(k,c).exists() or not path(min(597,k+90),'front').exists():time.sleep(1)
        data=anchor(k,c)
        votes=supports(k,c,data)
        np.save(file,np.c_[data,votes])
        if i%30==0:print('anchors',i,k,c,len(data),np.round(votes.mean(0),1),round(time.monotonic()-start,1))
def merge():
    p=np.vstack([np.load(filename(k,c)) for k,c in selects()])
    print('all',len(p))
    ok,bad,sim,cross=p[:,16:20].T
    conf=p[:,12];cam=p[:,14];z=p[:,15]
    hard=(bad>ok*.55+1)|(sim<.14*ok)|((ok<1)&(z<65))|((bad>0)&(ok==0))
    keep=~hard
    print('survived',int(keep.sum()),'cross',int(((cross>=1)&keep).sum()))
    quality=(sim+.2)/(ok+bad+.35)+.15*conf+.06*(cross>=1)+.04*np.minimum(ok,6)
    quality-=.08*(cam>=3)
    # A single surface can be observed along a sequence. Merge duplicate observations,
    # retaining the best supported color/axes instead of averaging across edges.
    size=np.linalg.norm(p[:,3:6],axis=1)
    step=np.clip(size*1.18,.095,.46)
    level=np.clip(np.rint(np.log2(step/.095)),0,2).astype('i8')
    ijk=np.floor(p[:,:3]/(.095*2**level[:,None])).astype('i8')
    key=(level<<54)+((ijk[:,0]+12000)<<36)+((ijk[:,1]+12000)<<18)+ijk[:,2]
    idx=np.where(keep)[0]
    sort=idx[np.argsort(-quality[idx])]
    ix=sort[np.unique(key[sort],return_index=True)[1]]
    if len(ix)>1150000:
        # Preserve spatial coverage at varying scales, no frame-specific overrides.
        ix=rng.choice(ix,size=1150000,replace=False,p=(.12+quality[ix])/(.12+quality[ix]).sum())
    a=p[ix,:12].copy()
    opacity=np.clip(.12+.18*quality[ix]-.045*(cam[ix]>=3),.075,.45)
    a=np.column_stack([a,opacity]).astype('f')
    print('unique',len(a),'sizes',np.percentile(size[ix],[5,50,95]),'by cam',np.bincount(cam[ix].astype(int)))
    np.save(exp/'seed.npy',a)
    np.save(exp/'info.npy',p[ix,12:])
if __name__=='__main__':
    build();merge()
