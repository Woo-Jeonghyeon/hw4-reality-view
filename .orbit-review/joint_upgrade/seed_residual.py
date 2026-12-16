"""Recover train-only multi-frame structure where calibrated baseline rays have large errors.
Uses FB optical flow, triangulation and independent observations. No class-specific geometry.
"""
from common import *
from functools import lru_cache
from scipy.spatial import cKDTree
from optimize import target_data
from collections import Counter
set_pose()
D=HOME/'data'
index={tuple(q):i for i,q in enumerate(json.loads((D/'rays.json').read_text()))}
orig={key:i for i,key in enumerate(ds.ids())}
gt=target_data()
res=np.load(D/'rays.npy',mmap_mode='r')
assert all(ds.train(*pair) for pair in index)
swept=cKDTree(EXPOSURES[:,:2])

@lru_cache(18)
def frame(k,c):
    pic=gt[orig[k,c]]
    im=cv2.cvtColor(pic[:,:,:3],cv2.COLOR_RGB2GRAY)
    return im,pic

def match(k,c,j,uv):
    im,t=frame(k,c)
    ref,pic=frame(j,c)
    o,r=ds.cal(k,c)
    eye,rot=ds.cal(j,c)
    # Coarse depth is an initialization only, never a point measurement.
    q=ds.proj(j,c,ds.xyz(k,c,uv,45.))[0].astype('f')
    p,v,e=cv2.calcOpticalFlowPyrLK(im,ref,uv,q,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,winSize=(15,15),maxLevel=3)
    back,v2,e2=cv2.calcOpticalFlowPyrLK(ref,im,p,uv.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,winSize=(15,15),maxLevel=3)
    # OpenCV leaves error entries undefined for unsuccessful matches.
    e=np.where(v>0,e,np.float32(1e4))
    keep=(v.ravel()>0)&(v2.ravel()>0)&(e.ravel()<17)&(np.linalg.norm(back-uv,axis=1)<1.3)
    keep&=(p[:,0]>=4)&(p[:,0]<635)&(p[:,1]>4)&(p[:,1]<340)
    pp=pic[p[:,1].round().astype('i').clip(0,415),p[:,0].round().astype('i').clip(0,639)]
    keep &= pp[:,3]==1
    # Closest points of the two normalized rays; baseline must give measurable parallax.
    a=ds.rays(c,uv)@r
    b=ds.rays(c,p)@rot
    a/=np.linalg.norm(a,axis=1)[:,None]
    b/=np.linalg.norm(b,axis=1)[:,None]
    dot=(a*b).sum(1)
    den=1.-dot**2
    offset=eye-o
    sa=a@offset;sb=b@offset
    la=(sa-dot*sb)/np.maximum(den,1e-9)
    lb=(dot*sa-sb)/np.maximum(den,1e-9)
    P=(eye+lb[:,None]*b+o+la[:,None]*a)/2
    projected,z=ds.proj(j,c,P)
    ax=(P-o)@r[2]
    reproj=np.linalg.norm(projected-p,axis=1)
    parallax=ds.lens(c)[0]*np.sqrt(np.maximum(den,0))
    keep &= (ax>2.4)&(ax<125)&(z>2.)&(reproj<1.1)&(parallax>4.)&(P[:,2]>.22)&(P[:,2]<35)
    return np.where(keep,1./np.maximum(ax,.1),0.),np.where(keep,parallax/(1+reproj**2+e.ravel()*.06),0.),p
def collect(k,c,count):
    gray,target=frame(k,c)
    bad,miss=res[index[k,c]].transpose(2,0,1)
    priority=.8*bad+.2*miss
    elig=(target[:,:,3]==1)&(priority>18)
    features=cv2.goodFeaturesToTrack(gray,count,.0018,3,mask=elig.astype('u1'),blockSize=4)
    if features is None:return
    uv=features[:,0].copy()
    js=[j for j in (k-6,k-3,k+3,k+6) if (j,c) in index]
    if len(js)<2 or len(uv)<4:return
    measured=[match(k,c,j,uv) for j in js]
    inv,w,px=[np.stack(col,axis=1) for col in zip(*measured)]
    # Require two separately matched rays to agree in inverse depth.
    agree=np.abs(inv[:,:,None]-inv[:,None,:])<(.055*inv[:,:,None]+.0011)
    mass=agree@w[:,:,None]
    win=np.argmax(mass[:,:,0],axis=1)
    a=np.arange(len(uv))
    wt=agree[a,win]*w
    sumw=wt.sum(1)
    q=(inv*wt).sum(1)/np.maximum(1.e-5,sumw)
    ok=((wt>0).sum(1)>=2)&(sumw>9)&(q>.0085)
    z=1./np.maximum(.0001,q)
    xyz=ds.xyz(k,c,uv,z)
    ok&=(xyz[:,2]>.26)&(xyz[:,2]<32)&(swept.query(xyz[:,:2])[0]>2.45)
    if not ok.any():return
    xyz=xyz[ok];uv=uv[ok];wt=wt[ok];px=px[ok];z=z[ok]
    x,y=uv.T.round().astype('i')
    rgb=target[y,x,:3].astype(float)
    score=priority[y,x]
    votes=np.zeros(len(uv),int);cross=votes.copy();reject=votes.copy()
    total_rgb=rgb.copy();weight=np.ones(len(uv))
    # Separate later/earlier images and different lenses check for floaters.
    checks=[(j,c) for j in js]+[(k+l,c) for l in (-15,-9,9,15)]
    extra=[(-24,'front'),(-12,'front'),(12,'front')] if c!='front' else [(12,'left_pillar'),(12,'right_pillar'),(24,'left_pillar'),(24,'right_pillar')]
    checks.extend((k+delta,cam) for delta,cam in extra)
    for ji,(j,v) in enumerate(checks):
        if (j,v) not in index:continue
        pu,sz=ds.proj(j,v,xyz)
        good=(sz>1.6)&(pu[:,0]>3)&(pu[:,0]<636)&(pu[:,1]>3)&(pu[:,1]<339)
        if not good.any():continue
        tx,ty=np.rint(pu).astype('i').T
        pic=gt[orig[j,v]][ty.clip(0,415),tx.clip(0,639)]
        err=np.abs(pic[:,:3]-rgb).mean(1)
        consistent=(pic[:,3]==1)&good&(err<25)
        if ji<len(js):
            consistent &= (np.linalg.norm(pu-px[:,ji],axis=1)<2.25)&(wt[:,ji]>0)
        reject+=good&((pic[:,3]==2)|(pic[:,3]==3))
        votes+=consistent
        cross+=consistent&(c!=v)
        strength=consistent*np.exp(-np.square(err/20))
        total_rgb+=strength[:,None]*pic[:,:3]
        weight+=strength
    ok=(votes>=2)&(reject<=np.maximum(1.,votes*.35))&(weight>2.0)
    if not ok.any():return
    # New point footprints scale with angular resolution and depth. Never stamp ground.
    o,R1=ds.cal(k,c)
    sigma=np.clip(1.38*z/ds.lens(c)[0],.022,.36)
    A=sigma[:,None]*R1[0]
    B=sigma[:,None]*R1[1]
    alpha=np.clip(.12+.037*votes,.19,.39)
    quality=np.minimum(140,score)*np.sqrt(weight)*(1+.23*np.minimum(cross,2))*(1.+.17*np.minimum(1.,(15./z)))
    return np.column_stack([xyz,A,B,total_rgb/weight[:,None]/255,alpha,quality,votes,cross,k+np.zeros(len(z)),ORDER.index(c)+np.zeros(len(z)),z])[ok].astype('f')

def select(seeds,limit):
    # Keep the best supported measurement in each scene-adaptive cell.
    step=np.minimum(.28,np.maximum(.045,np.linalg.norm(seeds[:,3:6],axis=1)*.88))
    layer=np.clip(np.rint(np.log2(step/.045)),0,3).astype('i8')
    p=np.floor(seeds[:,:3]/(.045*2**layer[:,None])).astype('i8')
    key=(layer<<54)+((p[:,0]+20000)<<36)+((p[:,1]+20000)<<18)+p[:,2]
    j=np.argsort(-seeds[:,13],kind='stable')
    use=j[np.sort(np.unique(key[j],return_index=True)[1])]
    print('Raw',len(key),'unique',len(use),'budget',limit)
    # Cap domination by any one camera or one densely textured time interval.
    quan=seeds[use]
    counts=Counter()
    out=[]
    cap=int(np.ceil(limit/len(index)*2.5))
    for ii,(k,c) in enumerate(quan[:,16:18]):
        if counts[k,c]>=cap:continue
        out.append(ii)
        counts[k,c]+=1
        if len(out)>=limit:break
    return quan[out]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--features',type=int,default=850)
    p.add_argument('--limit',type=int,default=37000)
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--tag',default='depth')
    args=p.parse_args()
    pool=[];t0=time.perf_counter()
    for i,(k,c) in enumerate(index):
        if (k//3)%args.step:continue
        data=collect(k,c,args.features)
        if data is not None:pool.append(data)
        if i%60==0:print('fit',i,sum(map(len,pool)),'candidates',round(time.perf_counter()-t0,2),'s',flush=True)
    p=np.vstack(pool)
    points=select(p,args.limit)
    assert np.isfinite(points).all() and np.all(points[:,14]>=2)
    np.save(HOME/(args.tag+'.npy'),points[:,:13])
    np.save(HOME/(args.tag+'_meta.npy'),points[:,13:])
    print('approved',len(points),'other lens votes',int(np.sum(points[:,15]>0)), 'by lens',np.bincount(points[:,17].astype(int)),'elapsed',round(time.perf_counter()-t0,2))
if __name__=='__main__':main()
