"""Geometric seeds from temporal parallax on the fixed rig, fit views only."""
from dataset import *
from scipy.spatial import cKDTree
cv2.setNumThreads(2)
geom=exp/'geom'
geom.mkdir(exist_ok=True)
@lru_cache(maxsize=60)
def obs(k,c):
    rgb,sem,depth=read(k,c)
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),sem,cv2.resize(depth,(640,416))
def static(a):
    return (a!=2)&(a<250)&(a!=6)&(a!=9)&(a!=11)&(a!=13)&(a!=29)&(a!=52)
def neighbors(k,c):
    t=[j for j in range(600) if train(j,c)]
    i=t.index(k)
    return [t[j] for j in (i-1,i+1,i-3,i+3) if 0<=j<len(t)]
def match(k,c,j,a):
    im,sem,d=obs(k,c)
    ref,s,_=obs(j,c)
    o,R=cal(k,c);p,Q=cal(j,c)
    B=p-o
    # Start with rotation compensation. The second pass checks reversibility.
    q=proj(j,c,xyz(k,c,a,60.))[0].astype('f')
    q,vis,err=cv2.calcOpticalFlowPyrLK(im,ref,a,q,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,winSize=(19,19),maxLevel=3)
    mask=(vis.ravel()!=0)&(err.ravel()<17)&(q[:,0]>5)&(q[:,0]<634)&(q[:,1]>5)&(q[:,1]<410)
    a=a[mask];q=q[mask]
    if not len(a):return np.empty((0,6))
    b,v,_=cv2.calcOpticalFlowPyrLK(ref,im,q,a.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,winSize=(19,19),maxLevel=3)
    x,y=np.rint(q).astype(int).T
    keep=(v.ravel()!=0)&(np.linalg.norm(b-a,axis=1)<1.1)&static(s[y,x])
    a=a[keep];q=q[keep]
    r=rays(c,a)@R;u=rays(c,q)@Q
    r/=np.linalg.norm(r,axis=1,keepdims=True);u/=np.linalg.norm(u,axis=1,keepdims=True)
    dot=(r*u).sum(1);den=np.maximum(1.-dot*dot,1.e-10)
    A=r@B;D=u@B
    lr=(A-dot*D)/den;lu=(A*dot-D)/den
    P=o+lr[:,None]*r
    uv,z=proj(j,c,P);ax=(P-o)@R[2]
    e=np.linalg.norm(uv-q,axis=1);ang=np.sqrt(den)*K[c][0]
    ok=(e<3.4)&(ang>4.5)&(ax>2)&(ax<200)&(z>1.5)&(P[:,2]>-.6)&(P[:,2]<43)
    x,y=np.rint(a).astype(int).T
    return np.column_stack((a,1./np.maximum(ax,.1),d[y,x],ang,e))[ok]
def robust_fit(r,m):
    # Fit inverse depth, where relative mono scale changes per frame.
    # Shift/slope are regularized weakly by a road-plane reference.
    u=np.c_[m,np.ones(len(m))]
    w=1/(.018+r)
    b=np.array([.035,.006])
    for i in range(5):
        residual=np.abs(u@b-r)
        t=w*np.minimum(1.,(.004+.12*r)/(residual+.0001))
        b=np.linalg.solve(u.T@(u*t[:,None])+np.diag([3.,1.]),u.T@(r*t)+[.105,.006])
        b=np.clip(b,[.004,.0035],[.17,.05])
    return b
def fit(k,c):
    im,sem,d=obs(k,c)
    mask=static(sem).astype('u1')
    mask[:4]=0;mask[-5:]=0;mask[:,:5]=0;mask[:,-5:]=0
    a=cv2.goodFeaturesToTrack(im,1600,.0015,5,mask=mask,blockSize=5)
    t=np.vstack([match(k,c,j,a[:,0]) for j in neighbors(k,c)]) if a is not None else np.empty((0,6))
    # Road anchors calibrate mono scale. Do not generate any road splats.
    y,x=np.mgrid[175:408:10,10:636:13];uv=np.c_[x.ravel(),y.ravel()]
    o,R=cal(k,c)
    dr=rays(c,uv)
    inv=-(dr@R)[:,2]/(o[2]*dr[:,2])
    valid=(sem[uv[:,1],uv[:,0]]==6)&(inv>.032)&(inv<.32)
    ip=inv[valid];md=d[uv[valid,1],uv[valid,0]]
    # Subsample ground so its variation cannot dominate the distant landmarks.
    stride=max(1,len(ip)//max(80,len(t)//4))
    b=robust_fit(np.r_[t[:,2],ip[::stride]],np.r_[t[:,3],md[::stride]])
    predicted=b[0]*t[:,3]+b[1]
    clean=(t[:,2]<predicted*3.2+.015)&(t[:,2]>predicted*.20-.002)
    t=t[clean]
    return t.astype('f'),b.astype('f')
def loc(k,c):return geom/f'{k:03}_{c}.npz'
def run():
    start=time.monotonic()
    for i,(k,c) in enumerate(ids()):
        if loc(k,c).exists():continue
        for j in [k]+neighbors(k,c):
            while not path(j,c).exists():time.sleep(2)
        pts,b=fit(k,c)
        np.savez(loc(k,c),pts=pts,b=b)
        if i%30==0:print(i,k,c,len(pts),b.round(4),round(time.monotonic()-start,1))
    print('done')
if __name__=='__main__':run()
