"""Parallax references independent of Gaussian depth, with round-trip and a third frame check."""
from samples import *
@lru_cache(20)
def mono(k,c):
    img=images[index[k,c]]
    return cv2.cvtColor(np.ascontiguousarray(img[:,:,:3]),cv2.COLOR_RGB2GRAY),np.ascontiguousarray(img[:,:,3])
def nearby(k,c):
    kk=sorted(q for q,v in index if v==c)
    return [(q,p) for d in (1,-1) if (0<=(p:=kk.index(k)+d)<len(kk)) and (0<=(q:=p+d)<len(kk))]
def selection(k,c):
    im,m=mono(k,c)
    vis=(m>=3)&(field(c)[1]>.056)
    a=cv2.goodFeaturesToTrack(im,maxCorners=780,qualityLevel=.001,minDistance=5,mask=vis.astype('u1'),blockSize=5)
    if a is None:return
    a=a[:,0]; x,y=np.rint(a).astype(int).T
    o,r=ds.cal(k,c);d=ds.rays(c,a)@r
    init=o-d*(o[2]/d[:,2:3])
    return im,a,m[y,x],d,init
def flow(im,j,c,a,b):
    ref,s=mono(j,c)
    if len(a)<2:return b,np.zeros(len(a),bool),np.zeros(len(a),'i')
    kw=dict(flags=cv2.OPTFLOW_USE_INITIAL_FLOW,winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.02))
    q,ok,err=cv2.calcOpticalFlowPyrLK(im,ref,a.copy(),b.astype('f'),**kw)
    t,valid,err2=cv2.calcOpticalFlowPyrLK(ref,im,q,a.copy(),**kw)
    x,y=np.rint(q).astype(int).T
    v=(ok[:,0]>0)&(valid[:,0]>0)&(err[:,0]<15)&(np.linalg.norm(t-a,axis=1)<.8)&(x>5)&(x<634)&(y>4)&(y<410)
    return q,v,s[y.clip(0,415),x.clip(0,639)]
def triang(k,c,j,h,source):
    im,a,sem,d,init=source
    o,r=ds.cal(k,c);p,Rj=ds.cal(j,c)
    u,z=ds.proj(j,c,init)
    ii=np.where((z>1)&(u[:,0]>-12)&(u[:,0]<652)&(u[:,1]>0)&(u[:,1]<414))[0]
    a=a[ii];d=d[ii];sem=sem[ii]
    if not len(a):return
    q,valid,s=flow(im,j,c,a,u[ii])
    u=ds.rays(c,q)@Rj
    d/=np.linalg.norm(d,axis=1,keepdims=True);u/=np.linalg.norm(u,axis=1,keepdims=True)
    B=p-o
    dot=np.sum(d*u,axis=1);denom=np.maximum(1.-dot*dot,1e-10)
    length=((d@B)-dot*(u@B))/denom
    P=o+d*length[:,None]
    err=np.linalg.norm(ds.proj(j,c,P)[0]-q,axis=1)
    angle=np.sqrt(denom)*ds.lens(c)[0]
    nxt,z=ds.proj(h,c,P)
    ok=valid&(s==sem)&(angle>12)&(length>1.45)&(length<32)&(err<1.4)&(np.abs(P[:,2])<.65)&(z>1)&(nxt[:,0]>6)&(nxt[:,0]<634)&(nxt[:,1]>5)&(nxt[:,1]<409)
    if ok.sum()<2:return
    q,v,s=flow(im,h,c,a[ok],nxt[ok])
    residual=np.linalg.norm(q-nxt[ok],axis=1)
    keep=v&(s==sem[ok])&(residual<2.6)
    points=P[ok][keep]
    if not len(points):return
    return np.column_stack((points,a[ok][keep],sem[ok][keep],angle[ok][keep],err[ok][keep],residual[keep],length[ok][keep],np.full(len(points),k),np.full(len(points),ds.cams.index(c)),np.full(len(points),j),np.full(len(points),h))).astype('f')
def build():
    global images,index
    images=data();index={t:i for i,t in enumerate(ds.ids())}
    t=time.monotonic();rows=[]
    for cam in ds.cams:
        ticks=sorted(k for k,v in index if v==cam)
        pack=[]
        for k in ticks:
            src=selection(k,cam)
            if src is None:continue
            for a,b in nearby(k,cam):
                obs=triang(k,cam,ticks[b],ticks[a],src)
                if obs is not None:pack.append(obs)
        if pack:
            r=np.vstack(pack);rows.append(r)
            print(cam,len(r),round(time.monotonic()-t,1))
            for s in (3,4):
                v=r[r[:,5]==s]
                if len(v):print(s,len(v),np.round(np.percentile(v[:,[2,7,8,9]],[10,50,90],axis=0),3).tolist(),flush=True)
    a=np.vstack(rows)
    assert all(ds.split(int(k))=='fit' for k in np.unique(a[:,[10,12,13]]))
    np.save(D/'tracks.npy',a)
if __name__=='__main__':build()
