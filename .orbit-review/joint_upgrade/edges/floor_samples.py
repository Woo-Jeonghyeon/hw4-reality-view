"""Find holes from mixed-scene transmittance, train-only. Revalidate with two fresh observations."""
from inspect_scene import *
from planes import partition,estimate
from scipy.spatial import cKDTree
import warnings
def extract(tag):
    frames=data()
    t=time.monotonic()
    sc=Mixed(model(tag));rows=[]
    y,x=np.indices((416,640));dsids=ds.ids()
    for i,(k,c) in enumerate(dsids):
        if c not in ORDER:continue
        rgb=frames[i,:,:,:3];m=frames[i,:,:,3]
        sc.examine(k,c)
        zz=sc.out.get();info=sc.facts.get()
        ij=np.s_[(i%6)+3:340:6,(k%5)+3:636:6]
        out=zz[ij][:,:,:3]*255+(1-zz[ij][:,:,3:])*15
        err=np.abs(out-rgb[ij]).mean(2)
        # One candidate per 6x6 screen cell. Exclude edges of motion/semantic masks.
        asphalt=cv2.erode((m==3).astype('u1'),np.ones((4,4),'u1'))
        slope=field(c)[1][ij]
        upper=info[ij][:,:,1];low=info[ij][:,:,0]
        valid=(asphalt[ij]!=0)&(slope>.06)&(slope<.9)&((err>24)|(low<.72))&(upper<.38)
        if not valid.any():continue
        uv=np.stack([x[ij][valid],y[ij][valid]],axis=1)
        o,r=ds.cal(k,c);d=ds.rays(c,uv)@r
        xyz=o-d*(o[2]/d[:,2:3])
        rgb0=rgb[ij][valid]
        rows.append(np.column_stack((xyz,d,rgb0,err[valid],low[valid],np.full(len(uv),i))).astype('f'))
        if i%160==0:print('step',i,'seconds',round(time.monotonic()-t,1),flush=True)
    sc.close()
    s=np.vstack(rows)
    print('initial',len(s),flush=True);np.save(D/(tag+'_residual.npy'),s)
def confirm(tag):
    warnings.filterwarnings('ignore',message='All-NaN slice encountered')
    t=time.monotonic();ids=ds.ids();obs=data()
    frames={c:{k:i for i,(k,cam) in enumerate(ids) if cam==c} for c in ORDER}
    a=np.load(D/(tag+'_residual.npy'))
    orig=a[:,:3]
    p=estimate(orig[:,:2],partition()[0],3)
    ok=p[:,8]>.5;dz=np.clip(p[:,2],-.13,.13)*ok
    # Refine the intersection along the *original* calibrated ray.
    xyz=orig+(dz/a[:,5])[:,None]*a[:,3:6]
    slopes=p[:,:2]*(p[:,9]>0)[:,None]
    result=[]
    print('plane support',int(ok.sum()),round(time.monotonic()-t,1),flush=True)
    boundaries=np.searchsorted(a[:,11],np.arange(len(ids)+1))
    for i,(k,c) in enumerate(ids):
        b,e=boundaries[i:i+2]
        if b>=e:continue
        pts=xyz[b:e]
        col=a[b:e,6:9].copy()
        wt=np.ones(len(pts),'f')
        diff=np.zeros_like(wt)
        validviews=np.zeros_like(wt)
        o,r=ds.cal(k,c)
        for h in (k-3,k+3,k-6,k+6,k-9,k+9):
            if h not in frames[c]:continue
            uv,z=ds.proj(h,c,pts)
            x,y=np.rint(uv).astype(int).T
            ok=(z>1.5)&(x>=5)&(x<636)&(y>=6)&(y<339)
            samples=obs[frames[c][h],y.clip(0,415),x.clip(0,639)]
            delta=np.abs(a[b:e,6:9]-samples[:,:3]).mean(1)
            good=ok&(samples[:,3]==3)&(delta<16)
            validviews+=ok
            wt+=good
            diff+=good*delta
            col+=good[:,None]*samples[:,:3]
        col/=wt[:,None]
        depth=np.linalg.norm(pts-o,axis=1)
        valid=(wt>=3)&(wt>=.6*(1+validviews))&(depth<25)
        if not valid.any():continue
        score=np.minimum(a[b:e,9],85)*(1.4-a[b:e,10]*.82)*(1+.08*wt)/(1+.10*diff/wt)
        result.append(np.column_stack((pts,col,slopes[b:e],score,depth,wt,np.full(len(pts),k)))[valid].astype('f'))
    out=np.vstack(result)
    print('verified',len(out),round(time.monotonic()-t,1),flush=True)
    # Winner per world cell. No averaging between adjacent lane boundaries.
    ix=np.argsort(-out[:,8])
    pix=np.rint(out[ix,:2]/.175).astype(np.int32)
    _,idx=np.unique(pix[:,1]*100000+pix[:,0],return_index=True)
    out=out[ix[idx]]
    print('unique',len(out),'score',np.percentile(out[:,8],[10,50,90]),flush=True)
    np.save(D/'pavement.npy',out)
if __name__=='__main__':
    tag=sys.argv[1]
    if not (D/(tag+'_residual.npy')).exists():extract(tag)
    confirm(tag)
