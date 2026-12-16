"""Local geometry constraints for the floor from multi-time depth tracks.
Do not assign negative height to vegetation from an unconstrained monocular depth.
The reserved origin split is an internal geometry check, separate from held-out photo tests.
"""
from samples import *
from scipy.spatial import cKDTree
from functools import lru_cache
def partition():
    tr=np.load(D/'tracks.npy')
    reserved=((tr[:,10].astype(int)//3)%5==2)
    return tr[~reserved],tr[reserved]
def solve(xy,t,kind):
    # Fit an oriented plane to a small neighborhood of real points, with a bounded slope.
    grid=cKDTree(t[:,:2])
    dist,ids=grid.query(xy,k=24,distance_upper_bound=2.8)
    valid=(ids<len(t))
    q=t[ids.clip(max=len(t)-1)]
    coords=q[:,:,:2]-xy[:,None,:]
    v=np.concatenate([coords,np.ones_like(coords[:,:,:1])],axis=-1)
    z=q[:,:,2]
    weights=valid/(1+(dist/1.4)**2)/(1+q[:,:,7]+.25*q[:,:,8])*np.clip(q[:,:,6]/35,.35,1)
    med=np.median(np.where(valid,z,np.nanmedian(np.where(valid,z,np.nan),axis=1)[:,None]),axis=1)
    pred=np.nan_to_num(med)[:,None]
    reg=np.diag([1.5,1.5,.04])
    for i in range(4):
        residual=np.abs(z-pred)
        a=weights*np.minimum(1,.065/np.maximum(residual,1e-6))
        rv=v.transpose(0,2,1)*a[:,None,:]
        gram=rv@v
        b=np.linalg.solve(gram+reg,(rv@z[:,:,None]))[:,:,0]
        pred=(v*b[:,None,:]).sum(2)
    dev=np.abs(z-pred)
    used=(dev<.12)&valid
    sz=used.sum(1)
    obs=(np.diff(np.sort(np.where(used,q[:,:,10],-1),axis=1),axis=1)>0).sum(1)+(sz==24)
    denom=np.maximum(1,sz)
    var=(np.square(dev)*used).sum(1)/denom
    spread=(coords*used[:,:,None]).sum(1)/denom[:,None]
    centered=(coords-spread[:,None,:])*used[:,:,None]
    eigen=np.linalg.eigvalsh(centered.transpose(0,2,1)@centered/denom[:,None,None])
    rms=np.sqrt(var)
    normalZ=1/np.sqrt(1+np.square(b[:,:2]).sum(1))
    reliable=(sz>=6)&(obs>=3)&(sz>=.5*valid.sum(1))&(rms<.081)&(dist[:,0]<1.35)&(np.linalg.norm(spread,axis=1)<1.65)&(normalZ>.982)&(np.abs(b[:,2])<.45)
    orient=reliable&(eigen[:,0]>.021)&(eigen[:,1]>.14)
    return np.c_[b,sz,obs,rms,eigen[:,0],normalZ,reliable,orient].astype('f')
def estimate(xy,t,kind):
    if not len(xy):return np.empty((0,10),'f')
    out=[]
    for j in range(0,len(xy),10000):
        out.append(solve(xy[j:j+10000],t[t[:,5]==kind],kind))
    return np.vstack(out)
def validate():
    fit,val=partition();out={}
    for kind in [3,4]:
        q=val[val[:,5]==kind]
        z=q[:,2];p=estimate(q[:,:2],fit,kind)
        keep=p[:,8]>0
        normal=p[:,9]>0
        # Independent normal directions from different source times, same local neighborhood.
        v=estimate(q[:,:2],val,kind)
        both=normal&(v[:,9]>0)
        def normals(x):
            y=np.c_[x[:,:2],-np.ones(len(x))];return y/np.linalg.norm(y,axis=1,keepdims=True)
        angle=np.degrees(np.arccos(np.clip((normals(p)*normals(v)).sum(1),-1.,1.)))
        scale=q[:,9]/(1.5-z)
        after=p[:,2]
        def quant(x):return np.percentile(x,[50,90,95]).round(5).tolist() if len(x)>0 else []
        out[kind]=dict(total=len(q),valid=int(keep.sum()),oriented=int(normal.sum()),both=int(both.sum()),angle_deg=quant(angle[both]),
                       before_z=quant(np.abs(z[keep])),after_z=quant(np.abs(z-after)[keep]),
                       before_range_proxy=quant(np.abs(scale*z)[keep]),after_range_proxy=quant(np.abs(scale*(z-after))[keep]))
        print(kind,out[kind],flush=True)
    save_json(D/'plane_check.json',out)
def run():
    import warnings
    warnings.filterwarnings('ignore',message='All-NaN slice encountered')
    validate()
    tr,val=partition()
    m=model();g=np.load(D/'groups.npy');v=np.load(D/'base_votes.npy')
    out=np.zeros((len(m),10),'f')
    kinds=np.where(v[:,2]>v[:,3],3,4)
    # Keep smooth pavement unchanged, regardless of local geometry. Focus geometry moves on verges and conflicts.
    for kind in [3,4]:
        t=time.monotonic()
        idx=np.where((kinds==kind)&(g>0)&(v[:,2]+v[:,3]>.1)&((v[:,3]>.03)|(v[:,0]>.14)|(np.abs(m[:,2])>.01)))[0]
        out[idx]=estimate(m[idx,:2],tr,kind)
        print(kind,'evaluated',len(idx),'supported',int(out[idx,8].sum()),'normal',int(out[idx,9].sum()),'sec',round(time.monotonic()-t,1),flush=True)
    np.save(D/'planes.npy',out)
if __name__=='__main__':run()
