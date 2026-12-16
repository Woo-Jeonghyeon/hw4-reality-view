"""Select consistent multi-view ground color and height on a spatial grid.
No fixed segment, time, color or camera is prescribed. Require strictly observed support.
"""
from sweep import *
from planes import partition
import warnings
def smooth(x,s):
    return cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_CONSTANT)
def aggregate():
    coords=[];samples=[]
    for fn in sorted((D/'sweep').glob('*.npz')):
        with np.load(fn) as d:
            coords.append(d['xy'])
            samples.append(d['scores'])
            origin=d['origin']
    xy=np.concatenate(coords);score=np.concatenate(samples)
    del coords,samples
    x,y=xy.T
    shape=(int(y.max())+1,int(x.max())+1)
    print('dimensions',shape,len(x),flush=True)
    # Smooth only cost and height. Preserve raw RGB in the final color estimate.
    def grid(v):
        q=np.zeros(shape,'f');q[y,x]=v
        return q
    t,val=partition()
    tr=t[(t[:,5]==4)&(t[:,9]<21)&(t[:,7]<1.15)&(t[:,8]<2.3)]
    tx,ty=np.rint((tr[:,:2]-origin)/STEP).astype(int).T
    good=(tx>=0)&(tx<shape[1])&(ty>=0)&(ty<shape[0])&(np.abs(tr[:,2])<.58)
    rawweight=good/(.6+tr[:,7]+tr[:,8])
    def tr_grid(q):
        out=np.zeros(shape,'f')
        np.add.at(out,(ty[good],tx[good]),(q*rawweight)[good])
        return smooth(out,10.)
    w=tr_grid(1)
    heights=tr_grid(tr[:,2])/np.maximum(w,1e-8)
    # Do not transport one point onto a wide unobserved swath.
    trust=np.minimum(1,w/.004)
    value=np.empty((len(x),len(Z)),'f')
    valid=np.zeros_like(value,dtype='?')
    basic=np.empty_like(value)
    for i,z in enumerate(Z):
        sigma,lawn,road,wall,count,remain=score[:,i,3:].astype('f').T
        other=road+wall*.7
        purity=lawn/(lawn+other+.0001)
        vote=np.clip(remain/.8,0,1)*purity
        ok=(count>=2)&(remain>.115)&(purity>.53)&(lawn>.39)
        valid[:,i]=ok
        mass=smooth(grid(vote*ok),4.75)
        cost=np.minimum(28,sigma)+8*(1-purity)-np.minimum(5,2*np.log1p(lawn))
        s=smooth(grid(cost*vote*ok),4.75)/np.maximum(mass,1e-6)
        # Prefer measured local parallax when it is consistent with multiple views.
        s+=7*trust*np.minimum(.6,np.abs(z-heights))+1.75*abs(z)
        s+=8*np.maximum(0,.40-mass)
        s[mass<.02]+=18
        basic[:,i]=cost
        value[:,i]=s[y,x]+.18*cost+4*(~ok)
    best=value.argmin(1);rows=np.arange(len(x))
    valid0=valid[rows,best];prior=Z[best]
    for rad in [7.,3.75]:
        mass=smooth(grid(valid0.astype('f')),rad)
        avg=smooth(grid(prior*valid0),rad)/np.maximum(mass,1e-6)
        error=np.abs(avg[y,x,None]-Z)
        best=(value+error*12+30*(~valid)).argmin(1)
        prior=Z[best];valid0=valid[rows,best]
    # Local surface derivatives are used as tangent directions, never as an arbitrary filled color.
    goodgrid=grid(valid0.astype('f'))
    wm=smooth(goodgrid,3.)
    elev=smooth(grid(prior*valid0),3.)/np.maximum(wm,1e-6)
    dzdy,dzdx=np.gradient(elev,STEP)
    vv=score[rows,best].astype('f')
    rgb=vv[:,:3];sigma,lawn,road,wall,count,remain=vv[:,3:].T
    confidence=lawn/(lawn+road+.6*wall+1e-5)
    thresh=valid0&(sigma<29)&(confidence>.62)&(wm[y,x]>.4)&(lawn>.55)&(remain>.15)&(np.abs(prior-elev[y,x])<.16)
    # Confirm surface by multiple adjacent world cells. Never interpolate across raw gaps.
    near=cv2.boxFilter(grid(thresh.astype('f')),-1,(5,5))[y,x]
    thresh&=(near>.47)
    output=np.column_stack((xy[thresh]*STEP+origin,elev[y[thresh],x[thresh]],rgb[thresh],
                    dzdx[y[thresh],x[thresh]],dzdy[y[thresh],x[thresh]],sigma[thresh],confidence[thresh],count[thresh],lawn[thresh],remain[thresh],near[thresh])).astype('f')
    print('valid',valid0.sum(),'eligible',len(output),'quantiles',np.round(np.percentile(output[:,[2,6,7,8,9,10,11]],[5,50,95],axis=0),3).tolist(),flush=True)
    np.save(D/'evidence.npy',output)
    for pts in [val[(val[:,5]==4)],val[(val[:,5]==4)&(val[:,9]<16)]]:
        dist,ids=cKDTree(output[:,:2]).query(pts[:,:2])
        ok=dist<.35
        if ok.sum():
            print('plane sweep check',len(pts),int(ok.sum()),np.percentile(np.abs(pts[ok,2]),[50,90]),np.percentile(np.abs(pts[ok,2]-output[ids[ok],2]),[50,90]),flush=True)
if __name__=='__main__': aggregate()
