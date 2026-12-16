"""Offline multi-camera road-edge fit, fixed HW4 calibration and COLMAP poses.
A measured camera ray is (x0+dx*h, y0+dy*h, h) in the road coordinate system.
The two horizontal and two vertical curves are fitted together with robust
normal distances, smoothness and weak cross-slope / width-change penalties.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from clip import CACHE,MODELS,SEQ,np,source_clock,intersect,to_world,to_ego,screen
from right_sidewalk import AXES
from scipy import sparse
from scipy.sparse.linalg import spsolve
import json

WORK=CACHE/'joint_geometry'
WORK.mkdir(exist_ok=True,parents=True)
KEYS=('solid','curb')
CAMS=('front','right_pillar')
STEP=1.
START=-32.
N=460

def split(obs):
    hold=obs[:,0].astype(int)%3==1
    return obs[~hold],obs[hold]


def rays_of(obs):
    """Each pixel and its one-pixel transverse uncertainty in road coordinates."""
    rays=[]
    with source_clock(True):
        for key in np.unique(obs[:,:2].astype(int),axis=0):
            k,ci=key
            a=obs[(obs[:,0]==k)&(obs[:,1]==ci)]
            uv=a[:,2:4]
            cam=CAMS[ci]
            m=MODELS[cam]
            eye=to_world(k,m[[6,7,4]])
            xy=intersect(k,cam,uv)[:,:2]@AXES.T
            d=(eye[:2]@AXES.T-xy)/eye[2]
            v=np.stack([intersect(k,cam,uv+dv)[:,:2]@AXES.T-xy for dv in np.eye(2)],2)
            # Pixel differential of ground x. Stored cross-term encodes the
            # signed derivative of y along the dominant transverse direction.
            sx=np.linalg.norm(v[:,0],axis=1)
            sy=(v[:,0]*v[:,1]).sum(1)/np.maximum(.001,sx)
            p=np.c_[a[:,:2],xy,d,sx,sy,a[:,4]]
            usable=np.isfinite(p).all(1)&(sx<1.)&(abs(d[:,1])<40)&(p[:,2]>3)&(p[:,2]<28)
            rays.append(p[usable])
    return np.vstack(rays) if rays else np.empty((0,9))


def bins(y):
    return np.clip(np.rint((y-START)/STEP).astype(int),0,N-1)


def initial(a):
    """One vote per exposure per metre prevents a dense scan dominating a fit."""
    b=bins(a[:,3])
    starts=np.full(N,np.nan)
    valid=np.zeros(N,bool)
    both=np.zeros(N,bool)
    for i in np.unique(b):
        m=a[b==i]
        # Median per view, then combine cameras, not a pixel-count mean.
        t=m[:,0]*2+m[:,1]
        q=np.array([[s,np.median(m[t==s,2])] for s in np.unique(t)])
        means=[np.median(q[q[:,0]%2==c,1]) for c in (0,1) if np.any(q[:,0]%2==c)]
        starts[i]=np.mean(means)
        valid[i]=len(np.unique(q[:,0]//2))>=3
        both[i]=len(means)==2
    ok=np.isfinite(starts)
    if not ok.any():return np.zeros(N),valid,both
    x=np.interp(np.arange(N),np.where(ok)[0],starts[ok])
    # Exclude isolated detections and prevent any extrapolation across large gaps.
    good=valid&(np.convolve(valid.astype(int),np.ones(5),'same')>=3)
    return x,good,both


def constraints(x,good,anchors=None):
    """Quadratic regularization within runs only. No assumption on absolute curb gap."""
    eye=sparse.eye(4*N,format='csr')
    blocks=[]; targets=[]
    def add(a,b=0.):
        blocks.append(a);targets.append(np.broadcast_to(b,(a.shape[0],)))
    for l,v in enumerate(good):
        offset=2*l*N
        u=eye[offset:offset+N]
        h=eye[offset+N:offset+2*N]
        # Damping for regions with missing depth or a near-parallel pencil of rays.
        add(u/1.3,x[l]/1.3)
        if anchors is None:
            add(h/.16)
        else:
            # Far paint rays can slide a long way along nearly parallel lines.
            # Use independent, matched asphalt tracks in this neighbourhood.
            prior=np.zeros(N);sd=np.full(N,.032)
            for i in np.flatnonzero(v):
                delta=anchors[:,:2]-[x[l][i],START+STEP*i]
                near=(abs(delta[:,0])<2.5)&(abs(delta[:,1])<6.)
                if len(np.unique(anchors[near,3]))>=2:
                    z=anchors[near,2]
                    if np.median(abs(z-np.median(z)))<.065:
                        prior[i]=np.clip(np.median(z),-.095,.095)
                        sd[i]=.024
            add(h.multiply((1./sd)[:,None]),prior/sd)
        pair=v[1:]&v[:-1]&(np.abs(np.diff(x[l]))<1.1)
        tri=pair[1:]&pair[:-1]
        add(((u[2:]-2*u[1:-1]+u[:-2])[tri])/.035)
        add(((h[1:]-h[:-1])[pair])/.022)
        add(((h[2:]-2*h[1:-1]+h[:-2])[tri])/.014)
    # The two features may be separated by a gutter, diverge, or terminate.
    # Couple only the derivative of their spacing where both are supported.
    gap=x[1]-x[0]
    close=good[0]&good[1]&(gap>.2)&(gap<4.)
    adjacent=close[1:]&close[:-1]&(abs(np.diff(gap))<.50)
    dist=eye[2*N:3*N]-eye[:N]
    add((dist[1:]-dist[:-1])[adjacent]/.09)
    add((eye[3*N:]-eye[N:2*N])[close]/.08)
    return sparse.vstack(blocks,format='csr'),np.concatenate(targets)


def sample_model(a,state,l):
    # Intersect a measured ray with the height profile. The derivative of
    # the along-road coordinate is included in the first-order Jacobian.
    x0,y0,dx,dy=a[:,2:6].T
    base=2*l*N
    y=y0.copy()
    for _ in range(3):
        u=np.clip((y-START)/STEP,0,N-1.00001)
        i=u.astype(int);t=u-i
        z=state[base+N+i]*(1-t)+state[base+N+i+1]*t
        y=y0+dy*z
    slope=(state[base+i+1]-state[base+i])/STEP
    dz=(state[base+N+i+1]-state[base+N+i])/STEP
    pred=state[base+i]*(1-t)+state[base+i+1]*t
    residual=pred-x0-dx*z
    jac=(slope*dy-dx)/np.clip(1-dy*dz,.5,1.5)
    unit=np.hypot(a[:,6]-slope*a[:,7],.012)
    return residual,unit,i,t,jac


def solve(raw,flat=False,anchors=None):
    seed=[initial(a) for a in raw]
    x,good,both=zip(*seed)
    state=np.r_[x[0],np.zeros(N),x[1],np.zeros(N)]
    reg,target=constraints(x,good,None if flat else anchors)
    p=reg.T@reg
    pre=[]
    for l,a in enumerate(raw):
        b=bins(a[:,3])
        keep=good[l][b]&(abs(a[:,2]-x[l][b])<(1.5 if l else 1.))
        a=a[keep];b=b[keep]
        votes=(a[:,0]*2+a[:,1]).astype(int)*N+b
        w=a[:,8].clip(.1,1)/np.maximum(np.bincount(votes)[votes],1)
        pre.append((a,b,w))
    for it in range(10):
        normal=p.copy()
        rhs=reg.T@(target-reg@state)
        for l,(a,b,w) in enumerate(pre):
            if not len(a):continue
            residual,unit,i,t,jac=sample_model(a,state,l)
            if flat:jac*=0
            # Cauchy IRLS on the camera-normal distance, with a metric noise floor.
            sigma=np.hypot(.10 if l else .068,np.minimum(.28,unit)*1.15)
            robust=1./(1.+(residual/(sigma*(3.5 if it<2 else 1.8)))**2)
            wt=np.sqrt(w*robust)/sigma
            indices=i[:,None]+np.array([0,1,N,N+1])[None,:]+2*l*N
            vals=np.c_[1-t,t,(1-t)*jac,t*jac]*wt[:,None]
            j=sparse.csr_matrix((vals.ravel(),indices.ravel(),np.arange(len(a)+1)*4),shape=(len(a),4*N))
            normal+=j.T@j
            rhs-=j.T@(residual*wt)
        step=spsolve(normal,rhs)
        state+=.72*step
        for j in (1,3):state[j*N:(j+1)*N]=np.clip(state[j*N:(j+1)*N],-.2,.20)
        if np.max(abs(step))<.0001:break
    out={}
    for l,key in enumerate(KEYS):
        a,b,_=pre[l]
        residual,unit,i,t,jac=sample_model(a,state,l)
        rows=[]
        conf=np.zeros(N)
        for k in np.flatnonzero(good[l]):
            ok=(abs(b-k)<=1)&(abs(residual)<(.32 if l else .22))
            cams=[len(np.unique(a[ok&(a[:,1]==c),0])) for c in (0,1)]
            if min(cams)<2:continue
            err=np.median(abs(residual[ok]))
            conf[k]=min(1.,np.sqrt(min(cams)/5.))*np.exp(-.5*(err/(.22 if l else .15))**2)
        X=state[l*2*N:l*2*N+N]
        H=state[l*2*N+N:l*2*N+2*N]
        idx=np.where(conf>.22)[0]
        for seg,ix in enumerate(np.split(idx,1+np.flatnonzero((np.diff(idx)>1)|(abs(np.diff(X[idx]))>.35)))):
            if len(ix)<4:continue
            rows.extend(np.c_[START+ix*STEP,X[ix],H[ix],conf[ix],np.full(len(ix),seg)])
        out[key]=np.asarray(rows).reshape(-1,5)
    return out

def raw_observations():
    return [np.load(WORK/(n+'_observations.npz'))['obs'].astype(float) for n in ('white','curb')]


def run():
    raw=[];hold={}
    for name,obs in zip(KEYS,raw_observations()):
        a,b=split(obs)
        raw.append(rays_of(a))
        hold[name+'_holdout']=b
    ref=np.load(CACHE/'rig_witness.npy')
    ref=ref[~(ref[:,:2].astype(int)%3==1).any(1)]
    anchors=np.c_[ref[:,2:4]@AXES.T,ref[:,4],ref[:,0]]
    curves=solve(raw,anchors=anchors)
    flat=solve(raw,flat=True)
    for qual,data in [('joint',curves),('flat',flat)]:
        for key,v in data.items():
            runs=[r[:,0][[0,-1]].astype(int).tolist() for r in np.split(v,np.flatnonzero(np.diff(v[:,4]))+1) if len(r)]
            print(qual,key,len(v),'runs',runs,'quantiles X Z conf',np.round(np.percentile(v[:,1:4],[10,50,90],axis=0),3))
    np.savez_compressed(WORK/'curves.npz',**curves,**hold,**{name+'_flat':c for name,c in flat.items()})


if __name__=='__main__':run()
