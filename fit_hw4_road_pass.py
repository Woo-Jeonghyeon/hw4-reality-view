"""Fit road-plane projections for the turn and score a reserved middle interval."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from refit_hw4_public import ground
from calibrate_hw4_road import basis
from pickup_track import CAMERAS, POSES
import fit_hw4_gaussians as gs

OUT=gs.ROOT/"road_pass"
OUT.mkdir(exist_ok=True)

def relative(obs):
    src,dst=obs[:,:2].astype(int).T
    ra=np.array([POSES[a][1] for a in src]);rb=np.array([POSES[b][1] for b in dst])
    delta=np.array([POSES[a][0]-POSES[b][0] for a,b in zip(src,dst)])
    return ra.transpose(0,2,1)@rb,np.einsum("ij,ijk->ik",delta,rb)

def predict(m,points,rot,delta):
    g=ground(m,points)
    xy=np.einsum("ij,ijk->ik",g,rot)+delta
    p=np.column_stack((xy-m[6:8],np.full(len(xy),-m[4])))@basis(*m[1:4]).T
    z=p[:,2];uv=p[:,:2]*((2*m[0])/np.maximum(.05,z+np.sqrt(np.maximum(.01,z*z+4*m[5]*np.sum(p[:,:2]**2,axis=1)))))[:,None]
    return uv+[319.5,207.5]
def run():
    results={}
    for c,m in CAMERAS.items():
        obs=np.load(gs.ROOT/"calibration"/f"{c}_tracks.npz")["tracks"]
        obs=obs[(obs[:,0]>=372)&(obs[:,1]<=550)]
        a,b=obs[:,:2].T;valid=(a>=440)&(b<=480)
        train=(b<440)|(a>480)
        def err(m,rows):
            r,d=relative(rows)
            return np.linalg.norm(predict(m,rows[:,2:4],r,d)-rows[:,4:6],axis=1)
        rows=obs[train];r,d=relative(rows)
        sigma=np.array([120.,9.,5.,4.,.23,.30,.3,.4])
        lower=[-2,-2,-2,-2,-2,-2,-2,-2];upper=[2]*8
        lower[5]=max(-2,(-.05-m[5])/sigma[5])
        def residual(v):
            est=predict(m+v*sigma,rows[:,2:4],r,d)
            return np.r_[np.nan_to_num(est-rows[:,4:6],nan=1000).ravel(),v*5]
        fit=least_squares(residual,np.zeros(8),bounds=(lower,upper),loss="cauchy",f_scale=2.5,max_nfev=140)
        new=m+fit.x*sigma
        before=err(m,obs[valid]);after=err(new,obs[valid])
        use=bool(np.median(after)<np.median(before))
        print(c,len(before),np.round([np.median(before),np.median(after)],2),np.round(new,2),flush=True)
        results[c]=dict(model=new.tolist(),prior=m.tolist(),holdout_count=len(before),
             holdout_before_px=float(np.median(before)),holdout_after_px=float(np.median(after)),
             before_errors=before.tolist(),after_errors=after.tolist())
    (OUT/"road_fit.json").write_text(json.dumps(results))
if __name__=="__main__":run()
