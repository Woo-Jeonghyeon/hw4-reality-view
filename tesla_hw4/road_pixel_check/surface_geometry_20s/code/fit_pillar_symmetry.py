"""Fit just the two HW4 pillar cameras. All positions in metres and angles in degrees.
Reuse the fixed COLMAP path, road tracks, and the earlier rig's held-out blocks.
This program writes only an isolated candidate. It never activates a rig.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse, json
from pathlib import Path
from hashlib import sha256
from clip import CACHE,MODELS,np,SEQ
import refit_hw4_rig_20s as rig
from hw4_fixed_calibration import RIG_PATH, PROFILE_PATH
from scipy.optimize import least_squares

WORK=CACHE/'pillar_symmetry'
WORK.mkdir(exist_ok=True,parents=True)
DATA=WORK/'features.npz'
CAMS=('left_pillar','right_pillar')
REFS=('left_repeater','right_repeater')

def source_ids():
    paths=(RIG_PATH, PROFILE_PATH, rig.RIG/'trajectory.csv',rig.HW/'vehicle_tracks20_contact/traffic_masks.json')
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in paths}

def prepare():
    masks=json.loads((rig.HW/'vehicle_tracks20_contact/traffic_masks.json').read_text())
    keys=sorted(int(p.stem) for p in (rig.RIG/'intermediate/images/front').glob('*.jpg'))
    obs={}
    for cam in CAMS:
        road=rig.sample_ground(cam,keys,masks[cam])
        print(cam,'ground',road.shape,'holdout',int(road[:,-1].sum()),flush=True)
        obs[cam+'_road']=road
    groups,_=rig.tracks()
    sync=rig.simultaneous_matches()
    for cam,ref in zip(CAMS,REFS):
        i,j=rig.CAMS.index(cam),rig.CAMS.index(ref)
        rows=sync[i,j] if (i,j) in sync else sync[j,i][:,[2,3,0,1,4]]
        obs[cam+'_sync']=rows
        tracks=groups[i]
        test=tracks[::4]
        obs[cam+'_test']=np.vstack(test)
        obs[cam+'_counts']=np.array([len(g) for g in test])
        obs[cam+'_train']=np.stack([np.r_[t[0,0],t[-1,0],t[0,2:],t[-1,2:]] for n,t in enumerate(tracks) if n%4])
        print(cam,'static',len(tracks),'sync',len(rows),flush=True)
    obs['metadata']=json.dumps(source_ids())
    np.savez_compressed(DATA,**obs)


def dataset():
    if not DATA.exists():prepare()
    out={}
    with np.load(DATA) as raw:
        assert json.loads(str(raw['metadata']))==source_ids(),'refresh with --refresh'
        for cam,ref in zip(CAMS,REFS):
            flow=raw[cam+'_road']
            sync=raw[cam+'_sync']
            hold=(sync[:,4].astype(int)//6)%3==1
            train=sync[~hold]
            e=rig.pair_error(MODELS[cam],MODELS[ref],train)
            mid=np.median(e)
            train=train[abs(e-mid)<max(12.,5*np.median(abs(e-mid)))]
            out[cam]=dict(flow=flow[flow[:,-1]==0],flow_hold=flow[flow[:,-1]==1],
                    static=raw[cam+'_train'],tri=np.split(raw[cam+'_test'],np.cumsum(raw[cam+'_counts'])[:-1]),
                    link=train,link_hold=sync[hold])
    return out

# Variables use the same ordering as the active calibration file.
ORIG=np.stack([MODELS[c] for c in CAMS])
SCALE=np.array([9.,1.5,1.25,1.,.085,.035,.12,.18])
LIMIT=np.array([39.,6.,5.,4.,.28,.135,.32,.48])
INDEX=np.array([[2,3,0,4,1,5,6,7],[8,9,0,10,1,11,12,13]])

def parameterization(shared):
    if shared=='mirror':
        index=np.array([[0,1,2,3,4,5,6,7],[8,1,2,3,4,9,10,11]])
    else:
        index=INDEX if shared else np.arange(16).reshape(2,8)
    x0,low,high,scale=[],[],[],[]
    for i in range(index.max()+1):
        a,b=np.where(index==i)
        vs=ORIG[a,b].copy()
        if shared=='mirror':vs[(a==0)&np.isin(b,[1,3])]*=-1
        x0.append(vs.mean())
        low.append(max(vs-LIMIT[b]))
        high.append(min(vs+LIMIT[b]))
        scale.append(SCALE[b[0]])
    return index,np.array(x0),np.array(low),np.array(high),np.array(scale)

def weights(t,max_votes):
    # Repeated features from one exposure are correlated. Limit its squared weight.
    _,idx,ct=np.unique(t[:,0],return_counts=True,return_inverse=True)
    return np.minimum(1.,np.sqrt(max_votes/ct[idx]))

def robust(z):
    # Signed square root of twice pseudo-Huber loss. External weights do
    # not change the inlier threshold, even when an image has many features.
    return z*np.sqrt(2./(np.hypot(z,1)+1))

def solve(obs,shared=True,hold_focal=False,paint=None):
    index,x0,lo,hi,scale=parameterization(shared)
    free=np.ones(len(x0),bool)
    if hold_focal:free[index[:,0]]=False
    def unpack(x):
        p=x0.copy()
        p[free]=x
        models=p[index]
        if shared=='mirror':models[0,[1,3]]*=-1
        return models
    wf={c:weights(d['flow'],9)[:,None] for c,d in obs.items()}
    wl={c:weights(d['link'][:,4:],3) for c,d in obs.items()}
    def cost(x):
        ms=unpack(x)
        parts=[]
        for m,c,r in zip(ms,CAMS,REFS):
            v=obs[c]
            parts.append((wf[c]*robust(rig.road_delta(m,v['flow'])/3.5)).ravel())
            parts.append(robust(rig.scene_delta(m,v['static'])/1.35))
            parts.append(wl[c]*robust(rig.pair_error(m,MODELS[r],v['link'])/1.8))
            if paint is not None:
                parts.append(paint(c,m))
        # Keep weakly constrained camera centres and lens terms near the last fit.
        parts.append((3.*(ms-ORIG)/SCALE).ravel())
        if paint is not None:
            # Same-body mounting prior. A single lane must not pull both
            # camera centres sideways to compensate for errors in road pitch.
            parts.append(((ms[:,6:8]-ORIG[:,6:8])/[.025,.045]).ravel())
            parts.append(np.array([(ms[0,6]+ms[1,6])/.013,(ms[0,7]-ms[1,7])/.022]))
        return np.concatenate(parts)
    x=x0[free]
    initial=.5*float(cost(x)@cost(x))
    opt=least_squares(cost,x,x_scale=scale[free],bounds=(lo[free],hi[free]),max_nfev=120,
                      ftol=1e-9,xtol=1e-9,gtol=1e-9)
    if not opt.success or not np.isfinite(opt.x).all():raise RuntimeError(opt.message)
    res=unpack(opt.x)
    print('fit',shared,hold_focal,opt.nfev,initial,opt.cost,res,flush=True)
    assert np.all(opt.active_mask==0)
    return res,dict(start_cost=initial,final_cost=opt.cost,steps=opt.nfev)

def evaluate(models,obs):
    out={}
    complete=[models[c] for c in rig.CAMS]
    for cam,ref in zip(CAMS,REFS):
        m=models[cam];data=obs[cam]
        def summary(err):
            return dict(n=len(err),p50_p90_px=rig.summary(err))
        out[cam]=dict(
            ground=summary(np.linalg.norm(rig.road_delta(m,data['flow_hold']),axis=1)),
            static=summary(rig.blind_static(complete,data['tri'])),
            repeater=summary(np.abs(rig.pair_error(m,models[ref],data['link_hold']))))
    return out

def validate(ms):
    assert ms[0,2]==ms[1,2] and ms[0,4]==ms[1,4]
    assert (ms[:,5]>0).all()
    # The division denominator must remain positive to every corner.
    for m in ms:
        uv=np.array([[319.5,256],[12.,369.],[617.,390.],[520.,307.]])
        assert 1-m[5]*(320.**2+208.**2)/m[0]**2>.1
        q=rig.ground(m,uv)
        pred,z=rig.project(m,np.c_[q,np.zeros(len(uv))])
        assert np.all(z>0) and np.max(abs(pred-uv))<1e-5

def run():
    sources=source_ids()
    obs=dataset()
    ms,solver=solve(obs)
    validate(ms)
    # Ablations use the same training features. Held-out rows only score
    # the fitted rigs, and do not select parameters or remove mismatches.
    average=ORIG.copy()
    average[:,[2,4]]=average[:,[2,4]].mean(0)
    variants=dict(before=ORIG,equal_only=average,after=ms,independent=solve(obs,False)[0])
    summary=dict(sources=sources,fit=solver,held={},models={},
                 shared=['height_m','pitch_down_deg'],fixed=['center_px','trajectory','other_four_cameras'],
                 ground_split='Every third disjoint block of 6 keyframes. Same fixed filters as prior physical rig.',
                 background_split='One track in four. Source COLMAP trajectory already uses all 20 seconds.',
                 pair_split='Same time blocks as road. All held matches retained, including descriptor outliers.',
                 objectives='Road flow on z=0, static track epipolar alignment and synchronous pillar/repeater Sampson error. No lane fitting.',
                 train={c:{t:len(obs[c][t]) for t in ('flow','static','link')} for c in CAMS})
    for name,vals in variants.items():
        model={**MODELS,**dict(zip(CAMS,vals))}
        summary['held'][name]=evaluate(model,obs)
        summary['models'][name]=vals.tolist()
        print(name,summary['held'][name],flush=True)
    assert sources==source_ids()
    new=json.loads(RIG_PATH.read_text(encoding='utf8'))
    new['validation']='pillar_symmetry_metrics.json'
    new['models'].update({c:m.tolist() for c,m in zip(CAMS,ms)})
    rig.write(WORK/'pillar_symmetry_metrics.json',summary)
    rig.write(WORK/'candidate.json',new)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--refresh',action='store_true')
    if p.parse_args().refresh:prepare()
    run()
