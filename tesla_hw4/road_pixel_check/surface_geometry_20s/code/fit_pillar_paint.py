"""Constrained joint fit with a road marking objective, split by road location."""
from fit_pillar_symmetry import *
from pillar_symmetry_lanes import project_raw, evaluate as painted, pixel_checks, raw_samples
from refit_hw4_public import ground
from clip import exposure_poses,rotations

NAMES=('left_yellow','right_solid')

def part(stations):
    # Reserve the middle 20 m of each 60 m stretch for paint evaluation.
    # Two metres each side are left as a buffer, including in the first block.
    r=np.mod(stations,60)
    return np.where((r>=20)&(r<40),1,np.where((r>=18)&(r<42),2,0))

def observations(name):
    with np.load(WORK/(name+'_pairs.npz')) as f:
        front,side,table=f['front'],f['pillar'],f['result']
        np.testing.assert_array_equal(f['source_seq'],SEQ)
    split=part(table[:,0])
    rows=[]
    for s in table[split==0,0]:
        # Preserve one local direction sample per station per exposure.
        # Use one measured pixel rather than a synthetic averaged ray.
        a=front[front[:,0]==s,1:]
        b=side[side[:,0]==s,1:]
        x=project_raw(MODELS['front'],a)[:,0]
        target=np.median([np.median(x[a[:,0]==t]) for t in np.unique(a[:,0])])
        for tick in np.unique(b[:,0]):
            q=b[b[:,0]==tick,1:]
            uv=q[np.argmin(np.linalg.norm(q-np.median(q,axis=0),axis=1))]
            rows.append([tick,*uv,target,s])
    rows=np.array(rows)
    assert np.all(part(rows[:,4])==0)
    return rows

def objective():
    obs={}
    for cam,name in zip(CAMS,NAMES):
        a=observations(name)
        _,inv,n=np.unique(a[:,4],return_inverse=True,return_counts=True)
        obs[cam]=(a,np.sqrt(2./n[inv]))
    def cost(cam,m):
        a,w=obs[cam]
        x=project_raw(m,a[:,:3])[:,0]
        return w*robust((x-a[:,3])/.14)
    return cost

def quantify(ms):
    cams={**MODELS,**dict(zip(CAMS,ms))}
    result={}
    for name,(cam,rows) in raw_samples().items():
        report=painted(name,cam,rows,cams)
        data=np.load(WORK/(name+'_pairs.npz'))['result']
        split=part(data[:,0])
        score={}
        for code,key in [(0,'fit'),(1,'holdout')]:
            sub=abs(data[split==code,1:3])
            score[key]=dict(n=len(sub),median_m=np.median(sub,axis=0).tolist(),p90_m=np.percentile(sub,90,axis=0).tolist())
        result[name]=dict(score,all_rows=report)
        print(name,score,flush=True)
    result['auxiliary_segments']=pixel_checks(cams)
    print('source marking diagnostics',result['auxiliary_segments'])
    return result

def run_paint():
    if not (WORK/'candidate.json').is_file():run()
    if not all((WORK/(name+'_pairs.npz')).is_file() for name in NAMES):
        for name,(cam,rows) in raw_samples().items():painted(name,cam,rows,MODELS)
    obs=dataset()
    model,cost=solve(obs,paint=objective())
    validate(model)
    doc=json.loads(RIG_PATH.read_text())
    doc['models'].update({c:m.tolist() for c,m in zip(CAMS,model)})
    doc['validation']='pillar_symmetric_report.json'
    info=json.loads((WORK/'pillar_symmetry_metrics.json').read_text())
    info['fit_before_paint']=info['fit']
    info['fit']=cost
    info['objectives']+=' The final linked fit adds robust transverse alignment of the painted lines with the frozen front camera.'
    info['lane_split']='In each 60m cycle, road [20m,40m) held out from the paint objective, extra 2m buffer either side. Bins and memberships fixed by prior projection. Not independent of the pose solution.'
    info['models']['no_paint']=info['models'].pop('after')
    info['held']['no_paint']=info['held'].pop('after')
    info['models']['after']=model.tolist()
    info['held']['after']=evaluate({**MODELS,**dict(zip(CAMS,model))},obs)
    info['paint']=quantify(model)
    print(info['held']['after'])
    assert info['sources']==source_ids()
    rig.write(WORK/'pillar_symmetric_report.json',info)
    rig.write(WORK/'pillar_symmetric.json',doc)

if __name__=='__main__':run_paint()
