"""Fit exactly mirrored yaw and roll while reproducing the preceding constraints."""
from fit_pillar_symmetry import *
from fit_pillar_paint import objective,part,NAMES
from pillar_symmetry_lanes import project_raw,pixel_checks
from calibrate_hw4_road import basis

DEST=WORK/'mirror'
DEST.mkdir(exist_ok=True)
def rig_candidates():
    def read(path):
        return {c:np.array(a) for c,a in json.loads(path.read_text())['models'].items()}
    return MODELS,read(WORK/'pillar_symmetric.json'),read(DEST/'mirror.json')

def compare(rigs):
    summary={}
    for name,cam in zip(NAMES,CAMS):
        with np.load(WORK/(name+'_pairs.npz')) as a:
            front,side,prev=a['front'],a['pillar'],a['result']
        def reduce(rows,c):
            xy=np.stack([project_raw(m[c],rows[:,1:]) for m in rigs])
            out=[]
            for s in prev[:,0]:
                ids=rows[:,0]==s
                samples=xy[:,ids,0]
                ticks=rows[ids,1]
                out.append(np.median([np.median(samples[:,ticks==k],axis=1) for k in np.unique(ticks)],axis=0))
            return np.array(out)
        dx=reduce(front,'front')-reduce(side,cam)
        np.testing.assert_allclose(dx[:,:2],prev[:,1:3],atol=1e-6)
        h=part(prev[:,0])==1
        def stats(d):
            return dict(count=len(d),median_abs_m=np.median(abs(d),axis=0).tolist(),
                        p90_abs_m=np.percentile(abs(d),90,axis=0).tolist(),signed_m=np.median(d,axis=0).tolist())
        summary[name]=dict(held=stats(dx[h]),all=stats(dx))
        np.savez_compressed(DEST/(name+'.npz'),stations=prev[:,0],delta=dx,held=h)
    return summary

def main():
    obs=dataset()
    ms,cost=solve(obs,shared='mirror',paint=objective())
    validate(ms)
    np.testing.assert_array_equal(ms[0,[1,3]],-ms[1,[1,3]])
    s=np.diag([-1.,1.,1.])
    np.testing.assert_allclose(basis(*ms[0,1:4]),s@basis(*ms[1,1:4])@s,atol=1e-14)
    doc=json.loads(RIG_PATH.read_text())
    doc['models'].update({c:m.tolist() for c,m in zip(CAMS,ms)})
    doc['validation']='mirror_report.json'
    rig.write(DEST/'mirror.json',doc)
    collection=rig_candidates()
    summary=compare(collection)
    result=dict(order=['original','height_pitch','height_pitch_yaw_roll'],inputs=source_ids(),
        shared=['height','pitch'],opposite=['yaw','roll'],free=['x','y','f','division_k'],
        fit=cost,paint=summary,check=evaluate(collection[-1],obs),auxiliary=pixel_checks(collection[-1]),
        split='Fixed memberships, same 20m block in every 60m held out from paint linkage, 2m buffer. COLMAP path fitted on clip.')
    rig.write(DEST/'mirror_report.json',result)
    print(summary,result['check'],flush=True)
if __name__=='__main__':main()
