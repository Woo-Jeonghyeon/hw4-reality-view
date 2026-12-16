"""Auxiliary tests using fixed original sensor measurements in this clip."""
from pillar_manual_alignment import *
from clip import exposure_poses,rotations
POSE=exposure_poses()
ROT=rotations(POSE[:,2])
AXES=np.load(Path(__file__).parent.parent/'manual_validation'/'rp42.npz')['axes']

def to_road(cam,k,uv,both):
    q=ground(MODELS[cam],uv)
    local=np.stack([apply_h(q,GI@cfg[cam].matrix()@G) for cfg in both])
    return (np.einsum('nij,knj->kni',ROT[k],local)+POSE[None,k,:2])@AXES.T

def landmarks(both):
    evidence=Path(__file__).parent.parent/'manual_validation'
    result={}
    for fn,tags in [('junctions_strict',['hatch1','hatch2']),('cross_strict',['crosswalk'])]:
        rows=np.loadtxt(evidence/(fn+'.csv'),delimiter=',')
        for i,tag in enumerate(tags):
            pos=[];n=[]
            for ci,cam in enumerate([LP,LR]):
                a=rows[(rows[:,0]==i)&(rows[:,1]==ci)]
                z=to_road(cam,a[:,2].astype(int),a[:,3:5],both)
                pos.append(np.median(z,axis=1));n.append(len(a))
            diff=pos[1]-pos[0]
            result[tag]=dict(n=n,xy_cm=(100*diff).round(2).tolist(),
                             length_cm=(100*np.linalg.norm(diff,axis=1)).round(2).tolist())
    return result

def same_stations(cam,name,both):
    a=np.load(Path(__file__).parent.parent/'manual_validation'/(name+'_pairs.npz'))
    b=a['pillar']
    k=b[:,1].astype(int)
    road=to_road(cam,k,b[:,2:4],both)
    table=a['result']
    errors=[]
    shift=[]
    for s,prev,*_ in table:
        pick=b[:,0]==s
        group=road[:,pick,:]
        v=np.median([np.median(group[:,k[pick]==t],axis=1) for t in np.unique(k[pick])],axis=0)
        errors.append(prev+v[0,0]-v[:,0])
        shift.append(v[:,1]-v[0,1])
    residual=np.array(errors)
    def stats(ids):
        return dict(n=int(ids.sum()),abs_cm=np.percentile(abs(100*residual[ids]),[50,90],axis=0).round(2).tolist(),
                    station_shift_cm=np.percentile(abs(100*np.array(shift)[ids]),[50,90],axis=0).round(2).tolist())
    sel=(table[:,0]%60>=20)&(table[:,0]%60<40)
    return dict(all=stats(np.ones(len(sel),bool)),prior_split=stats(sel))

def main():
    conf=[ZERO,HAND]
    result={'corners':landmarks(conf),LP:same_stations(LP,'left_yellow',conf),
            RP:same_stations(RP,'right_solid',conf)}
    print(json.dumps(result,indent=1))
    (D/'cross_checks.json').write_text(json.dumps(result,indent=1))

if __name__=='__main__':main()
