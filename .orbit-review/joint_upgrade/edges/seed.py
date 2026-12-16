"""Use measured multi-view ground samples to reallocate weakly supported ground Gaussians.
The film's per-frame record counts do not change. All colors come from training observations.
"""
from inspect_scene import *
from scipy.spatial import cKDTree
def build(tag,source,threshold=1.,ratio=1.,limit=15.5):
    m=model(source);base=model('base')
    evidence=np.load(D/'evidence.npy')
    group=np.load(D/'groups.npy')
    stats=np.load(D/'base_votes.npy')
    dist,frame=cKDTree(EXPOSURES[:,:2]).query(evidence[:,:2])
    x,y=np.rint((evidence[:,:2]-EXPOSURES[:,:2].min(0)+22)/.105).astype(int).T
    flg=(dist<limit)&(evidence[:,9]>.78)&(evidence[:,10]>=3)&(evidence[:,11]>.94)&(evidence[:,12]>.41)&(evidence[:,13]>.59)&(evidence[:,8]<19)
    # More detail close to the cameras, reduce density in distant smooth areas.
    sparse=dist>8.7
    flg&=~sparse|((x%2==0)&(y%2==0))
    flg&=(np.abs(evidence[:,6])<.29)&(np.abs(evidence[:,7])<.29)
    ids=np.where(flg)[0]
    print('supported',len(ids),flush=True)
    strength=stats[:,:4].sum(1)
    color=base[:,9:12]
    protect=((color[:,0]+color[:,1])*.5-color[:,2]>.057)|(color.mean(1)>.595)
    can=(group>0)&~protect&(strength<threshold)
    # Ground XYZ corrections for highly visible road paint stay attached to their original IDs.
    priority=strength*(1+1.15*(group==2))
    records=ROUTE[::9,3].astype(int)
    donors=[];replace=[]
    # Each slot is activated slightly ahead of the nearest point in the trajectory.
    # A second (earlier) slot is used if the nearest one has no admissible donors.
    assign=np.maximum(0,frame[ids]//15-2)
    order=[]
    for s in range(len(records)):
        lo=records[s-1] if s else BUDGET;hi=records[s]
        q=lo+np.where(can[lo:hi])[0]
        q=q[np.argsort(priority[q])]
        order.append(list(q[::-1]))
    for s in range(len(records)):
        want=ids[assign==s]
        score=evidence[want,9]*np.minimum(evidence[want,12],.95)/(1+dist[want]*.09)
        want=want[np.argsort(score)[::-1]]
        slots=[]
        for b in (s,s+1,s-1,s+2,s-2):
            if b<0 or b>=len(records):continue
            n=min(len(order[b]),len(want)-len(slots))
            slots.extend(order[b].pop() for _ in range(n))
            if len(slots)==len(want):break
        if len(slots):donors.append(slots);replace.append(want[:len(slots)])
    take=np.concatenate(donors)
    src=np.concatenate(replace)
    assert len(np.unique(take))==len(take)
    print('reused',len(take),'donor energy',np.percentile(strength[take],[10,50,90]),'fraction total',float(strength[take].sum()/strength.sum()),flush=True)
    a=evidence[src]
    radius=np.where(sparse[src],.155,.088)
    z=a[:,2]*ratio
    normal=a[:,6:8]*ratio
    m[take,:3]=np.c_[a[:,:2],z]
    m[take,3:6]=np.c_[radius,radius*0.,normal[:,0]*radius]
    m[take,6:9]=np.c_[radius*0.,radius,normal[:,1]*radius]
    m[take,9:12]=a[:,3:6]/255.
    m[take,12]=np.clip(.58+.28*a[:,9]-.009*a[:,8],.32,.85)
    np.save(D/(tag+'.npy'),m)
    np.save(D/(tag+'_ids.npy'),take)
    np.save(D/(tag+'_evidence.npy'),src)
    save_json(D/(tag+'.json'),dict(source=source,threshold=threshold,ratio=ratio,limit=limit,n=len(take)))
if __name__=='__main__':build(*sys.argv[1:3],*map(float,sys.argv[3:]))
