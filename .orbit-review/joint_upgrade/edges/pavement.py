"""Allocate a fixed budget for depth-supported road seeds, independent of the final photo atlas."""
from inspect_scene import *
def build(tag,name):
    base=model();m=model(tag)
    p=np.load(D/'pavement.npy')
    g=np.load(D/'groups.npy')
    prev=np.load(D/'patch_ids.npy')
    st=np.load(D/'base_votes.npy');q=st[:,:4].sum(1)
    # Keep painted and newly visible bright lane points in both versions.
    def paint(rgb):
        return (rgb[:,0:2].mean(1)-rgb[:,2]>.053)|(rgb.mean(1)>.58)
    protect=paint(m[:,9:12])|paint(base[:,9:12])
    donor=(q<1.25)&(g>0)&~protect
    donor[prev]=False
    seq=ROUTE[::9,3].astype(int)
    assignment=np.maximum(0,p[:,11].astype(int)//15-1)
    allids=[];used=[]
    for s in range(len(seq)):
        lo=seq[s-1] if s else BUDGET; hi=seq[s]
        want=np.where((assignment==s)&(p[:,8]>15))[0]
        pool=lo+np.where(donor[lo:hi])[0]
        n=min(len(pool),len(want))
        if not n: continue
        take=pool[np.argsort(q[pool]+.25*(g[pool]==2))[:n]]
        sel=want[np.argsort(-p[want,8])[:n]]
        a=p[sel]
        radius=np.clip(.082+.0044*a[:,9],.093,.194)
        radius*=np.where(paint(a[:,3:6]/255),.68,1.)
        m[take,:3]=a[:,:3]
        m[take,3:6]=np.c_[radius,np.zeros(n),a[:,6]*radius]
        m[take,6:9]=np.c_[np.zeros(n),radius,a[:,7]*radius]
        m[take,9:12]=a[:,3:6]/255.
        m[take,12]=np.clip(.42+.06*a[:,10],.5,.81)
        allids.append(take);used.append(sel)
    take=np.concatenate(allids)
    print('added',len(take),'relative donor mass',q[take].sum()/q.sum())
    assert len(np.unique(np.r_[prev,take]))==len(prev)+len(take)
    np.save(D/(name+'_ids.npy'),np.r_[prev,take]);np.save(D/(name+'_road.npy'),take)
    np.save(D/(name+'.npy'),m)
    ref=model('base');ref[prev]=model('patch')[prev];ref[take]=m[take]
    np.save(D/(name+'_origin.npy'),ref)
if __name__=='__main__':build(*sys.argv[1:3])
