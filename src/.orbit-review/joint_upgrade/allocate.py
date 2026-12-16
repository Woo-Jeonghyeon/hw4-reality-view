"""Reserve capacity inside an existing 3DGS for geometrically supported samples."""
from optimize import *
def build(parent,tag,sources):
    m=load_model(parent)
    stats=np.load(HOME/(parent+'_stats.npy'))
    assert stats.shape==(len(m),4) and np.isfinite(stats).all()
    vis,w,err,grad,cost=contributions(m,stats)
    # A single close view is potentially important. Avoid taking large contributors.
    priority=(m[:,12]+.0005)**1.35*np.sqrt(w+.03)*(1.+np.clip(vis,0,10)*.025)
    donors=np.argsort(priority,kind='stable')
    cursor=0
    manifest=[]
    for src in sources:
        spl=np.load(HOME/(src+'.npy'),allow_pickle=False)
        assert spl.shape[1]==13 and spl.dtype==np.float32 and np.isfinite(spl).all()
        assert (spl[:,2]>.16).all() and spl[:,9:].min()>=0 and spl[:,9:].max()<=1
        n=len(spl)
        ix=donors[cursor:cursor+n]
        if cursor+n>len(m)*.115:raise ValueError('Resize seed proposal, > 11.5% swap')
        srcinfo=dict(path=src,rows=n,offset=cursor,removed_alpha=np.percentile(m[ix,12],[0,50,95,100]).tolist(),
                     removed_weight_share=float(w[ix].sum()/w.sum()),tracked_hash=hashlib.sha256(spl.tobytes()).hexdigest())
        print(srcinfo,flush=True)
        manifest.append(srcinfo)
        m[ix]=spl
        cursor+=n
    np.save(candidate_file(tag),m)
    np.save(HOME/(tag+'_ids.npy'),donors[:cursor])
    save_json(HOME/(tag+'_allocation.json'),dict(parent=parent,sources=manifest,retained=int(len(m)-cursor)))
    return m
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parent');p.add_argument('tag');p.add_argument('sources',nargs='+')
    cfg=p.parse_args()
    build(cfg.parent,cfg.tag,cfg.sources)
