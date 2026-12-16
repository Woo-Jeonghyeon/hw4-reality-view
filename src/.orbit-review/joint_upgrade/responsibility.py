"""Visibility weighted evidence on training rays only. All decisions are per splat, in world space."""
from optimize import *
from gpu import Module,here

def measure(m):
    # Composite with the same depth order, covariance and transmittance as training.
    s=renderer.Scene(m)
    src=(here/'splat.cu').read_text(encoding='utf8')
    a=src.index('        atomicAdd(&h->x,')
    b=src.index('        T*=1.f-alpha;',a)
    # Sum visibility across all pixels. Include depth/occlusion via w=T*alpha.
    tally="""
        if (y.w==1) {
            atomicAdd(&h->x,w);
            atomicAdd(&h->xy,w*(fabsf(c.x-gt.x)+fabsf(c.y-gt.y)+fabsf(c.z-gt.z))/3.f);
        } else if (y.w==2) atomicAdd(&h->y,w);
        else if (y.w==3) atomicAdd(&h->xx,w);
    """
    s.kernel=Module('#define STRAIGHT 1\n'+src[:a]+tally+src[b:])
    inputs=target_data()
    ids=ds.ids()
    t=time.monotonic()
    bands=[]
    for cam in sorted({c for k,c in ids}):
        s.g.zero()
        for i,(k,c) in enumerate(ids):
            if c!=cam:continue
            assert ds.train(k,c)
            s.run(k,c,inputs[i],True)
        obs=s.g.get()[:,:4].copy()
        assert np.isfinite(obs).all() and (obs>=0).all()
        print(cam, np.round(obs.sum(axis=0)),round(time.monotonic()-t,1),flush=True)
        bands.append(obs)
    s.close()
    return np.stack(bands)
def smoothstep(r):
    t=np.clip(r,0.,1.)
    return t*t*(3.-2.*t)
def adjust(m,evidence,force):
    votes=evidence.sum(0)
    pos,sky,road,_=votes.T
    deny=sky+road
    # A single bad segmentation should not erase a well-supported structure.
    # alpha changes are continuous rather than occlusion cutouts or per-view holes.
    conflict=deny/(deny+pos+.45)
    reliability=smoothstep((conflict-.09)/.51)
    dominant=np.max(evidence[:,:,0],axis=0)
    confidence=smoothstep(dominant/6.)
    strength=reliability*(1.-.36*confidence)
    out=m.copy()
    out[:,12]=np.maximum(.001,m[:,12]*np.exp(-force*strength))
    print('affected',(strength>0).sum(),'reduced >.05',((m[:,12]-out[:,12])>.05).sum(),flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parent');p.add_argument('tag')
    p.add_argument('--force',nargs='+',type=float,default=[.8,2.])
    cfg=p.parse_args()
    set_pose(True)
    m=load_model(cfg.parent)
    st=HOME/(cfg.parent+'_support.npy')
    if not st.exists():np.save(st,measure(m))
    obs=np.load(st)
    views=list(raw_views())
    for force in cfg.force:
        name=cfg.tag+'_'+str(round(force*100))
        out=adjust(m,obs,force)
        np.save(candidate_file(name),out)
        s=renderer.Scene(out,training=False)
        validate(s,views,name,detail=True)
        s.close()
