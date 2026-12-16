"""Robust multi-view photometric refinement at fixed visibility, in native GS space."""
from optimize import *
from gpu import Module,here

def calibrate(parent,tag,count):
    set_pose()
    base=load_model(parent)
    m=base.copy()
    s=renderer.Scene(m)
    src=(here/'splat.cu').read_text(encoding='utf8')
    a=src.index('        atomicAdd(&h->x,')
    b=src.index('        T*=1.f-alpha;',a)
    # At fixed footprint and visibility w, the foreground colour estimate for
    # a positive pixel is sum_i w_i*c_i / sum_i w_i. Distribute its residual,
    # using a robust weight to avoid spending disocclusion errors on colour.
    tally="""
        if (valid && trans<.55f) {
            float denom=fmaxf(.45f,1.f-trans);
            V delta=mul(diff,-1.f/denom);
            float wt=w*rsqrtf(.004f+dot(delta,delta)*.3333333f);
            atomicAdd(&h->x,wt*delta.x);atomicAdd(&h->y,wt*delta.y);
            atomicAdd(&h->xx,wt*delta.z);atomicAdd(&h->xy,wt);
        }
    """
    s.kernel=Module('#define STRAIGHT 1\n'+src[:a]+tally+src[b:])
    inputs=target_data()
    ids=ds.ids()
    test=list(raw_views('val'))
    start=time.monotonic()
    for epoch in range(1,count+1):
        s.g.zero()
        for i,(k,c) in enumerate(ids):
            assert ds.train(k,c)
            s.run(k,c,inputs[i],True)
        stat=s.g.get()[:,:4].copy()
        assert np.isfinite(stat).all()
        step=stat[:,:3]/(stat[:,3:]+9.)
        anchor=base[:,9:12]
        rgb=m[:,9:12]
        rgb[:]=np.clip(anchor+np.clip(rgb+.92*step-anchor,-.105,.105),.01,.99)
        assert np.array_equal(base[:,:9],m[:,:9]) and np.array_equal(base[:,12],m[:,12])
        print(epoch, 'median abs rgb correction',np.median(abs(rgb-anchor))*255, 'time',time.monotonic()-start,flush=True)
        s.data.put(m)
        if epoch==1 or epoch==count:
            name=tag+'_'+str(epoch)
            np.save(candidate_file(name),m)
            validate(s,test,name,detail=True)
    s.close()

if __name__=='__main__':calibrate(sys.argv[1],sys.argv[2],int(sys.argv[3]))
