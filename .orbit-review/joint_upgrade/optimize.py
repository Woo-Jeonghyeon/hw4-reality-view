"""Fixed-budget static optimization. Raw calibration, same joint geometry and existing supervised targets."""
from common import *
from typing import Optional

def target_data():
    m=HOME/'data'/'targets.npy'
    assert json.loads(m.with_suffix('.json').read_text())==[list(x) for x in ds.ids()]
    t=np.load(m,mmap_mode='r')
    assert t.shape==(960,416,640,4)
    return t

def load_model(s):
    if s=='native':return checked_model(BASE)
    return checked_model(HOME/(s+'.npy'))

def candidate_file(name):
    if not name.replace('_','').isalnum():raise ValueError(name)
    return HOME/(name+'.npy')

def contributions(m,stats):
    # Visibility and cumulative alpha weight are observed on the training cameras only.
    vis,w,e,grad=stats.T
    err=e/np.maximum(w,1e-5)
    importance=m[:,12]*np.sqrt(w+.05)*np.minimum(1.,(vis+.3)/2.)
    return vis,w,err,grad,importance

def reallocate(m,stats,n,keep_floor=.008):
    """Split high-residual, supported, elongated splats in exchange for weak ones."""
    if not n:return m
    vis,w,err,grad,cost=contributions(m,stats)
    u=m[:,3:6];v=m[:,6:9]
    su=np.linalg.norm(u,axis=1);sv=np.linalg.norm(v,axis=1)
    radius=np.maximum(su,sv)
    can_split=(vis>=4)&(w>3)&(m[:,12]>.09)&(err>.035)&(radius>.025)
    q=np.sqrt(grad/np.maximum(vis,1.))*np.minimum(.18,err)*np.minimum(1.,vis/8)
    q*=np.clip(np.sqrt(np.maximum(su,sv)/np.maximum(1.e-5,np.minimum(su,sv))),1,2)
    want=np.where(can_split)[0]
    donors=np.where(~can_split&((m[:,12]<keep_floor)|(cost<.025)))[0]
    n=min(n,len(want),len(donors))
    if n<1:return m
    keep=want[np.argsort(q[want])[-n:]]
    drop=donors[np.argsort(cost[donors])[:n]]
    new=m[keep].copy()
    first=su[keep]>sv[keep]
    delta=.56*np.where(first[:,None],u[keep],v[keep])
    new[first,3:6]*=.73;new[~first,6:9]*=.73
    new[:,12]=1-np.power(1.-new[:,12],.68)
    m[drop]=new;m[keep]=new
    m[drop,:3]+=delta;m[keep,:3]-=delta
    m[:,2]=np.maximum(m[:,2],.181)
    print('Redistributed',n,'donors median contribution score',float(np.median(cost[drop])), 'split median err',float(np.median(err[keep])),flush=True)
    return m

def train(args):
    start=time.monotonic()
    set_pose(not args.playback)
    if args.adaptive:
        import support
        support.install(args.adaptive,args.edge)
    inputs=target_data()
    views=list(raw_views())
    assert len(views)==120
    print('device free',free(),'train views',len(inputs),'val',len(views),'cfg',vars(args),flush=True)
    save_json(HOME/(args.tag+'.json'),dict(cfg=vars(args),straight=renderer.straight,limit=os.getenv('RIG_LIMIT'),split=hashlib.sha256((R/'split.json').read_bytes()).hexdigest()))
    s=renderer.Scene(load_model(args.model))
    order=np.arange(len(inputs))
    ids=ds.ids()
    assert all(ds.train(k,c) for k,c in ids)
    rng=np.random.default_rng(args.rng)
    if args.init:validate(s,views,args.tag+'_00')
    for epoch in range(1,args.epochs+1):
        rng.shuffle(order)
        t0=time.monotonic()
        lr=args.rate*(.24+.76*(.5+.5*np.cos((epoch-1)/args.epochs*np.pi)))
        s.stats.zero()
        for it,i in enumerate(order,1):
            k,c=ids[i]
            gt=inputs[i]
            s.run(k,c,gt,True,sky=args.sky,road=args.road)
            s.update(lr*(1 if c in ORDER else args.other),args.move,args.shape,args.prune)
            if it%240==0:
                sync()
                print(epoch,it,round(time.monotonic()-t0,2),'s','rate',round(lr,3),'gpu free MB',free()[0],flush=True)
        m=s.data.get()
        assert np.isfinite(m).all() and m.shape==(BUDGET,13)
        label=f'{args.tag}_{epoch:02}'
        if epoch in args.save or epoch==args.epochs:
            np.save(candidate_file(label),m)
            validate(s,views,label,detail=args.detail)
        if epoch==args.epochs or epoch in args.density:
            stat=s.stats.get()
            if epoch==args.epochs:np.save(HOME/(label+'_stats.npy'),stat)
            if epoch in args.density and epoch<args.epochs:
                s.close()
                del s
                m=reallocate(m,stat,args.budget)
                s=renderer.Scene(m)
        print('elapsed',round(time.monotonic()-start,2),flush=True)
    s.close()

def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--model',default='native')
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--edge',type=float,default=0.)
    p.add_argument('--adaptive',type=float,default=0.)
    p.add_argument('--playback',action='store_true')
    p.add_argument('--init',action='store_true')
    p.add_argument('--detail',action='store_true')
    p.add_argument('--rng',type=int,default=274)
    p.add_argument('--rate',type=float,default=.40)
    p.add_argument('--move',type=float,default=.017)
    p.add_argument('--shape',type=float,default=.013)
    p.add_argument('--sky',type=float,default=.42)
    p.add_argument('--road',type=float,default=.29)
    p.add_argument('--other',type=float,default=.56)
    p.add_argument('--prune',type=float,default=.0009)
    p.add_argument('--density',type=int,nargs='*',default=[])
    p.add_argument('--budget',type=int,default=23000)
    p.add_argument('--save',type=int,nargs='*',default=[1,2,4,6,9])
    return p.parse_args()
if __name__=='__main__':train(arguments())
