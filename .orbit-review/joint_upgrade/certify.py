"""Paired evaluation of exactly packed joint backgrounds. Never touch test before lock."""
from optimize import *
from view.pack_scene import pack,FORMAT,sha,JOINT
LOCK=HOME/'selected.json'

def lock(tag):
    m=load_model(tag)
    bg=pack(m,BUDGET)
    fg=json.loads((JOINT/'final_ground.json').read_text('utf-8-sig'))
    assert sha((JOINT/'scene.js').read_bytes())==fg['scene_sha256']
    info=dict(tag=tag,model=sha(m.tobytes()),packed=sha(bg),base=fg['scene_sha256'],native=sha(pack(load_model('native'),BUDGET)),
      calibration=fg['calibration'],count=fg['count'],background=BUDGET,
      validation=json.loads((HOME/'scores'/(tag+'.json')).read_text())['summary'],
      scope='New RGB loss excluded 240 views. Poses and semantic preprocessing draw on the same drive. Not a new-route or online test.')
    if LOCK.exists():assert json.loads(LOCK.read_text())==info
    else:save_json(LOCK,info)
    print(tag,info['packed'],flush=True)
    return info

def deployed(tag):
    raw=pack(load_model(tag),BUDGET)
    blob=np.frombuffer(raw,FORMAT)
    return np.ascontiguousarray(np.column_stack((blob['xyz'],blob['ab'],blob['rgba'].astype(np.float32)/255)),dtype=np.float32)

def delta_summary(base,trial):
    a=json.loads((HOME/'scores'/(base+'.json')).read_text())
    b=json.loads((HOME/'scores'/(trial+'.json')).read_text())
    paired=[]
    for u,v in zip(a['records'],b['records'],strict=True):
        assert u[:2]==v[:2] and u[2][0]==v[2][0]
        if not u[2][0]:continue
        err=lambda r:255*r[2][2]/r[2][0]
        paired.append([u[0],u[1],err(u),err(v)])
    s={}
    for c in [*ORDER,'all']:
        p=[r for r in paired if c=='all' or r[1]==c]
        d=np.array([r[3]-r[2] for r in p])
        s[c]=dict(n=len(p),better=int((d<0).sum()),delta_p10_p50_p90=np.percentile(d,[10,50,90]).tolist(),
            largest_error_increases=sorted(p,key=lambda r:r[3]-r[2],reverse=True)[:3])
    spans=[]
    for k0 in range(0,600,150):
        by_time=lambda x:[r for r in x['records'] if k0<=r[0]<k0+150]
        spans.append(dict(start=k0/30,stop=(k0+150)/30,old=summarize(by_time(a))['all'],new=summarize(by_time(b))['all']))
    save_json(HOME/'test_summary.json',dict(original=a['summary'],refined=b['summary'],paired=s,intervals=spans))
    print(s['all'],flush=True)

def run_test():
    assert LOCK.exists()
    tag=lock(json.loads(LOCK.read_text())['tag'])['tag']
    set_pose()
    test=list(raw_views('test'))
    assert len(test)==240 and len(set(k for k,*_ in test))==80
    assert not set(k for k,*_ in test)&set(k for k,c in ds.ids())
    for label,source in [('previous', 'native'),('improved',tag)]:
        m=deployed(source)
        np.save(candidate_file(label),m)
        scene=renderer.Scene(m,training=False)
        validate(scene,test,'test_'+label,detail=True)
        scene.close()
    delta_summary('test_previous','test_improved')

def speed():
    """RTX background CUDA renderer only. Alternate AB/BA, explicit sync, single sample per k."""
    cfg=json.loads(LOCK.read_text())
    set_pose()
    models=[renderer.Scene(deployed(n),training=False) for n in ('native',cfg['tag'])]
    jobs=[(i,cam) for i in range(0,600,5) for cam in ORDER]
    rng=np.random.default_rng(56)
    rng.shuffle(jobs)
    for k,c in jobs[:20]:
        for m in models:m.run(k,c)
    sync()
    times=[]
    for rep in range(2):
        for j,(k,c) in enumerate(jobs):
            elapsed=[None,None]
            for i in ((0,1) if (j+rep)%2 else (1,0)):
                a=time.perf_counter()
                models[i].run(k,c)
                sync()
                elapsed[i]=1000*(time.perf_counter()-a)
            times.append([k,c,rep,*elapsed])
    for s in models:s.close()
    t=np.array([r[3:] for r in times])
    stats={'frames_per_model':len(times),'median_ms':np.median(t,axis=0).tolist(),'p95_ms':np.percentile(t,95,axis=0).tolist(),
           'mean_ms':np.mean(t,axis=0).tolist(),'scope':'CUDA RGB render of only precomputed elevated static splats 640x416, no readback. Excludes training, viewer, ground, decoding, tracking.'}
    print(stats,flush=True)
    save_json(HOME/'timing.json',dict(summary=stats,samples=times))

if __name__=='__main__':
    if sys.argv[1]=='lock':lock(sys.argv[2])
    elif sys.argv[1]=='test':run_test()
    elif sys.argv[1]=='timing':speed()
    else:raise ValueError('lock | test | timing')
