"""Run only after locking a candidate. Same held-out source times and sampling for both scenes."""
from inspect_scene import *
from planes import partition
def assess(tag):
    t=time.monotonic()
    m=model(tag)
    # Match the binary buffer precision on the GPU.
    m[:,3:9]=m[:,3:9].astype('f2');m[:,9:]=np.rint(m[:,9:]*255)/255.
    s=Mixed(m)
    _,tracks=partition()
    results=[]
    for c in ds.cams:
        for k in np.unique(tracks[:,10]).astype(int):
            v=tracks[(tracks[:,11]==ds.cams.index(c))&(tracks[:,10]==k)]
            if not len(v):continue
            assert ds.train(k,c)
            s.examine(k,c)
            x,y=np.rint(v[:,3:5]).astype(int).T
            o,r=ds.cal(k,c)
            truth=(v[:,:3]-o)@r[2]
            g,h,z,_=s.facts.get()[y,x].T
            expected=z/np.maximum(g+h,.001)
            error=np.abs(expected-truth)
            results.append(np.c_[np.full(len(v),k),v[:,11],v[:,5],truth,g,h,expected,error])
    out=np.vstack(results)
    assert len(out)==len(tracks)
    np.save(D/(tag+'_geo.npy'),out)
    print(tag,'depth samples',len(out),'seconds',round(time.monotonic()-t,1),flush=True)
    evaluate(s,tag,'test',False);s.close()
def compare(tag):
    u,v=[np.load(D/(t+'_geo.npy')) for t in ['base',tag]]
    assert np.allclose(u[:,:4],v[:,:4])
    geo={}
    for label,m in [('all',u[:,0]>=0),('asphalt',u[:,2]==3),('verge',u[:,2]==4)]:
        keep=m&(u[:,4]>.65)&(v[:,4]>.65)
        q=lambda col:np.round(np.percentile(col[keep,7],[50,90]),4).tolist()
        geo[label]=dict(n=int(m.sum()),matched=int(keep.sum()),before=q(u),after=q(v))
    print(geo,flush=True)
    old,new=[json.loads((D/(t+'_test.json')).read_text()) for t in ['base',tag]]
    rows=[]
    for a,b in zip(old['rows'],new['rows']):
        assert a['k']==b['k'] and a['camera']==b['camera'] and ds.split(a['k'])=='test'
        assert not ds.train(a['k'],a['camera'])
    for i in range(0,20,2):
        pair=[]
        for r in [old,new]:
            group=[q for q in r['rows'] if i*30<=q['k']<(i+2)*30]
            assert len(group)==24
            pair.append(summarize_metric(group)['all'])
        rows.append(dict(start=i,end=i+2,before=pair[0],after=pair[1]))
    out=dict(tag=tag,views=len(new['rows']),cameras=list(ORDER),before=old['summary'],after=new['summary'],depth=geo,series=rows)
    save_json(D/'heldout.json',out)
    print('intervals',[(s['start'],s['before']['floor_edge']['mae'],s['after']['floor_edge']['mae']) for s in rows])
if __name__=='__main__':
    tag=sys.argv[1]
    lock=json.loads((D/'locked.json').read_text())
    if lock['tag']!=tag or lock['sha256']!=sha(D/(tag+'.npy')):
        raise ValueError('The selected model has changed since validation was locked.')
    for t in ['base',tag]:assess(t)
    compare(tag)
