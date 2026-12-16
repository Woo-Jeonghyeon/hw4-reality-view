"""Evaluate two fully rendered static maps on identical camera rays, with a plane-based router.
Labels and triangulated depths are only used after composing each image to calculate metrics.
"""
from range_test import *
from range_gate import Fade
def weight(d):
    f=np.clip((d-12.)/8.,0,1)
    return f*f*(3.-2*f)
def distances(eye,rays,rig):
    scale=eye[2]/np.maximum(1e-5,-rays[...,2])
    return np.hypot(eye[0]-rig[0]+scale*rays[...,0],eye[1]-rig[1]+scale*rays[...,1])
@lru_cache(6)
def full(c):
    yy,xx=np.indices((416,640),dtype='f')
    return ds.rays(c,np.stack([xx,yy],2)).astype('f')
def mixrange(k,c,xy=None):
    o,r=ds.cal(k,c)
    rays=full(c) if xy is None else ds.rays(c,xy)
    return distances(o.astype('f'),rays@r.astype('f'),EXPOSURES[k].astype('f'))
def geometry():
    u,v=[np.load(D/(tag+'_geo.npy')) for tag in ('base','lockedpose')]
    dist=[];P=[]
    for k,c,pts in rows():
        dist.extend(mixrange(k,c,pts[:,3:5].round()))
        P.extend(pts)
    P=np.asarray(P);dist=np.asarray(dist)
    assert np.all(P[:,10]==u[:,0]) and np.all(P[:,11]==u[:,1])
    approx=weight(dist)
    val=np.load(D/'range_confirm.npz')['match']
    ok=(u[:,4]>.65)&(v[:,4]>.65)&(u[:,2]==4)
    res={}
    for mode,t in [('old',np.ones(len(dist))),('new',np.zeros(len(dist))),('radius',approx),('reference_only',weight(u[:,3]))]:
        a=u[:,4]+u[:,5];b=v[:,4]+v[:,5]
        z=(u[:,6]*t*a+v[:,6]*(1.-t)*b)/(t*a+(1.-t)*b+.0000001)
        res[mode]=z
    res['singlepass']=val[:,2]
    save={}
    for lo,hi in [(0,12),(12,20),(20,999)]:
        m=ok&(u[:,3]>=lo)&(u[:,3]<hi)
        print(lo,'depth',m.sum(),'nominal',np.round(np.percentile(dist[m],[5,50,95]),2),'old weight',approx[m].mean(),flush=True)
        save[lo]={}
        for key,z in res.items():
            e=np.abs(z[m]-u[m,3])
            save[lo][key]=[float(np.median(e)),float(np.mean(e)),float(np.percentile(e,90))]
            print(key,np.round(save[lo][key],3))
        print('lower than -.36',int((P[m,2]<-.36).sum()),'height',np.percentile(P[m,2],[5,50,95]))
    save_json(D/'range_estimates.json',save)
def validate():
    sc1,sc2=[Mixed(quantized(m)) for m in ['base','lockedpose']]
    sc3=Fade(quantized('lockedpose'),np.load(D/'patch_ids.npy'))
    sc3.params=(12.,16.,0.)
    scores={key:[] for key in ['old','new','radius','singlepass']}
    for i,(k,c,rgb,sem) in enumerate(raw_views('test')):
        f=weight(mixrange(k,c))[:,:,None]
        labs=kinds(c,rgb,sem)
        for key,sc in [('old',sc1),('new',sc2),('singlepass',sc3)]:
            sc.examine(k,c)
            img,info=sc.out.get(),sc.facts.get()
            stats,_=metric(img,rgb,info,labs)
            scores[key].append(dict(k=k,camera=c,stats=stats))
            if key=='old':
                p=img*f;z=info*f
            if key=='new':
                stats,_=metric(p+img*(1.-f),rgb,z+info*(1.-f),labs)
                scores['radius'].append(dict(k=k,camera=c,stats=stats))
        if i%60==59: print(i+1,'of 240',flush=True)
    data={key:summarize_metric(vals) for key,vals in scores.items()}
    for key,s in data.items():print(key,s['all']['verge'],s['all']['floor_edge'],flush=True)
    save_json(D/'range_checks.json',data)
    for s in [sc1,sc2,sc3]:s.close()
if __name__=='__main__':
    geometry()
    validate()
