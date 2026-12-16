"""Lateral correction for inner paint from fixed front / RR associations.
Positive X is right in the car frame. Warp the RR sampling grid, never the front or pillar.
"""
from right_repeater_alignment import *
from combined_road import load_config,PROFILE,CHECK
import hashlib,base64
from compare_projection_cuts import remap
from export_manual_alignment import ASSETS
cfg=load_config()
r=cfg[RR]
name='near_combined_road_20s'
file=OUT/(name+'.mp4')
report=V/'near_repeater.json'
asset=ASSETS/'near.js'
def fit():
    d=[]
    for i,a,b in pairs(2):
        k=b[:,0].astype(int)
        target=np.median(world_at(a,Adjust()),axis=0)
        local=np.einsum('ni,nij->nj',target@AXES-POSE[k,:2],ROT[k])
        old=apply_h(b[:,1:3],GI@r.matrix()@G)
        d.append(np.median(old-local,axis=0)[0])
    assert len(d)==7
    # The falloff is in OUTPUT ground coordinates. The entire inner mark is translated.
    # The nearest previously verified outer centre is at 2.92m.
    return np.array([round(float(np.median(d)),4),1.50,2.90])
P=fit()
def sourceXY(xy):
    t=np.clip((xy[...,0]-P[1])/(P[2]-P[1]),0,1)
    src=xy.copy()
    src[...,0]+=P[0]*(1-t*t*(3-2*t))
    return src
def destXY(xy):
    q=xy.copy()
    for i in range(24):
        q+=xy-sourceXY(q)
    assert np.max(abs(sourceXY(q)-xy))<1e-6
    return q
def checked(kind):
    rows=[]
    for i,a,b in pairs(kind):
        k=b[:,0].astype(int)
        tgt=np.median(world_at(a,cfg[RP] if kind==1 else Adjust()),axis=0)
        old=apply_h(b[:,1:3],GI@r.matrix()@G)
        def offset(x):
            w=(np.einsum('nij,nj->ni',ROT[k],x)+POSE[k,:2])@AXES.T
            return 100*(np.median(w,0)-tgt)
        rows.append([offset(old),offset(destXY(old))])
    return np.array(rows)
def details(a):
    mag=np.linalg.norm(a,axis=2)
    return dict(count=len(a),lateral_cm=np.median(abs(a[:,:,0]),0).round(3).tolist(),
                plane_cm=np.median(mag,0).round(3).tolist(),
                improved=int((mag[:,1]<mag[:,0]-.001).sum()))
def inner_test():
    # Match short marks independently of the correction being tested, in the original world frame.
    f=from_cam('front',kind=1)
    out=[]
    for b in tracks(RR,1):
        if np.median(b[:,1])>=2.5:continue
        old=apply_h(b[:,1:3],GI@r.matrix()@G)
        k=b[:,0].astype(int)
        def world(x):return np.median((np.einsum('nij,nj->ni',ROT[k],x)+POSE[k,:2])@AXES.T,0)
        ref=world(old)
        valid=(f[:,0]<k.min())&(abs(f[:,7]-ref[1])<1.65)&(abs(f[:,6]-ref[0])<.95)&(f[:,2]<19)&(f[:,2]>7.5)
        observations=f[valid]
        if len(observations)<3:continue
        if np.ptp(np.percentile(observations[:,6],[10,90]))>.4:continue
        target=np.median(observations[:,6:],0)
        out.append([int(k.min()),int(k.max()),len(observations),*((100*(np.array([ref,world(destXY(old))])-target)).round(4).tolist())])
    return out
def benchmark():
    inner=checked(2);outer=checked(1)
    short=inner_test()
    m=marks()
    s=np.array([apply_h(np.array(v['rr']),GI@r.matrix()) for v in m.values()])
    assert np.allclose(s,destXY(s))
    stats={'fit':details(inner),'short_tracks':details(np.array([v[3:] for v in short])),
       'outer':details(outer),'stationary_marks':len(s),'parameters':P.tolist()}
    print(stats,flush=True)
    assert stats['fit']['lateral_cm'][1]<10 and stats['short_tracks']['lateral_cm'][1]<13
    assert abs(np.diff(stats['outer']['plane_cm'])[0])<.2
    assert np.all(np.diff(sourceXY(np.column_stack((np.linspace(0,5,10001),np.ones(10001))))[:,0])>0)
    return dict(stats=stats,short=short,inner_delta_cm=inner.round(3).tolist(),inputs=source_ids(),
                base={c:asdict(a) for c,a in cfg.items()})
def grid(xy,near):
    src=sourceXY(xy) if near else xy
    plane=apply_h(src,GI@np.linalg.inv(r.matrix())@G)
    uv,z=project(MODELS[RR],np.c_[plane,np.zeros(len(plane))])
    return uv,z,plane
def write_assets():
    payload=dict(parameters=P.tolist(),inputs=source_ids(),base=asdict(r))
    asset.write_text('window.hw4NearRR='+json.dumps(payload,separators=(',',':'))+';\n',encoding='ascii')
def make():
    stats=benchmark()
    write_assets()
    report.write_text(json.dumps(stats,separators=(',',':')),encoding='utf8')
    print(asset)
if __name__=='__main__':make()
