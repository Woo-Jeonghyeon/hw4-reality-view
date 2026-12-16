"""Fixed split, calibrated raw camera rays, per-observation caches."""
from rig_gaussian_views import *
from hw4_rear_corner import read_asset
from functools import lru_cache
import hashlib

exp=work/'rigfit'
cache=exp/'samples'
cache.mkdir(exist_ok=True)
cams=ORDER+('left_repeater','back','right_repeater')
def split(k):
    return 'val' if k%15==10 else 'test' if k%15 in (2,7) else 'fit' if k%3==0 else 'unused'
def train(k,c):
    return split(k)=='fit' and (c in ORDER or k%15 in (0,6,12))
def ids():
    return [(k,c) for k in range(600) for c in cams if train(k,c)]
def path(k,c):
    return cache/f'{k:03}_{c}.npz'
def read(k,c):
    assert train(k,c)
    with np.load(path(k,c)) as a:
        return a['rgb'],a['kind'],a['depth'].astype('f')
def cal(k,c):
    o,r=camera_at(k,c)
    r[1]*=-1
    return o,r
def lens(c):
    return K[c][[0,5]]
def rays(c,uv):
    f,b=lens(c)
    xy=(uv-[319.5,207.5])/f
    return np.concatenate([xy,1-b*np.sum(xy**2,-1,keepdims=True)],-1)
def xyz(k,c,uv,z):
    o,r=cal(k,c)
    d=rays(c,uv)
    return o+(d@r)*(z/d[...,2])[...,None]
def proj(k,c,points):
    o,r=cal(k,c)
    q=(points-o)@r.T
    f,b=lens(c)
    z=q[...,2]
    return q[...,:2]*(2*f/np.maximum(.001,z+np.sqrt(z*z+4*b*(q[...,:2]**2).sum(-1))))[...,None]+[319.5,207.5],z
def kinds(k,c,semantic):
    seq=tl['sourceSeq'][k]
    sem=semantic.copy()
    dynamic=np.zeros_like(sem)
    # Paint/UI labels are never used as vehicle observations.
    for obj in veh[c].get(str(seq),veh[c].get(str(seq-1),[])):
        cv2.fillPoly(dynamic,[np.asarray(obj['poly'],'i4')],1)
    dynamic[np.isin(sem,[12,20,76,80,83,102,127])]=1
    sem[cv2.dilate(dynamic,np.ones((7,7),'u1'))!=0]=254
    return sem
def sample_mono(im,model):
    img=cv2.resize(im,(350,224),interpolation=cv2.INTER_AREA)/np.float32(255)
    norm=(img-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
    d=model.run(None,{model.get_inputs()[0].name:np.ascontiguousarray(norm.transpose(2,0,1)[None])})[0].squeeze()
    return d.astype('f2')
def build():
    import onnxruntime as ort
    from hw4_front_background import classes
    opt=ort.SessionOptions();opt.intra_op_num_threads=3;opt.inter_op_num_threads=1
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    def net(name):return ort.InferenceSession(str(root/'models'/name),sess_options=opt,providers=['CPUExecutionProvider'])
    depth=net('depth_v2_small_int8.onnx')
    seg=net('segformer_b0_ade.onnx')
    rows=duckdb.sql("select camera,frame_seq_no,frame_index from read_parquet(?) where clip_id='clip_00'",params=[str(root/'data/camera_frames.parquet')]).fetchall()
    readers={cam:Reader(cam,{s:i for n,s,i in rows if n==cam}) for cam in cams}
    timeline=[dict(frame=i,seq=s,split=split(i),cameras=[c for c in cams if train(i,c)]) for i,s in enumerate(tl['sourceSeq'])]
    assert len(set(tl['sourceSeq']))==600
    assert not any(r['cameras'] for r in timeline if r['split']!='fit')
    (exp/'split.json').write_text(json.dumps(timeline,indent=1))
    start=time.monotonic()
    try:
        for i,(k,c) in enumerate(ids()):
            if path(k,c).exists():continue
            seq=tl['sourceSeq'][k]
            assert seq in readers[c].mapping,(c,k,seq)
            pic=readers[c].read(seq)
            semfile=work/'raw-camera-classes'/f'{c}_{seq}.png'
            sem=cv2.imread(str(semfile),0) if semfile.exists() else classes(pic,seg)
            sem=kinds(k,c,sem)
            rgb=np.ascontiguousarray(pic[:,:,::-1])
            d=sample_mono(rgb,depth)
            assert np.isfinite(d).all()
            dst=path(k,c)
            tmp=dst.with_suffix('.partial.npz')
            np.savez_compressed(tmp,rgb=rgb,kind=sem,depth=d)
            tmp.replace(dst)
            if i%30==0:print(i,k,c,'elapsed',round(time.monotonic()-start,1),flush=True)
    finally:
        for r in readers.values():r.cap.release()
    print('Cache complete:',len(ids()),flush=True)
if __name__=='__main__':build()
