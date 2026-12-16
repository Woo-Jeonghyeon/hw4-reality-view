"""Reproduce the six-camera detector stage without tracking or 3D filtering."""
from pathlib import Path
from time import perf_counter
import sys
import gzip
import argparse
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.gs_directml'))
from hw4_traffic_masks import camera_readers, detect, cv2, ort, VEHICLE_MODEL

D = ROOT / '.orbit-review/detection_audit'
G = ROOT / 'tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view'
CACHE = ROOT / '.orbit-review/rigfit/runtime/vehicle_recalibration/detections.gz'
CAMS = ('left_pillar', 'front', 'right_pillar', 'left_repeater', 'back', 'right_repeater')
NAMES = ('왼쪽 필러','전방','오른쪽 필러','왼쪽 리피터','후방','오른쪽 리피터')
TYPES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
SHA = dict(n='d4a4da5077847338d50788670b6a81f8f5525b516399bb656247a87b64f85964',
           s='83db44ad9f930e062506099e03388aa523bfeb0c378efe94696013ac9e4ceae2',
           m='8e8235dde37895c45c2fa7248e9fd2a5df1d9e6e32f9591e66e93533fce1057c')
def timeline():
    text=(G/'fixed_calibration/playback_30.js').read_text(encoding='utf8')
    db=json.loads(text.split('=',1)[1].strip().rstrip(';'))
    assert db['fps']==30 and len(db['sourceSeq'])==600
    return db['sourceSeq']

def image_cache():
    return np.load(D/'inputs.npy',mmap_mode='r')
def prepare():
    seq=timeline()
    cams=camera_readers()
    assert all(all(s in reader.mapping for s in seq) for reader in cams.values())
    raw=np.lib.format.open_memmap(D/'input.part.npy',mode='w+',dtype=np.uint8,shape=(len(seq),6,416,640,3))
    start=perf_counter()
    try:
        for k,s in enumerate(seq):
            for i,c in enumerate(CAMS):
                raw[k,i]=cams[c].read(s)
            if k%100==0:print('decode',k,round(perf_counter()-start,2),flush=True)
    finally:
        for reader in cams.values():reader.cap.release()
    raw.flush()
    del raw
    (D/'input.part.npy').replace(D/'inputs.npy')
    (D/'inputs.json').write_text(json.dumps([seq,CAMS]))
    print('decoded',len(seq),round(perf_counter()-start,2),flush=True)

def detections(tag='n'):
    seq=timeline()
    path=CACHE if tag=='cached' else D/(tag+'.jsonl.gz')
    with gzip.open(path,'rt',encoding='utf8') as fp:
        meta=json.loads(next(fp))
        assert meta['weights']==SHA['n' if tag=='cached' else tag.split('_')[0]]
        values=[]
        for k,line in enumerate(fp):
            t,objs=json.loads(line)
            assert t==seq[k] and set(objs)==set(CAMS)
            values.append(objs)
    assert len(values)==len(seq)
    return values

def session(tag,device):
    path=VEHICLE_MODEL if tag=='n' else D/('yolo26'+tag+'-seg.onnx')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA[tag]
    options=ort.SessionOptions()
    options.enable_mem_pattern=False
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads=3
    net=ort.InferenceSession(str(path),options,providers=[('DmlExecutionProvider',{'device_id':device}),'CPUExecutionProvider'])
    assert net.get_providers()[0]=='DmlExecutionProvider'
    net.disable_fallback()
    print(tag,net.get_providers(),net.get_inputs()[0].shape,[o.shape for o in net.get_outputs()],flush=True)
    assert net.get_inputs()[0].shape==[1,3,480,640]
    return net

def infer(tag,device,confidence=.24):
    raw=image_cache()
    seq=timeline()
    assert json.loads((D/'inputs.json').read_text())==[seq,list(CAMS)]
    net=session(tag,device)
    for j in range(6):detect(net,raw[0,j])
    times=[]
    total=0
    start=perf_counter()
    run=tag if confidence==.24 else tag+f"_{round(confidence*100):02d}"
    dest=D/(run+'.jsonl.gz')
    with gzip.open(dest.with_suffix('.part'),'wt',encoding='utf8',compresslevel=2) as fp:
        fp.write(json.dumps(dict(weights=SHA[tag],model='yolo26'+tag+'-seg.onnx',device=device,confidence=confidence))+'\n')
        for k,s in enumerate(seq):
            boxes={}
            perf=[]
            for i,c in enumerate(CAMS):
                a=raw[k,i]
                t=perf_counter()
                boxes[c]=detect(net,a,confidence=confidence)
                perf.append((perf_counter()-t)*1000.)
                total+=len(boxes[c])
            fp.write(json.dumps([s,boxes],separators=(',',':'))+'\n')
            times.append(perf)
            if k%60==0:print(tag,k,total,round(perf_counter()-start,2),flush=True)
    dest.with_suffix('.part').replace(dest)
    tt=np.sum(times,axis=1)
    (D/(run+'_timing.json')).write_text(json.dumps(dict(tag=tag,total=total,median=float(np.median(tt)),
        p95=float(np.percentile(tt,95)),mean=float(tt.mean()),timings=times)))
    print('done',tag,total,float(np.median(tt)),flush=True)
    if tag=='n' and confidence==.24 and CACHE.exists():
        old=detections('cached')
        new=detections(tag)
        same=sum([{key:x[key] for key in ('box','score','cls','poly')} for x in o[c]]==r[c]
                 for o,r in zip(old,new) for c in CAMS)
        print('exact camera frames matching previous detector',same,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--confidence',type=float,default=.24)
    p.add_argument('--device',type=int,default=1)
    p.add_argument('--models',default='nsm')
    args=p.parse_args()
    D.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(2)
    if args.prepare:prepare()
    for tag in args.models:infer(tag,args.device,args.confidence)
