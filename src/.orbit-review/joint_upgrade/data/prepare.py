"""Restore missing calibrated RGB, semantic, and train-only depth caches.

Run from project root with python -B .orbit-review/joint_upgrade/data/prepare.py.
Uses existing rigfit split and raw-frame reader. Unmodified files are never replaced.
"""
from pathlib import Path
import os
import sys
import json
import time
from collections import Counter
from uuid import uuid4

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
if Path.cwd().resolve()!=ROOT:
    raise RuntimeError('Run from the original project root')
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FFMPEG_THREADS'):
    os.environ[name]='1'
sys.path[:0]=[str(ROOT/p) for p in ('.orbit-review/rigfit','.orbit-review','.gs_runtime','.')]
import cv2
import numpy as np
import onnxruntime as ort
import dataset as ds
from hw4_front_background import classes
cv2.setNumThreads(1)


def model(filename):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=3
    opt.inter_op_num_threads=1
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    opt.add_session_config_entry('session.inter_op.allow_spinning','0')
    m=ort.InferenceSession(str(ds.root/'models'/filename),sess_options=opt,providers=['CPUExecutionProvider'])
    assert m.get_providers()==['CPUExecutionProvider']
    return m


def timeline():
    split=json.loads((ds.exp/'split.json').read_text('utf-8-sig'))
    source=ds.tl['sourceSeq']
    assert len(split)==len(source)==len(set(source))==600 and source[0]==372 and source[-1]==1090
    assert all(row==dict(frame=k,seq=source[k],split=ds.split(k),cameras=[c for c in ds.cams if ds.train(k,c)]) for k,row in enumerate(split))
    groups={g:set(row['seq'] for row in split if row['split']==g) for g in ('fit','val','test')}
    assert sum(map(len,groups.values()))==len(set.union(*groups.values()))
    assert {g:len(v) for g,v in groups.items()}=={'fit':200,'val':40,'test':80}
    rows=ds.duckdb.sql("select camera,frame_seq_no,frame_index from read_parquet(?) where clip_id='clip_00'",params=[str(ds.root/'data/camera_frames.parquet')]).fetchall()
    maps={}
    for c in ds.cams:
        pairs=[(s,i) for cam,s,i in rows if cam==c]
        maps[c]=dict(pairs)
        assert len(pairs)==len(maps[c])==len(set(maps[c].values()))
        idx=[maps[c][s] for s in source]
        assert np.all(np.diff(idx)>0)
        cap=cv2.VideoCapture(str(ds.root/'videos'/'clip_00'/f'{c}.mp4'))
        assert cap.isOpened() and idx[-1]<int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(c,'indices',idx[0],idx[-1],'raw WxH',int(cap.get(3)),int(cap.get(4)))
        cap.release()
    return split,maps


def jobs(split):
    for k,row in enumerate(split):
        g=row['split']
        if g=='unused': continue
        for c in (row['cameras'] if g=='fit' else ds.ORDER):
            if g=='val': out=ds.exp/f'val_{k:03}_{c}.npz'
            elif g=='test': out=HERE/'test'/f'test_{k:03}_{c}.npz'
            else: out=ds.path(k,c)
            yield g,k,c,row['seq'],out


def save_new(out,**items):
    if out.exists():return False
    tmp=HERE/(uuid4().hex+'.npz')
    try:
        np.savez(tmp,**items)
        # os.rename on Windows fails if the destination exists.
        try:
            if os.name=='nt':os.rename(tmp,out)
            else:os.link(tmp,out)
        except FileExistsError:
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


def verify(work):
    counts=Counter()
    for g,k,c,s,out in work:
        with np.load(out,allow_pickle=False) as z:
            rgb=z['rgb']; sem=z['kind' if g=='fit' else 'sem']
            assert rgb.shape==(416,640,3) and rgb.dtype==np.uint8 and rgb.any()
            assert sem.shape==(416,640) and sem.dtype==np.uint8
            if g=='fit':
                d=z['depth']
                assert d.dtype==np.float16 and np.isfinite(d).all() and d.ndim==2
        counts[g]+=1
    return counts


def main():
    start=time.monotonic()
    split,maps=timeline()
    work=list(jobs(split))
    assert Counter(t[0] for t in work)=={'fit':960,'val':120,'test':240}
    if '--verify' in sys.argv:
        print('Verified',verify(work));return
    (HERE/'test').mkdir(exist_ok=True)
    depth=seg=None
    # Validation and test caches are evaluated before any training data are needed.
    groups=[('held_out',[t for t in work if t[0]!='fit']),('front_pillars',[t for t in work if t[0]=='fit' and t[2] in ds.ORDER]),('other_cameras',[t for t in work if t[0]=='fit' and t[2] not in ds.ORDER])]
    for name,batch in groups:
        if '--held-only' in sys.argv and name!='held_out':continue
        print('Start',name,len(batch),sum(1 for *_,p in batch if not p.exists()),'missing')
        start_batch=time.monotonic()
        readers={}
        try:
            for i,(g,k,c,s,dst) in enumerate(batch,1):
                if dst.exists(): continue
                if c not in readers:readers[c]=ds.Reader(c,maps[c])
                reader=readers[c]
                pic=reader.read(s)
                assert reader.next==maps[c][s]+1 and pic.shape==(416,640,3)
                mask=ds.work/'raw-camera-classes'/f'{c}_{s}.png'
                if mask.exists(): sem=cv2.imread(str(mask),0)
                else:
                    assert c not in ds.ORDER
                    if seg is None:seg=model('segformer_b0_ade.onnx')
                    sem=classes(pic,seg)
                assert sem.shape==pic.shape[:2]
                sem=ds.kinds(k,c,sem)
                rgb=np.ascontiguousarray(pic[:,:,::-1])
                if g=='fit':
                    assert ds.train(k,c)
                    if depth is None:depth=model('depth_v2_small_int8.onnx')
                    d=ds.sample_mono(rgb,depth)
                    assert np.isfinite(d).all()
                    save_new(dst,rgb=rgb,kind=sem,depth=d)
                else:
                    assert not ds.train(k,c)
                    save_new(dst,rgb=rgb,sem=sem)
                if i==1 or i%30==0:
                    print(name,i,k,c,'seconds',round(time.monotonic()-start_batch,1),flush=True)
        finally:
            for r in readers.values():r.cap.release()
        print(name,'verified',verify(batch),'total seconds',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':main()
