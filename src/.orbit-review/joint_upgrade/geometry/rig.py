"""Fixed-rig camera geometry and CPU-only training subset. No held-out frames used."""
import os, sys
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
os.environ['OPENCV_FFMPEG_THREADS']='2'
import json
import numpy as np
import cv2
cv2.setNumThreads(2)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
EXP=ROOT/'.orbit-review/rigfit'
DATA=ROOT/'tesla_hw4'
FIX=DATA/'gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/fixed_calibration'
sys.path.insert(0,str(ROOT))
sys.path.append(str(ROOT/'.gs_runtime'))
from hw4_fixed_calibration import physical_models
from calibrate_hw4_road import basis
TL=json.loads((FIX/'playback_30.js').read_text().split('=',1)[1].strip().rstrip(';'))
T=np.asarray(TL['sourcePoses'])
K=physical_models()
SPLIT=json.loads((EXP/'split.json').read_text())
FRAMES={c:np.array([r['frame'] for r in SPLIT if c in r['cameras']],int) for c in K}
for c,ks in FRAMES.items():
    assert all(SPLIT[k]['split']=='fit' and SPLIT[k]['seq']==TL['sourceSeq'][k] for k in ks)
def cal(k,c):
    x,y,yaw=T[k]
    ct,st=np.cos(yaw),np.sin(yaw)
    rot=np.array([[ct,st,0],[-st,ct,0],[0,0,1.]])
    model=K[c]
    return rot@model[[6,7,4]]+[x,y,0],basis(*model[1:4])@rot.T
def rays(c,uv):
    f,b=K[c][[0,5]]
    xy=(uv-[319.5,207.5])/f
    return np.concatenate((xy,1-b*(xy*xy).sum(axis=-1,keepdims=True)),axis=-1)
def proj(k,c,pts):
    o,R=cal(k,c)
    local=(pts-o)@R.T
    f,b=K[c][[0,5]];z=local[...,2]
    den=np.maximum(.001,z+np.sqrt(z*z+4*b*np.sum(local[...,:2]**2,axis=-1)))
    return local[...,:2]*((2*f)/den)[...,None]+[319.5,207.5],z

def read(c):
    im=np.load(HERE/(c+'.npy'),mmap_mode='r')
    return {int(k):im[i] for i,k in enumerate(FRAMES[c])}

def extract(c):
    import duckdb
    db=duckdb.connect(config={'threads':2})
    rows=db.execute("select frame_seq_no,frame_index from read_parquet(?) where clip_id='clip_00' and camera=?", [str(DATA/'data/camera_frames.parquet'),c]).fetchall()
    db.close()
    mapping=dict(rows)
    masks=json.loads((DATA/'vehicle_tracks20_contact/traffic_masks.json').read_text())
    cap=cv2.VideoCapture(str(DATA/'videos/clip_00'/(c+'.mp4')))
    first=mapping[TL['sourceSeq'][FRAMES[c][0]]]
    cap.set(1,first)
    j=first
    arr=np.lib.format.open_memmap(HERE/(c+'.tmp.npy'),mode='w+',dtype=np.uint8,shape=(len(FRAMES[c]),416,640,4))
    for i,k in enumerate(FRAMES[c]):
        seq=TL['sourceSeq'][k]
        idx=mapping[seq]
        assert j<=idx
        while j<idx:assert cap.grab();j+=1
        ok,image=cap.read();assert ok
        j+=1
        image=cv2.resize(image,(640,416),interpolation=cv2.INTER_AREA)
        arr[i,:,:,:3]=image[:,:,::-1]
        sem=cv2.imread(str(ROOT/'.orbit-review/raw-camera-classes'/f'{c}_{seq}.png'),0)
        dynamic=np.zeros_like(sem)
        for obj in masks[c].get(str(seq),masks[c].get(str(seq-1),[])):
            cv2.fillPoly(dynamic,[np.array(obj['poly'],'i4')],1)
        dynamic[np.isin(sem,[12,20,76,80,83,102,127])]=1
        sem[cv2.dilate(dynamic,np.ones((7,7),'u1'))!=0]=254
        arr[i,:,:,3]=sem
    cap.release()
    arr.flush()
    del arr
    (HERE/(c+'.tmp.npy')).replace(HERE/(c+'.npy'))
    print(c,len(FRAMES[c]),flush=True)

if __name__=='__main__':
    for c in ('left_pillar','right_pillar','front'):
        extract(c)
