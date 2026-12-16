"""Joint static experiment. Run from the driving project root, using the original .orbit-review/rigfit modules."""
import sys, os, time, json, argparse, hashlib
from pathlib import Path
HOME=Path(__file__).resolve().parent
ROOT=Path.cwd()
R=ROOT/'.orbit-review'/'rigfit'
assert R.is_dir(), 'Run from the HW4 project root'
sys.path[:0]=[str(ROOT),str(R),str(R.parent),str(ROOT/'.gs_runtime')]
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('RIG_STRAIGHT','1')
os.environ.setdefault('RIG_LIMIT','1')
import numpy as np
import cv2
import dataset as ds
import render as renderer
import evaluate as ev
from gpu import sync,free
cv2.setNumThreads(1)
BASE=R/'clean07.npy'
BUDGET=886592
ORDER=ds.ORDER
EXPOSURES=np.asarray(ds.tl['sourcePoses'])[:,:3]
PLAYBACK=np.asarray(ds.tl['poses'])[:,:3]
assert EXPOSURES.shape==PLAYBACK.shape==(600,3)
assert np.max(abs(EXPOSURES[::5]-PLAYBACK[::5]))<1e-6
assert ds.T is renderer.T is ev.T
def set_pose(source=True):
    # In-place because the original projection utilities share this ndarray.
    ds.T[:]=EXPOSURES if source else PLAYBACK
def checked_model(src):
    m=np.load(src,allow_pickle=False)
    assert m.shape==(BUDGET,13) and m.dtype==np.float32 and np.isfinite(m).all()
    assert m[:,2].min()>.16 and m[:,9:].min()>=0 and m[:,9:].max()<=1
    return np.ascontiguousarray(m)
def raw_views(key='val'):
    assert key in ('test','val')
    for k in range(600):
        if ds.split(k)!=key: continue
        for c in ORDER:
            assert not ds.train(k,c)
            p=(R if key=='val' else HOME/'data'/'test')/f'{key}_{k:03}_{c}.npz'
            with np.load(p,allow_pickle=False) as z:
                yield k,c,z['rgb'],z['sem']
def render8(scene,k,c):
    scene.run(k,c)
    return np.clip(np.rint(scene.out.get()*255),0,255).astype('u1')
def save_json(p,obj):
    tmp=p.with_suffix('.part.json')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def load_raw(k,c):
    assert ds.train(k,c)
    with np.load(ds.path(k,c)) as z:
        return z['rgb'],z['kind']
def measures(out,rgb,sem,detail=True):
    basic=ev.score(out,rgb,sem)
    if not detail:return basic
    v=renderer.surface(sem)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    edge=(cv2.Canny(gray,35,85)>0)&v
    delta=cv2.absdiff(out[:,:,:3],rgb).mean(-1)
    # Partition the positive static region rather than scoring background pixels as foreground.
    inside=cv2.erode(v.astype('u1'),np.ones((9,9),'u1')).astype(bool)
    y,x=np.indices(v.shape)
    dark=(gray<95)&v
    vertical=(cv2.morphologyEx(dark.astype('u1'),cv2.MORPH_OPEN,np.ones((19,3),'u1'))!=0)
    contrast=(cv2.dilate(gray,np.ones((1,29),'u1')).astype(int)-gray>33)
    thin=vertical&contrast&(x>=12)&(x<628)
    high=(out[:,:,3]>16)&(sem==2)
    return np.r_[basic,edge.sum(),delta[edge].sum(),inside.sum(),delta[inside].sum(),thin.sum(),delta[thin].sum(),
                 (thin&(out[:,:,3]>127)).sum(),high.sum()]
def summarize(rows):
    def on(rs):
        agg=np.sum([np.asarray(r[2]) for r in rs],0)
        out=ev.stats([agg[:12]])
        if len(agg)>12:
            out.update(edge=float(agg[13]/max(agg[12],1)),interior=float(agg[15]/max(agg[14],1)),
                       dark_vertical=float(agg[17]/max(agg[16],1)),vertical_coverage=float(100*agg[18]/max(agg[16],1)),
                       faint_sky=float(100*agg[19]/max(agg[4],1)))
        return {k:round(v,5) for k,v in out.items()}
    parts={c:on([r for r in rows if r[1]==c]) for c in ORDER}
    parts['all']=on(rows)
    return parts
def validate(scene,views,tag,detail=False,save_images=False):
    records=[]
    start=time.perf_counter()
    dest=HOME/'scores'
    dest.mkdir(exist_ok=True)
    for k,c,rgb,sem in views:
        p=render8(scene,k,c)
        if save_images and k in (10,100,175,250,280,295,310,325,340,415,505,595):
            pic=np.vstack((rgb,p[:,:,:3],cv2.cvtColor(p[:,:,3],cv2.COLOR_GRAY2RGB)))
            cv2.imwrite(str(dest/f'{tag}_{k}_{c}.png'),pic[:,:,::-1])
        records.append((k,c,measures(p,rgb,sem,detail).tolist()))
    stat=summarize(records)
    save_json(dest/(tag+'.json'),dict(summary=stat,records=records))
    print(tag,len(records),stat['all'],'time',round(time.perf_counter()-start,1),flush=True)
    return stat
if __name__=='__main__':
    set_pose()
    views=list(raw_views())
    assert len(views)==120
    scene=renderer.Scene(checked_model(BASE),training=False)
    validate(scene,views,'native',True,True)
    scene.close()
