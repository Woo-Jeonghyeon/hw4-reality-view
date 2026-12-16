"""Re-measure painted edges in registered HW4 frames. No rendered pixels are inputs."""
import base64
from functools import lru_cache
import json
import pickle

from clip import CACHE, CAMS, FIXED, MODELS, SEQ, cv2, np, source_clock, to_world, to_ego
from fixed_floor import RegisteredFloor
from markings import marks

STUDY = CACHE/'lane_study'
STUDY.mkdir(exist_ok=True)


def extract():
    from hw4_temporal_road import on_ground
    rig=RegisteredFloor()
    d=rig.drive
    rows=[]
    try:
        with source_clock(True):
            for k, seq in enumerate(SEQ):
                s=int(seq)
                for cam in CAMS:
                    parts=marks(k,cam)
                    if not parts: continue
                    uv=np.concatenate([p for _,p in parts])
                    raw,ok=on_ground(d,cam,s,uv)
                    xy=(raw-d.pos[s-d.first])@d.world_axes(s)[:2,:2]
                    ego=np.c_[xy,np.zeros(len(xy))]
                    world=to_world(k,ego)
                    i=0
                    for t,p in parts:
                        j=i+len(p)
                        valid=ok[i:j]
                        if valid.sum()>=2:
                            rows.append((k,cam,t,p[valid],ego[i:j][valid],world[i:j][valid]))
                        i=j
                if k%100==0:print('Source exposure',k,flush=True)
    finally:
        rig.close()
    return rows


def observations():
    path=STUDY/'source_strips.pkl'
    if not path.exists():
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(pickle.dumps(extract(),protocol=5))
        tmp.replace(path)
    frames=[[] for _ in SEQ]
    with source_clock(True):
        for k,c,t,uv,xy,w in pickle.loads(path.read_bytes()):
            if len(uv)<2:continue
            if not np.allclose(w,to_world(k,xy),atol=1e-6):
                raise ValueError('Source clock mismatch, rebuild '+str(path))
            frames[k].append((c,t,uv,w))
    return frames


@lru_cache(maxsize=3)
def chunk(num):
    path=FIXED/f'joint_fit/observed_surface/{num:02d}.js'
    rows=json.loads(path.read_text().split('=',1)[1].strip().rstrip(';'))
    results=[]
    for row in rows:
        x,y,nx,ny=row['grid']
        z=np.frombuffer(base64.b64decode(row['z']),'<i2').reshape(ny,nx).astype('f')*.0001
        results.append((np.array([x,y]),z))
    return results


def elevation(k,points):
    from render_review import lookup
    origin,z=chunk(k//15)[k%15]
    coords=(points[:,:2]-origin).astype('f')
    return lookup(z,coords)


def lifted(k,cam,flat):
    eye=to_world(k,MODELS[cam][[6,7,4]])
    d=(eye-flat)/eye[2]
    pts=flat.copy()
    for _ in range(3):
        z=elevation(k,pts)
        pts=flat+d*z[:,None]
    return pts


def sample_along(p,values):
    if p[0,1]>p[-1,1]:p=p[::-1]
    if np.any(np.diff(p[:,1])<-.02):return np.full(len(values),np.nan)
    return np.interp(values,p[:,1],p[:,0],left=np.nan,right=np.nan)


def front_segments(src):
    """Only longitudinal, continuous strokes. Never join across a gap in the mask."""
    result=[]
    for k,parts in enumerate(src):
        lines=[]
        for c,t,uv,w in parts:
            if c!='front' or len(w)<4:continue
            xy=to_ego(k,w)
            if np.ptp(xy[:,1])<1.5 or abs(np.ptp(xy[:,0]))>.65*np.ptp(xy[:,1]):continue
            h=lifted(k,c,w)
            lines.append((t,w,h,xy))
        result.append(lines)
    return result


def audit():
    """Disjoint captures. Association is frozen on flat projections for a paired check."""
    src=observations()
    rows=[]
    with source_clock(True):
        prior=front_segments(src)
        for k,parts in enumerate(src):
            for cam,t,uv,w in parts:
                if len(w)<4:continue
                nxt=to_ego(k,w)
                if np.ptp(nxt[:,1])<.4 or np.ptp(nxt[:,0])>.5*np.ptp(nxt[:,1]):continue
                if cam=='front':
                    # Last usable part of front capture, independent of earlier frames.
                    refs=(nxt[:,1]>=6.5)&(nxt[:,1]<=9.5)
                    if sum(refs)<3: continue
                else:
                    refs=(nxt[:,1]>-2.)&(nxt[:,1]<8.)
                    if sum(refs)<3: continue
                ref=nxt[refs]
                ref_h=to_ego(k,lifted(k,cam,w[refs]))
                if np.ptp(ref[:,1])<.30: continue
                for d in [4,9,15,21,30,39,48,60]:
                    j=k-d
                    if j<0:continue
                    best=None
                    for col,flat,high,xy in prior[j]:
                        if col!=t:continue
                        a=to_ego(k,flat)
                        if a[:,1].min()>ref[:,1].max() or a[:,1].max()<ref[:,1].min():continue
                        err=sample_along(a,ref[:,1])-ref[:,0]
                        alt=sample_along(to_ego(k,high),ref_h[:,1])-ref_h[:,0]
                        good=np.isfinite(err+alt)
                        if good.sum()<3 or np.ptp(ref[good,1])<.25:continue
                        # Exclude a completely different marking and crosswalk strokes.
                        median=np.median(err[good])
                        if abs(median)>.7 or np.std(err[good])>.13:continue
                        if best is None or abs(median)<abs(best[0]):
                            at=to_ego(j,w[refs][good])
                            best=(median,np.median(alt[good]),np.median(at[:,1]),np.median(at[:,0]),np.median(ref[good,0]))
                    if best is not None:rows.append((k,j,cam,t,*best))
    return rows


if __name__=='__main__':
    rows=audit()
    (STUDY/'repeat.json').write_text(json.dumps(rows))
    for cam in CAMS:
        for color in ['yellow','white']:
            for near in [True,False]:
                arr=np.array([[k,j,abs(a)*100,abs(b)*100,y,x,q] for k,j,c,t,a,b,y,x,q in rows
                              if c==cam and t==color and (abs(q)<4)==near])
                if not len(arr):continue
                print(cam,color,'ego' if near else 'outer',len(arr),len(np.unique(arr[:,0])))
                for lo,hi in zip([0,10,14,18,22,26],[10,14,18,22,26,30]):
                    sub=arr[(arr[:,4]>=lo)&(arr[:,4]<hi)]
                    if len(sub):
                        print(lo,hi,len(sub),np.percentile(sub[:,2:4],[50,90],axis=0).round(1).T.ravel())
