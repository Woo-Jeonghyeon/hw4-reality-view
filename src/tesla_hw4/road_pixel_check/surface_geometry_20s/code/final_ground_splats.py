"""Transfer provenanced floor splats to the pinned physical-camera road map.

The active scene carries learned static background followed by the low layer of
the previous 40-keyframe, 6-camera scene. Verify that byte-for-byte before using
its camera groups. This script is an offline geometric update only.
"""
from pathlib import Path
import json, hashlib, gzip, base64, sys
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'.gs_runtime')]
from hw4_approved_road import (IDENTITY,CONFIG,CAMERAS,BASE,ground_from_camera,camera_from_ground,ground_support)
from hw4_fixed_calibration import original_floor_xy
from hw4_frame_tracking import project, rotations
from refit_hw4_public import ground
import check_hw4_road_pixels as road
from render_hw4_left_coverage import rear_projection

RIG=ROOT/'tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s'
BASELINE=RIG/'gpu_road_view/fixed_calibration'
DEST=BASELINE/'joint_fit'
SOURCE=DEST/'scene.js'
TRAIN=RIG.parent/'hw4_final_calibration_20s_640_4px/calibration.json'
SPLAT=np.dtype([('xyz','<f4',3),('axes','<f2',6),('rgba','u1',4)])
PATCH=np.dtype([('id','<u4'),('xyz','<f4',3),('axes','<f2',6)])
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unpack(path):
    obj=json.loads(path.read_text('ascii').split('=',1)[1].strip().rstrip(';'))
    a=np.frombuffer(gzip.decompress(base64.b64decode(obj['packed'])),dtype=SPLAT)
    route=np.array(obj['route'])
    assert len(a)==int(route[-1,3]) and route.shape==(360,4)
    return a,route
def recover():
    old,route=unpack(BASELINE/'full_scene_no_sky.js')
    points,end=unpack(SOURCE)
    ground_mask=old['xyz'][:,2]<=.16
    first=len(points)-int(ground_mask.sum())
    assert first>0 and np.array_equal(old[ground_mask],points[first:])
    np.testing.assert_array_equal(end[:,:3],route[:,:3])
    np.testing.assert_array_equal(end[:,3],first+np.cumsum(ground_mask)[route[:,3].astype(int)-1])
    priors=load(BASELINE/'calibration_run.json')
    assert priors['profile_sha256']==CONFIG['inputs']['fixed_20s.json']
    assert priors['rig_sha256']==CONFIG['inputs']['rig_20s_models.json']
    assert digest(RIG/'trajectory.csv')==CONFIG['inputs']['trajectory.csv']
    tr=np.loadtxt(RIG/'trajectory.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(route[:,:3],tr[:,4:],atol=1e-6)
    poses={int(t[0]):t[1:] for t in tr}
    sky=load(RIG/'sky_scene/generation.json')['groups']
    train=load(TRAIN)
    assert train['models']==BASE['base_models']
    for name in ('local_right_model','repeater_reference','left_repeater_alignment','right_repeater_alignment'):
        assert train[name]==BASE[name]
    assert len(sky)==len(priors['groups'])==len(train['groups'])==240
    assert np.allclose(road.RIGHT_PRIOR,train['models']['right_pillar'])
    pos=0; offset=first; groups=[]
    for g,h,l in zip(sky,priors['groups'],train['groups']):
        s,c=g['seq'],g['camera']
        assert s==h['seq']==l['frame'] and c==h['camera']==l['camera']
        assert g['new']==h['count'] and g['old']==l['splats']
        stop=pos+g['new']
        candidate=ground_mask[pos:pos+g['ground_low_kept']]
        ids=np.arange(offset,offset+int(candidate.sum()))
        groups.append((c,s,poses[s],ids))
        offset+=int(ground_mask[pos:stop].sum());pos=stop
    assert pos==len(old) and offset==len(points)
    return points,first,groups
def legacy_uv(c,pose,xy):
    # Undo the post-training screen registration first. The original crosswalk
    # taper was evaluated at the pre-COLMAP pose used for the scene seeds.
    raw=original_floor_xy(c,xy)
    pts=np.c_[raw,np.zeros(len(xy))][:,None,:]
    m=np.array(BASE['base_models'][c])
    if c=='right_pillar':
        prev=road.MODELS[c]
        try:
            road.MODELS[c]=np.array(BASE['local_right_model'])
            world=raw@rotations(np.array([pose[2]]))[0].T+pose[:2]
            uv,z=road.road_projection(c,pts,world[:,None,:])
        finally:
            road.MODELS[c]=prev
        return uv[:,0],z[:,0]
    if c in BASE['repeater_reference']:
        uv,z=rear_projection(c,pts,BASE['repeater_reference'][c],BASE['left_repeater_alignment'],
                             BASE['right_repeater_alignment'],model=m)
        return uv[:,0],z[:,0]
    return project(m,pts[:,0])
def convert(c,pose,xy):
    uv,z=legacy_uv(c,pose,xy)
    phys=ground(np.asarray(CAMERAS[c]),uv)
    return ground_from_camera(c,phys),uv,z
def camera_pixels(c,xy):
    p=camera_from_ground(c,xy)
    uv,z=project(np.asarray(CAMERAS[c]),np.c_[p,np.zeros(len(p))])
    return uv,z,np.linalg.norm(p,axis=1)

def seed_distance(c,uv):
    # Independent source check. The archived seed generator sampled undistorted
    # pixels (2 + 4*i, 2 + 4*j). A wrong group, pose or warp destroys this grid.
    m=np.asarray(BASE['base_models'][c])
    r=(uv-[319.5,207.5])/m[0]
    depth=1-m[5]*np.sum(r*r,axis=1,keepdims=True)
    rectified=[319.5,179.5]+r*(2*max(114.,.49*m[0]))/depth
    indices=np.clip(np.rint((rectified-2)/4),[0,0],[159,89])
    return np.linalg.norm(rectified-(4*indices+2),axis=1)

def transfer(c,pose,pts,ids):
    p=pts[ids]
    # Exclude non-planar silhouettes, even if the centre alone is at z=0.
    ok=(np.abs(p['xyz'][:,2])<1e-5)&(p['rgba'][:,3]>0)
    ok&=(np.abs(p['axes'][:,[2,5]].astype(float))<1e-5).all(axis=1)
    ids=ids[ok]
    origin=pose[3:5]
    rot=rotations(np.array([pose[5]]))[0]
    xy=(pts['xyz'][ids,:2]-origin)@rot
    q,uv,z=convert(c,pose,xy)
    seed=seed_distance(c,uv)
    _,z2,d=camera_pixels(c,q)
    visible=(z>.25)&np.isfinite(q).all(axis=1)&ground_support(c,uv,z2,d)
    valid=visible&(seed<.05)
    if not np.any(valid) or np.quantile(seed[visible],.95)>.05:
        raise ValueError(f'Camera attribution failed original pixel grid test for {c}.')
    ids,x,target=ids[valid],xy[valid],q[valid]
    delta=np.linalg.norm(target-x,axis=1)
    # Exclude local folds, singularities and extreme stretching.
    jac=np.stack([(convert(c,pose,x+h)[0]-convert(c,pose,x-h)[0])/.01
                  for h in ([.005,0],[0,.005])],axis=2)
    sv=np.linalg.svd(jac,compute_uv=False)
    stable=(sv[:,0]<3.)&(sv[:,1]>.25)&(np.linalg.det(jac)>0)
    patch=np.empty(len(ids),dtype=PATCH)
    patch['id']=ids
    patch['xyz']=pts['xyz'][ids]
    patch['xyz'][:,:2]=target@rot.T+origin
    t=pts['axes'][ids].astype(float).reshape(-1,2,3)
    t[:,:,:2]=(t[:,:,:2]@rot)@jac.transpose(0,2,1)@rot.T
    patch['axes']=t.reshape(-1,6)
    recovered=(patch['xyz'][:,:2]-origin)@rot
    before=np.linalg.norm(camera_pixels(c,x)[0]-uv[valid],axis=1)
    after=np.linalg.norm(camera_pixels(c,recovered)[0]-uv[valid],axis=1)
    keep=stable&(delta>.0001)&(after<.02)&(after<before)&np.isfinite(patch['axes']).all(axis=1)
    if c=='back':
        assert np.max(delta)<1e-5 and not keep.any()
    stats=np.c_[before,after,delta,seed[valid]]
    return patch[keep],stats[keep],seed[visible],int(len(xy))

def quantiles(a):
    return np.round(np.quantile(a,[.5,.95,1.]),6).tolist() if len(a) else []

def build():
    pts,first,groups=recover()
    assert load(TRAIN)['sample_step_px']==4 and load(TRAIN)['image_size']==[640,360]
    logs={c:[] for c in CAMERAS}
    patches=[]
    for c,s,pose,ids in groups:
        patch,metrics,seed,eligible=transfer(c,pose,pts,ids)
        logs[c].append((metrics,seed,eligible))
        patches.append(patch)
    p=np.concatenate(patches)
    assert PATCH.itemsize==28 and len(p)>0
    assert (p['id'][1:]>p['id'][:-1]).all() and first<=p['id'][0]<=p['id'][-1]<len(pts)
    assert np.array_equal(pts['xyz'][p['id'],2],p['xyz'][:,2])
    assert np.isfinite(p['xyz']).all() and np.isfinite(p['axes']).all()
    info={}
    for c,items in logs.items():
        assert len(items)==40
        metrics=np.vstack([a for a,_,_ in items])
        seed=np.concatenate([b for _,b,_ in items])
        info[c]=dict(frames=len(items),planar=sum(n for _,_,n in items),
                     supported=len(seed),updated=len(metrics),seed_grid_px=quantiles(seed),
                     before_px=quantiles(metrics[:,0]),after_px=quantiles(metrics[:,1]),
                     displacement_m=quantiles(metrics[:,2]))
        print(c,info[c],flush=True)
    body=dict(count=len(pts),n=len(p),stride=PATCH.itemsize,
              calibration=IDENTITY,scene_sha256=digest(SOURCE))
    body['background_unchanged']=first
    report=dict(**body,by_camera=info,
                quantiles=['p50','p95','max'],
                meaning='Mapping consistency only. before/after are inverse-projection residuals against historical camera rays, not real-world road alignment. Ground only, outside approved support preserved.')
    body['packed']=base64.b64encode(p.tobytes()).decode('ascii')
    out=DEST/'final_ground.js'
    tmp=out.with_suffix('.js.partial')
    tmp.write_text('window.finalGround='+json.dumps(body,separators=(',',':'))+';\n',encoding='ascii')
    check=json.loads(tmp.read_text('ascii').split('=',1)[1].strip().rstrip(';'))
    assert base64.b64decode(check['packed'])==p.tobytes()
    tmp.replace(out)
    out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n',encoding='ascii')
    print('Written',out,'records',len(p),'scene',len(pts),flush=True)

if __name__=='__main__':
    build()
