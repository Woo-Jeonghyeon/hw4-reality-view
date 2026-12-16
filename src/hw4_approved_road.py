"""Pinned HW4 ground calibration. Sensor extrinsics remain physical for non-road geometry."""
import json
from pathlib import Path
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
CAL=ROOT/'tesla_hw4'/'calibration'
PATH=CAL/'road_approved_20s.json'
CONFIG=json.loads(PATH.read_text(encoding='utf8'))
IDENTITY=hashlib.sha256(PATH.read_bytes()).hexdigest()
for _name in ('fixed_20s.json','rig_20s_models.json'):
    if hashlib.sha256((CAL/_name).read_bytes()).hexdigest()!=CONFIG['inputs'][_name]:
        raise ValueError(f'{_name} changed. Recheck the approved ground calibration.')
BASE=json.loads((CAL/'fixed_20s.json').read_text(encoding='utf8'))['road']
CAMERAS=json.loads((CAL/'rig_20s_models.json').read_text(encoding='utf8'))['models']
def projection():
    w,h=CONFIG['canvas_wh']
    f=BASE['focal_px']
    return np.array([[f,0,(w-1)/2],[0,-f,(h-1)/2],[0,0,1.]])@BASE['view_rows']@np.column_stack((np.eye(3)[:,:2],-np.array(BASE['eye_m'])))
G=projection()
def inverse_plane(a):
    if a is None:return np.eye(3)
    b=a['dx']+(1.-a['width'])*a['x0']-a['slope']*a['pivot']
    crop=np.array([[a['width'],a['slope'],b],[0.,1.,a['dy']],[0.,0.,1.]])
    t=np.eye(3);t[:2,2]=a['east'],a['north']
    return np.linalg.inv(np.linalg.solve(G,crop@G)@t)
INVERSE={k:inverse_plane(a) for k,a in CONFIG['adjustments'].items()}
FORWARD={k:np.linalg.inv(a) for k,a in INVERSE.items()}
near=CONFIG['right_repeater_inverse_m']
def _delta(x):
    t=np.clip((x-near['inner'])/(near['outer']-near['inner']),0.,1.)
    return near['shift']*(1.-t*t*(3.-2.*t))
def _warp(xy,m):
    q=xy@m[:,:2].T+m[:,2]
    w=q[...,2:]
    return q[...,:2]/np.where(abs(w)>1e-10,w,np.copysign(1e-10,w))
def camera_from_ground(cam,xy):
    """Destination road metres -> ray-plane intersection, before projecting the physical lens."""
    p=np.asarray(xy,dtype=float)
    if cam=='right_repeater':
        p=p.copy()
        p[...,0]+=_delta(p[...,0])
    return _warp(p,INVERSE[cam])
def ground_from_camera(cam,xy):
    """Ray intersection -> destination road metres, including the monotone near-field correction."""
    p=_warp(np.asarray(xy,dtype=float),FORWARD[cam])
    if cam=='right_repeater':
        v=p[...,0].copy()
        for _ in range(30):
            p[...,0]=v-_delta(p[...,0])
    return p
def ground_support(c,uv,z,d):
    # Same normal observation windows as compare_projection_cuts.bounds.
    # No diagnostic extrapolation at an edge or beyond the horizon.
    u,v=uv.T
    if c in ('front','right_pillar'):
        lo=248 if c=='front' else 238
        edge=np.minimum.reduce((u-12,627-u,v-lo,400-v))
        weight=np.clip(edge/36,0,1)*np.clip((37-d)/12,0,1)/(1+.013*d**2)
        return (weight>.018)&(z>=1.2)&~((c=='right_pillar')&(v<252)&(u>567))
    if c=='left_pillar':
        return (z>1.2)&(u>12)&(u<626)&(v>249)&(v<395)&(d<29)
    if c=='back':
        return (z>.25)&(u>40)&(u<600)&(v>158)&(v<330-.00094*(u-320)**2)
    lo,hi=(52,626) if c=='left_repeater' else (14,588)
    return (z>.25)&(u>lo)&(u<hi)&(v>298)&(v<405)

def browser_config():
    return dict(**CONFIG,sha256=IDENTITY,lookup={c:m.flatten('F').tolist() for c,m in INVERSE.items()})
def export():
    target=ROOT/'tesla_hw4'/'gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view'/'approved_road.js'
    target.write_text('window.hw4FixedRoad='+json.dumps(browser_config(),separators=(',',':'))+';\n',encoding='ascii')
if __name__=='__main__':
    export()
    for c in INVERSE:
        pts=np.random.default_rng(12).uniform([-9.,-5.],[9.,26.],(1000,2))
        np.testing.assert_allclose(ground_from_camera(c,camera_from_ground(c,pts)),pts,atol=1e-8)
    print(IDENTITY)
