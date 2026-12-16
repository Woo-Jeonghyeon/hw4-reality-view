"""Frozen physical rig, actual frame indices and COLMAP playback coordinates."""
import json
import sys
import atexit
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / '.gs_runtime')]
import cv2
import duckdb
import numpy as np
from hw4_fixed_calibration import physical_models
from hw4_frame_tracking import Reader, project, rotations
from refit_hw4_public import rays

HW = ROOT / 'tesla_hw4'
CACHE = ROOT / '.orbit-review/road_surface_20s'
CACHE.mkdir(exist_ok=True)
FIXED = HW / 'gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/fixed_calibration'
TIMELINE = json.loads((FIXED/'playback_30.js').read_text().split('=',1)[1].strip().rstrip(';'))
SEQ = np.asarray(TIMELINE['sourceSeq'])
POSE = np.asarray(TIMELINE['poses'])[:, :3]
ROT = rotations(POSE[:, 2])
DISPLAY_POSE = POSE.copy()
CAMS = ('front', 'left_pillar', 'right_pillar')
MODELS = physical_models()
cv2.setNumThreads(2)
DIRECT_VIDEO=False


def to_world(k, xyz):
    xyz = np.asarray(xyz, dtype=float).copy()
    xyz[..., :2] = xyz[..., :2] @ ROT[k].T + POSE[k, :2]
    return xyz


def to_ego(k, xyz):
    xyz = np.asarray(xyz, dtype=float).copy()
    xyz[..., :2] = (xyz[..., :2] - POSE[k, :2]) @ ROT[k]
    return xyz


def screen(k, cam, world):
    return project(MODELS[cam], to_ego(k, world))


def world_rays(k, cam, uv):
    m = MODELS[cam]
    origin = to_world(k, m[[6,7,4]])
    direction = rays(m, np.asarray(uv,dtype=float))
    direction[..., :2] = direction[..., :2] @ ROT[k].T
    return origin, direction / np.linalg.norm(direction, axis=-1, keepdims=True)


def intersect(k, cam, uv, height=0.):
    o, r = world_rays(k, cam, uv)
    t = (np.asarray(height)-o[2]) / np.minimum(-1e-7, r[...,2])
    return o + t[...,None]*r


def inside(uv, depth, margin=4):
    x,y=uv.T
    return (depth>1)&(x>=margin)&(x<640-margin)&(y>=margin)&(y<416-margin)


def readers():
    rows = duckdb.sql("select camera,frame_seq_no,frame_index,t_s from read_parquet(?) where clip_id='clip_00'",params=[str(HW/'data/camera_frames.parquet')]).fetchall()
    stamps = []
    maps = {}
    for cam in CAMS:
        rows_cam = {s:(i,t) for c,s,i,t in rows if c==cam}
        stamps.append([rows_cam[s][1] for s in SEQ])
        maps[cam] = Reader(cam,{s:v[0] for s,v in rows_cam.items()})
    assert np.ptp(stamps,axis=0).max()<.001
    return maps


def cache_sources():
    # Lossless image cache. It lets model variants use precisely the same sources.
    marker = CACHE/'raw_complete'
    if marker.exists():return
    rr = readers()
    try:
        for k, s in enumerate(SEQ):
            for cam in CAMS:
                pic = rr[cam].read(s)
                assert cv2.imwrite(str(CACHE/f'{k:03}_{cam}.png'),pic,[cv2.IMWRITE_PNG_COMPRESSION,1])
    finally:
        for rd in rr.values():rd.cap.release()
    marker.touch()


@lru_cache(maxsize=40)
def frame(k, cam):
    path=CACHE/f'{k:03}_{cam}.png'
    if not DIRECT_VIDEO and path.is_file():
        im=cv2.imread(str(path))
    else:
        im=video_sources()[cam].read(int(SEQ[k]))
    assert im is not None and im.shape==(416,640,3), (k,cam)
    return im


@lru_cache(maxsize=1)
def video_sources():
    opened=readers()
    for reader in opened.values():atexit.register(reader.cap.release)
    return opened


@lru_cache(maxsize=45)
def labels(k, cam):
    lab=cv2.imread(str(ROOT/'.orbit-review/raw-camera-classes'/f'{cam}_{SEQ[k]}.png'),0)
    assert lab is not None and lab.shape==(416,640)
    return lab


def checks():
    assert len(SEQ)==600 and np.all(np.diff(SEQ)>0)
    for cam in CAMS:
        for k in (0,150,299,599):
            uv=np.array([[310.,340.],[212.,295.],[415.,305.]])
            xyz=intersect(k,cam,uv)
            xy,z=screen(k,cam,xyz)
            np.testing.assert_allclose(uv,xy,atol=1e-7)
            assert z.min()>0
    reference=[dict(seq=int(s),pose=p.tolist()) for s,p in zip(SEQ,exposure_poses())]
    (CACHE/'exposure_reference.json').write_text(json.dumps(reference,separators=(',',':')),encoding='ascii')


@lru_cache(maxsize=1)
def exposure_poses():
    """The existing pose trajectory evaluated at physical exposure timestamps."""
    fitted=np.loadtxt(FIXED.parents[1]/'trajectory.csv',delimiter=',',skiprows=1)
    ticks=fitted[0,0]+np.arange(len(SEQ))*36/30
    rows=duckdb.sql("select frame_seq_no,vehicle_speed_mps,heading_change_deg from read_parquet(?) where clip_id='clip_00' and frame_seq_no between ? and ? order by frame_seq_no",params=[str(HW/'data/telemetry.parquet'),int(SEQ[0]),int(np.ceil(ticks[-1]))]).fetchall()
    seq,speed,yaw=np.asarray(rows).T
    yaw=np.unwrap(np.deg2rad(yaw))
    speed=speed.copy();speed[0]=0
    pos=np.cumsum(rotations(yaw)[:,:,1]*speed[:,None]/36,axis=0)
    native=np.c_[pos,yaw]
    fixed=fitted[:,4:7].copy();fixed[:,2]=np.unwrap(fixed[:,2])
    for axis in range(3):
        diff=fixed[:,axis]-np.interp(fitted[:,0],seq,native[:,axis])
        native[:,axis]+=np.interp(seq,fitted[:,0],diff)
    playback=np.column_stack([np.interp(ticks,seq,axis) for axis in native.T])
    np.testing.assert_allclose(playback,DISPLAY_POSE,atol=1e-6)
    np.testing.assert_array_equal(np.floor(ticks).astype(int),SEQ)
    return native[SEQ-SEQ[0]]


@contextmanager
def source_clock(at_exposure):
    prior=POSE.copy()
    POSE[:]=exposure_poses() if at_exposure else DISPLAY_POSE
    ROT[:]=rotations(POSE[:,2])
    try:
        yield
    finally:
        POSE[:]=prior
        ROT[:]=rotations(POSE[:,2])


if __name__=='__main__':
    checks()
    cache_sources()
