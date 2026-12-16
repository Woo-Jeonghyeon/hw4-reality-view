"""Reproject the trained 20 s scene by source camera and rebuild its photographed ground."""
import argparse
import base64
import gzip
import json
import hashlib
from hw4_gpu_road_export import export_tiles, export_playback, write_script, RefinedTexture, cv2, np
from gs_drive_inputs import basis
from hw4_rear_corner import ASSETS, ROOT, CAL, TRAJ, read_asset
from hw4_fixed_calibration import PROFILE_PATH, RIG_PATH, road_transforms
from hw4_final_calibration_gs import FinalDrive
from hw4_world_photo_seams import export_viewer

DEST = ASSETS/'fixed_calibration'

def source_drive(*,legacy_ground=False):
    d = FinalDrive(2,legacy_ground=legacy_ground)
    if not legacy_ground:
        return d  # FinalDrive already pinned to the verified COLMAP trajectory.
    ids = np.asarray(d.ids)
    for j in range(2):
        d.pos[ids-d.first,j] = np.interp(ids, TRAJ[:,0], TRAJ[:,4+j])
    d.yaw[ids-d.first] = np.interp(ids, TRAJ[:,0], np.unwrap(TRAJ[:,6]))
    return d

def scene(d):
    if not d.legacy_ground:
        raise ValueError('Scene provenance requires source_drive(legacy_ground=True)')
    source, route = read_asset(ASSETS/'full_scene_no_sky.js')
    pts = source.copy()
    for name in ('palm_depth_patch','repeater_background','palm_joint_patch'):
        body = (ASSETS/(name+'.js')).read_text(encoding='utf8').split('=',1)[1]
        patch, _ = json.JSONDecoder().raw_decode(body.lstrip())
        ids = patch['ids']
        assert pts[ids].tobytes() == base64.b64decode(patch['old'])
        pts[ids] = np.frombuffer(base64.b64decode(patch['new']), pts.dtype)
    groups = json.loads((ROOT/'sky_scene/generation.json').read_text())['groups']
    inverse = {cam:np.linalg.inv(t) for cam,t in road_transforms().items()}
    start = 0
    report = []
    for group in groups:
        cam,s = group['camera'],group['seq']
        count = group['new']
        chunk = pts[start:start+count]
        start += count
        old = np.array(CAL['models'][cam])
        rot = d.world_axes(s)
        origin = d.pos[s-d.first]
        eye = np.r_[origin,0]+rot@[*old[6:8],old[4]]
        axes = basis(*old[1:4])@rot.T
        v = d.view(cam,s)
        xy = chunk['xyz'].astype('d')
        tangents = chunk['axes'].astype('d').reshape(-1,2,3)
        floor = (np.arange(count)<group['ground_low_kept']) & (abs(xy[:,2])<.015)
        before = xy.copy()
        if not np.array_equal(old,d.models[cam]):
            # Preserve source-camera coordinates and learned depth for elevated samples.
            assert np.allclose(old[[0,5]],d.models[cam][[0,5]])
            turn = axes.T@v.axes
            xy[~floor] = (xy[~floor]-eye)@turn+v.eye
            tangents[~floor] = tangents[~floor]@turn
        if any(d.road_models[cam]!=old):
            raise ValueError('Unexpected reference camera model')
        if not np.allclose(inverse[cam],np.eye(3)) and floor.any():
            plane = rot[:2,:2]
            x = (xy[floor,:2]-origin)@plane
            h = inverse[cam]
            q = x@h[:,:2].T+h[:,2]
            valid = q[:,2]>.02
            fi = np.flatnonzero(floor)
            xy[fi[valid],:2] = (q[valid,:2]/q[valid,2:])@plane.T+origin
            idx = fi[valid]
            jac = (h[:2,:2]-(q[valid,:2]/q[valid,2:])[:,:,None]*h[2,:2])/q[valid,2,None,None]
            tangents[idx,:,:2] = (tangents[idx,:,:2]@plane)@jac.transpose(0,2,1)@plane.T
            chunk['rgba'][fi[~valid],3] = 0
        chunk['xyz'] = xy
        chunk['axes'] = tangents.reshape(-1,6)
        report.append(dict(seq=s,camera=cam,count=count,moved=int((np.linalg.norm(xy-before,axis=1)>1e-4).sum())))
    assert start==len(pts) and len(groups)==240 and np.isfinite(pts['xyz']).all() and np.isfinite(pts['axes']).all()
    assert np.array_equal(route[::9,3],np.cumsum([g['new'] for g in groups])[5::6])
    write_script('full_scene_no_sky.js','window.roadScene',dict(route=[[*r[:3],int(r[3])] for r in route],
        packed=base64.b64encode(gzip.compress(pts.tobytes(),compresslevel=2,mtime=0)).decode()),DEST)
    (DEST/'calibration_run.json').write_text(json.dumps(dict(
        profile_sha256=hashlib.sha256(PROFILE_PATH.read_bytes()).hexdigest(),
        rig_sha256=hashlib.sha256(RIG_PATH.read_bytes()).hexdigest(),groups=report),indent=2))
    print('Reprojected scene',len(pts),'moved',sum(r['moved'] for r in report),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['scene','photos','seams','playback'])
    part=parser.parse_args().part
    DEST.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    if part=='playback':
        transform=np.linalg.inv(road_transforms()['left_pillar'])
        def corrected(path):
            q=path@transform[:,:2].T+transform[:,2]
            return q[:,:2]/q[:,2:]
        export_playback(DEST, corrected)
    elif part=='seams':
        export_viewer(DEST)
    else:
        drive=source_drive(legacy_ground=part=='scene')
        try:
            if part=='scene':
                scene(drive)
            else:
                export_tiles(drive, drive.ids[::drive.step], RefinedTexture(drive,{}), DEST)
                export_viewer(DEST)
        finally:
            drive.close()
