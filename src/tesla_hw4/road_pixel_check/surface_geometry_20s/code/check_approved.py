"""Check the local release assets and optionally measure cross-camera road colour."""
import sys
import json
import base64
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import hw4_approved_road as road

GPU = ROOT/'tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view'
FIT = GPU/'fixed_calibration/joint_fit'
CUT = FIT/'manual_road'

def assigned(p):
    return json.loads(p.read_text('utf8').split('=', 1)[1].strip().rstrip(';'))

def check_photos():
    target = GPU/'fixed_calibration/approved_priority'
    policy = assigned(target/'policy.js')
    assert policy['calibration']==road.IDENTITY and policy['cell_m']==.04 and policy['locked']>0
    assert policy['trajectory']==road.CONFIG['inputs']['trajectory.csv']
    assert policy['keys']==list(range(372,1091,18))
    assert set(policy['cameras'])==set(road.CAMERAS)
    assert all(s['new']>0 for s in policy['cameras'].values())
    versions = {}
    for i,_ in enumerate(policy['keys']):
        m = assigned(target/f'map_{i:02d}.js')
        textures = assigned(target/f'tiles_{i:02d}.js')
        assert m['cell']==.04 and m['tile']==256
        assert all(raw.startswith('iVBORw0KGgo') for raw in textures.values())
        versions.update({name:i for name in textures})
        assert versions == m['tiles']
    delta = assigned(target/'world_road_delta.js')
    assert len(delta['frames'])==len(policy['keys'])
    front=GPU/'fixed_calibration/approved_front_road'
    info=json.loads((front/'index.js').read_text('ascii').split('=',1)[1].split(';')[0])
    assert info['calibration']==road.IDENTITY and len(info['frames'])==600
    for i in range(0,600,info['pageFrames']):
        assert (front/f"{i//info['pageFrames']}.js").is_file()
    for file in ['near_lane_photos','right_road_photos','right_lane_height']:
        asset=assigned(target/(file+'.js'))
        assert asset['sha256']==road.IDENTITY and asset['heightReference']=='observed_surface'
        if 'frames' in asset:
            assert (asset['frames'],asset['first'],asset['last'])==(600,372,1090)
    assert (target/'owned_mark/patches.js').read_text('ascii').startswith('window.approvedOwnedMarks=')
    print('Verified', len(versions), 'world tiles,', policy['locked'], 'locked cells,',
          sum(bool(r) for r in info['frames']), 'front markings')

def check_scene():
    patch = assigned(FIT/'final_ground.js')
    stats = json.loads((FIT/'final_ground.json').read_text('utf8'))
    for k in ('count','stride','n','calibration','scene_sha256','background_unchanged'):
        assert stats[k] == patch[k], k
    assert patch['calibration'] == road.IDENTITY
    assert patch['scene_sha256'] == hashlib.sha256((FIT/'scene.js').read_bytes()).hexdigest()
    payload = base64.b64decode(patch['packed'], validate=True)
    assert len(payload) == 28*patch['n'] and patch['stride'] == 28
    idx = np.frombuffer(payload, dtype='<u4')[::7]
    assert len(np.unique(idx)) == patch['n']
    assert idx.min() >= stats['background_unchanged'] and idx.max() < patch['count']
    assert np.isfinite(np.frombuffer(payload, dtype='<f4').reshape(-1,7)[:,1:4]).all()
    assert np.isfinite(np.frombuffer(payload, dtype='<f2').reshape(-1,14)[:,8:14]).all()
    assert sum(x['updated'] for x in stats['by_camera'].values()) == patch['n']
    print('GS records verified', len(idx), '/', stats['count'])

def check_config():
    cfg = assigned(GPU/'approved_road.js')
    assert cfg == road.browser_config()
    manual = assigned(CUT/'projection.js')
    ref = assigned(CUT/'near.js')
    assert manual['inputs'] == ref['inputs'] == cfg['inputs']
    assert ref['base'] == cfg['adjustments']['right_repeater']
    approved = {**manual['params'], **assigned(CUT/'repeater.js')['profiles']['first']}
    assert approved == {k:v for k,v in cfg['adjustments'].items() if v}
    assert ref['parameters'] == [cfg['right_repeater_inverse_m'][n] for n in ('shift','inner','outer')]
    assert [c['name'] for c in manual['camera']] == ['front','right_pillar','left_pillar','left_repeater','right_repeater','back']
    np.testing.assert_allclose(manual['projection'], road.G, atol=1e-9)
    clock = cfg['clock']
    seq = [f['seq'] for f in manual['frame']]
    assert len(seq) == clock['frames'] and np.all(np.diff(seq) > 0)
    assert (seq[0],seq[-1]) == (clock['first_seq'],clock['last_seq'])
    xy = np.random.default_rng(71).uniform([-10,-4],[10,25],size=(10000,2))
    for cam in cfg['adjustments']:
        p = road.camera_from_ground(cam, xy)
        np.testing.assert_allclose(road.ground_from_camera(cam,p),xy,atol=1e-8,rtol=0)
    print('Profile verified',road.IDENTITY)
    return len(seq)

def check_crops(count, measure):
    # Estimate colour cast from neutral asphalt. Identical correction at every
    # tick, with no geometric shifts or changes to the source diagnostic view.
    if measure:
        import cv2
    readings = []
    with (CUT/'camera_crops.js').open('r', encoding='ascii') as f:
        header = next(f)
        assert json.loads(header.split('source:')[1].split(',frames:')[0]) == road.CONFIG['inputs']
        for k in range(count):
            data = base64.b64decode(json.loads(next(f).strip().rstrip(',')),validate=True)
            assert data[:4] == b'RIFF' and data[8:12] == b'WEBP'
            if not measure or k%10:
                continue
            atlas = cv2.imdecode(np.frombuffer(data,np.uint8),-1)
            assert atlas.shape == (544,1920,4)
            row = []
            for j in range(6):
                top,left = j//3*272,j%3*640
                a = atlas[top:top+272,left:left+640]
                v = a[166:247,75:564] if j!=5 else a[101:157,155:460]
                x = v[v[:,:,3]>240,:3].astype(float)[:,::-1]
                x = x[(x.mean(axis=1)>65)&(x.mean(axis=1)<195)&(np.ptp(x,axis=1)<34)]
                row.append(np.median(x,axis=0) if len(x)>=500 else [np.nan]*3)
            readings.append(row)
        assert next(f).strip() == ']};'
    target = FIT/'road_balance.js'
    if measure:
        a = np.array(readings)
        offsets = np.clip(np.nanmedian(a[:,:1]-a,axis=0),-20.,20.)
        values = dict(profile=road.IDENTITY,delta=offsets.tolist())
        target.write_text('window.hw4RoadBalance='+json.dumps(values,allow_nan=False)+';\n',encoding='ascii')
    result = assigned(target)
    assert result['profile']==road.IDENTITY and np.array(result['delta']).shape==(6,3)
    print('Verified',count,'source frames with 6 camera crops each')

if __name__ == '__main__':
    count = check_config()
    check_scene()
    check_photos()
    check_crops(count,'--measure' in sys.argv)
