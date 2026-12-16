"""Accumulate the six registered views on one 4 cm world grid before rendering."""
from pathlib import Path
import json, sys
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT),str(ROOT/'.gs_runtime')]
from hw4_approved_road import IDENTITY, CONFIG
from hw4_front_priority_road import FrontPriority, cv2, DEST, export_tiles, export_viewer, source_drive

def publish(dest):
    """Keep both tile sets available during an identical-pose comparison."""
    policy = json.loads((dest/'policy.json').read_text('utf8'))
    assert policy['calibration']==IDENTITY and len(policy['keys'])==40
    for stem,old,new in [('map','roadMaps','approvedMaps'), ('tiles','roadTiles','approvedTiles'),
                         ('world_road_delta','worldRoadDelta','approvedDelta')]:
        paths=[dest/(stem+'.js')] if stem=='world_road_delta' else [
            dest/f'{stem}_{k:02d}.js' for k in range(len(policy['keys']))]
        for path in paths:
            raw=path.read_bytes()
            if raw.startswith(('window.'+new).encode('ascii')):
                continue
            assert raw.startswith(('window.'+old).encode('ascii')), path
            tmp=path.with_suffix('.pending')
            tmp.write_bytes(raw.replace(('window.'+old).encode('ascii'),('window.'+new).encode('ascii'),1))
            tmp.replace(path)
    (dest/'policy.js').write_text('window.hw4AtlasPolicy='+json.dumps(policy)+';\n',encoding='ascii')

def markings():
    """Find intersection paint from the same registered rays. Keep no stale tracks."""
    from hw4_temporal_road import analyze
    import hw4_owned_mark as marker
    cv2.setNumThreads(1)
    dest = DEST/'approved_priority'
    dest.mkdir(exist_ok=True)
    d = source_drive()
    try:
        tracks = analyze(d)
    finally:
        d.close()
    (dest/'road_tracks.json').write_text(json.dumps(tracks),encoding='ascii')
    marker.OUT=dest
    marker.RESULT=dest/'owned_mark'
    marker.RESULT.mkdir(exist_ok=True)
    marker.SCRATCH=ROOT/'.orbit-review'/'approved_owned_mark'
    try:
        marker.main()
    except RuntimeError as e:
        if str(e)!='No supported marking owner':
            raise
        (marker.RESULT/'patches.js').write_text('window.ownedMarkPatches=[];',encoding='ascii')
    source=(marker.RESULT/'patches.js').read_text(encoding='ascii')
    (marker.RESULT/'patches.js').write_text(source.replace('window.ownedMarkPatches','window.approvedOwnedMarks',1),encoding='ascii')

def build():
    cv2.setNumThreads(2)
    d = source_drive()
    dest = DEST/'approved_priority'
    dest.mkdir(exist_ok=True)
    try:
        keys = d.ids[::d.step]
        assert len(keys)==40 and len(d.cams)==6 and not d.legacy_ground
        print('Generating registered atlas',d.cams,keys[0],keys[-1],flush=True)
        # Leave all metric coordinates fixed. No old local flow or screen shifts.
        texture = FrontPriority(d,{cam:{} for cam in d.cams})
        export_tiles(d,keys,texture,dest)
        stats = dict(calibration=IDENTITY,trajectory=CONFIG['inputs']['trajectory.csv'],
                     keys=list(map(int,keys)),cell_m=.04,locked=int(texture.locked.sum()),
                     cameras=texture.stats)
        print(stats,flush=True)
        assert stats['locked']>0
        export_viewer(dest)
        (dest/'policy.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
        publish(dest)
    finally:
        d.close()

if __name__=='__main__':
    if '--paint' in sys.argv:
        markings()
    elif '--publish' in sys.argv:
        publish(DEST/'approved_priority')
    else:
        build()
