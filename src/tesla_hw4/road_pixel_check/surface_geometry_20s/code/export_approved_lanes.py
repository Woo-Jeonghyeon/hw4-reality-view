"""Build lane photo atlases from original frames with the approved floor lookup.

Run in a fresh process. Only the original height samples and exposure poses
are retained. Every camera-to-ground fit and exposure clock is recomputed.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'OPENCV_FFMPEG_THREADS'):
    os.environ[key] = '1'

import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import time

from clip import CACHE, FIXED, SEQ, cv2, np
from hw4_approved_road import IDENTITY
import lane_sources


def read_asset(path):
    return json.loads(path.read_text(encoding='ascii').split('=', 1)[1].strip().rstrip(';'))


def publish(path, name):
    data = read_asset(path)
    data['sha256'] = IDENTITY
    data['heightReference'] = 'observed_surface'
    if 'frames' in data:
        assert (data['first'], data['last'], data['frames']) == (SEQ[0], SEQ[-1], len(SEQ))
    dest = FIXED / 'approved_priority' / path.name
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix('.part')
    tmp.write_text('window.' + name + '=' + json.dumps(data, separators=(',', ':')) + ';',
                   encoding='ascii')
    tmp.replace(dest)
    print('Published', name, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest(),
          flush=True)


def validate_near(path, source):
    data = read_asset(path)
    w, h, rows, pages = data['shape']
    def unpack(key):
        mat = cv2.imdecode(np.frombuffer(base64.b64decode(data[key]), 'u1'), 1)
        return mat.reshape(rows, pages, w, 3).transpose(1, 0, 2, 3).reshape(-1, 3)
    stamp = unpack('clock')
    # Edge feathering may leave a confirmed texel transparent.
    idx = np.flatnonzero(stamp[:, 1:].max(axis=1))
    assert idx.size and idx[-1] < h*w
    with np.load(source) as records:
        np.testing.assert_array_equal(records['ix'], idx)
        np.testing.assert_array_equal(records['rgb'], unpack('image')[idx])
        np.testing.assert_array_equal(records['opacity'], stamp[idx, 0])
        np.testing.assert_array_equal(records['time'], stamp[idx, 1].astype(int)*256 + stamp[idx, 2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--near-only', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix='approved_lanes_', dir=CACHE) as tmp:
        work = Path(tmp)
        stage = work / 'joint_fit'
        stage.mkdir()
        # Import in dependency order. These modules copy the study path at import.
        lane_sources.STUDY = work
        import lane_lock
        import lane_exposure
        import pack_lane_lock
        pack_lane_lock.FIXED = work
        assert lane_lock.STUDY == pack_lane_lock.STUDY == lane_exposure.STUDY == work
        print('RegisteredFloor', IDENTITY, 'fixed elevation, fresh cache', work.name, flush=True)
        lane_lock.build()
        lane_exposure.level()
        pack_lane_lock.pack()
        near = stage / 'near_lane_photos.js'
        validate_near(near, work / 'levelled.npz')
        publish(near, 'approvedNearLanePhotos')
        print('Near lane elapsed', round(time.monotonic()-start, 2), flush=True)
        if args.near_only:
            return
        import right_build
        import right_pack
        import right_lane_height
        right_pack.FIXED = work
        assert right_build.RDIR == right_pack.RDIR == work / 'right_study'
        assert not (right_pack.RDIR / 'right_bev.npy').exists()
        right_build.export()
        right_lane_height.SOURCE = stage / 'right_road_photos.js'
        right_lane_height.DEST = stage / 'right_lane_height.js'
        right_lane_height.main()
        publish(right_lane_height.DEST, 'approvedRightLaneHeight')
        publish(right_lane_height.SOURCE, 'approvedRightRoadPhotos')
        print('All lanes elapsed', round(time.monotonic()-start, 2), flush=True)


if __name__ == '__main__':
    main()
