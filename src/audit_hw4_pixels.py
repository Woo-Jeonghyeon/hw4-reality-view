"""Image displacement check independent of the tracker's motion update.

Use only detections linked to a measured pose in the same camera at both
endpoints. Compare the projected centre displacement of a rigid prism with
the median displacement of interior features. Features on a visible side
can move differently from the 3D centre. This is a consistency test.
"""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from audit_hw4_path import summary
from export_hw4_aligned import Segmenter, encode, exposures, save
from hw4_camera_clock import CAMERAS
from hw4_fixed_calibration import RIG_PATH
from hw4_frame_tracking import project
from hw4_traffic_masks import camera_readers


def tracking_region(item, mask):
    left, top, right, bottom = map(int, item['box'])
    left, top, right, bottom = max(0, left), max(0, top), min(639, right), min(415, bottom)
    if right - left < 13 or bottom - top < 9:
        return
    seg = np.zeros((bottom - top + 1, right - left + 1), np.uint8)
    if mask is not None and len(mask) >= 3:
        cv2.fillPoly(seg, [np.int32(mask) - np.int32([left, top])], 255)
        seg = cv2.erode(seg, np.ones((3, 3), np.uint8))
    else:
        seg[:] = 255
    w, h = right - left, bottom - top
    seg[: max(1, h // 9), :] = 0
    seg[-max(1, h // 8) :, :] = 0
    seg[:, : max(1, w // 9)] = 0
    seg[:, -max(1, w // 9) :] = 0
    return (left, top, right, bottom), seg


def regions(gray, items, masks, active):
    by_box = {tuple(mask['box']): mask for mask in masks}
    groups = {}
    for item in items:
        identity = item['track_id']
        box = item['box']
        if identity not in active or min(*box[:2], 640 - box[2], 416 - box[3]) < 3:
            continue
        detection = by_box.get(tuple(box))
        if detection is None or len(detection['poly']) < 3:
            continue
        roi = tracking_region(item, detection['poly'])
        if roi is None:
            continue
        (left, top, right, bottom), mask = roi
        crop = gray[top : bottom + 1, left : right + 1]
        corners = cv2.goodFeaturesToTrack(crop, 28, 0.015, 3, mask=mask, blockSize=3)
        if corners is None or len(corners) < 4:
            continue
        key = (identity, active[identity], item['id'])
        origin = np.array([left, top])
        groups[key] = (
            origin,
            np.asarray([right - left, bottom - top]),
            mask,
            corners[:, 0] + origin.astype(np.float32),
        )
    return groups


def displacements(previous, current, gap):
    """Warm-start KLT from measured boxes. Reject inconsistent return flow."""
    a, old = previous
    b, new = current
    xy = []
    parts = []
    initial = []
    for key in sorted(old.keys() & new.keys()):
        p0, s0, _, points = old[key]
        p1, s1, mask, _ = new[key]
        start = len(xy)
        xy.extend(points)
        initial.extend((points - p0) / s0 * s1 + p1)
        parts.append((key, slice(start, len(xy)), p1, mask))
    if not xy:
        return
    x = np.float32(xy)
    kw = dict(winSize=(13, 13), maxLevel=2, criteria=(3, 16, 0.025), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    y, ok, err = cv2.calcOpticalFlowPyrLK(a, b, x, np.float32(initial), **kw)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, y, x.copy(), **kw)
    usable = (
        (ok[:, 0] == 1)
        & (err[:, 0] < 19)
        & (rev[:, 0] == 1)
        & (np.linalg.norm(back - x, axis=1) < 0.85)
    )
    for key, indices, start, mask in parts:
        uv = np.int32(np.rint(y[indices] - start))
        h, w = mask.shape
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        inside &= usable[indices] & (mask[uv[:, 1].clip(0, h - 1), uv[:, 0].clip(0, w - 1)] > 0)
        if inside.sum() < 4:
            continue
        motion = (y[indices] - x[indices])[inside]
        median = np.median(motion, axis=0)
        if np.median(np.linalg.norm(motion - median, axis=1)) <= 1.5 + gap * 0.4:
            yield key[:2], median


def estimate(db, output, read, detector, models, labels):
    if db['fps'] != 30 or len(db['frames']) != len(output):
        raise ValueError('unexpected timeline')
    group_names = defaultdict(list)
    for name, ids in labels.items():
        for uid in ids:
            group_names[tuple(uid)].append(name)
    streams = defaultdict(dict)
    records = {}
    scores = defaultdict(lambda: defaultdict(list))
    for k, s in enumerate(db['seq']):
        images, sources = read(k, s)
        if sources != db['stamps'][k]:
            raise ValueError('exposure mismatch')
        masks = detector.masks(s, sources, images)
        active = {}
        records[k] = {}
        for before, after in zip(db['frames'][k], output[k], strict=True):
            if before[:2] != after[:2] or before[12] != after[12]:
                raise ValueError('identity or visibility mismatch')
            if before[12]:
                continue
            key = tuple(before[:2])
            active[before[0]] = before[1]
            z = db['bodies']['%d/%d' % key]['size'][2] * 0.5
            records[k][key] = np.array([[*before[5:7], z], [*after[5:7], z]])
        for cam in CAMERAS:
            gray = cv2.cvtColor(images[cam], cv2.COLOR_BGR2GRAY)
            current = gray, regions(gray, db['images'][k][cam], masks[cam], active)
            for gap in (1, 6):
                if k < gap:
                    continue
                old = streams[cam][k - gap]
                for key, flow in displacements(old, current, gap):
                    # Both endpoints are required. No pose interpolation.
                    xyz = np.stack([records[k - gap][key], records[k][key]])
                    pts, z = project(models[cam], xyz)
                    if z.min() < 1.0:
                        continue
                    errors = np.linalg.norm(pts[1] - pts[0] - flow, axis=1)
                    for name in ['all', *group_names[key]]:
                        scores[name][f'{gap}_ticks_px'].append(errors)
            streams[cam][k] = current
            streams[cam].pop(k - 6, None)
        records.pop(k - 6, None)
    if not scores['all'].get('6_ticks_px'):
        raise ValueError('no valid image pairs')
    return {g: {m: summary(v) for m, v in rows.items()} for g, rows in scores.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('audit', 'viewer', 'cache', 'report'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--labels', type=Path, help='Optional local evaluation groups.')
    args = cli.parse_args()
    if args.report.resolve() in [
        item.resolve() for item in (args.cache, args.audit, args.viewer, args.labels) if item
    ]:
        cli.error('report path overlaps an input')
    if not args.cache.is_file():
        cli.error('this audit requires a verified mask cache')
    db = json.loads(gzip.decompress(args.audit.read_bytes()))
    raw = args.viewer.read_text(encoding='ascii').strip()
    if not raw.startswith('window.hw4MotionFit='):
        cli.error('expected the paired local viewer export')
    doc = json.loads(raw.split('=', 1)[1].rstrip(';'))
    if any(
        doc[key] != db[key] for key in ('rig', 'seq', 'frames', 'bodies', 'capture', 'stamps', 'source')
    ):
        cli.error('audit and viewer differ')
    rig = RIG_PATH.read_bytes()
    if hashlib.sha256(rig).hexdigest() != db['rig']:
        cli.error('unexpected calibration')
    models = {cam: np.asarray(m) for cam, m in json.loads(rig)['models'].items()}
    labels = json.loads(args.labels.read_text(encoding='utf8')) if args.labels else {}
    streams = camera_readers()

    def read(_k, s):
        return exposures(streams, s, db['offsets'])

    cv2.setNumThreads(1)
    try:
        with Segmenter(args.cache, db['config'], 0) as detector:
            if not detector.reading:
                raise ValueError('mask cache unavailable')
            result = estimate(db, doc['fit']['frames'], read, detector, models, labels)
    finally:
        for stream in streams.values():
            stream.cap.release()
    save(args.report, encode(result))
    print(encode(result['all']))


if __name__ == '__main__':
    main()
