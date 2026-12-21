"""Build the local, matched A/B viewer layer from two forward-only records.

Run export_hw4_aligned.py with --adaptive --telemetry-association first.
Neither labels nor future rows are available to CausalMotion.step. This
offline driver also measures the completed sequences, separately.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_hw4_path import evaluate, stamp_poses
from export_hw4_aligned import encode, save
from hw4_causal_motion import CausalMotion
from hw4_ego_dynamics import EgoClock
from hw4_fixed_calibration import RIG_PATH
from hw4_vehicle_appearance import surface_projection
from hw4_vehicle_motion import rot


def matched_inputs(db, doc, digest):
    """Refuse stale camera, clock, body and exposure combinations."""
    if not all(
        data.get('telemetry_pose') is True
        and data.get('origin') == 'first-exposure'
        and data.get('schema') == 2
        and data.get('rig') == digest
        and data.get('hz') == 36
        and data.get('fps') == 30
        for data in (db, doc)
    ):
        raise ValueError('Re-export both files with the active rig and --telemetry-association.')
    for key in ('source', 'capture', 'timing', 'seq', 'offsets', 'stamps', 'bodies', 'detectors'):
        if db[key] != doc[key]:
            raise ValueError(f'input mismatch at {key}')
    layer = doc['adaptive']
    if layer['frames'] != db['frames'] or any(
        layer[k] != db['hold'][k] for k in ('minimum', 'decisions')
    ):
        raise ValueError('paired motion inputs are different')
    n = len(db['seq'])
    if not n or any(
        len(a) != n
        for a in (
            db['frames'],
            db['images'],
            db['stamps'],
            doc['surfaces'],
            doc['frames'],
            layer['corrections'],
            layer['decisions'],
        )
    ):
        raise ValueError('different exposure counts')
    for k, seq in enumerate(db['seq']):
        if seq != db['seq'][0] + k * db['hz'] // db['fps']:
            raise ValueError(f'unexpected exposure at index {k}')
        for cam, offset in db['offsets'].items():
            if db['stamps'][k][cam] not in (None, seq + offset):
                raise ValueError(f'unmatched camera timestamp at {k}/{cam}')


def run_forward(db, models, stop=None):
    """Replay only the supplied prefix. Count estimation time separately."""
    seq = db['seq'][:stop]
    sensor = EgoClock.recording(seq, clip=db.get('validation_clip', 'clip_00'))
    motion = CausalMotion(models, db['hz'])
    poses, results, timings = [], [], []
    for k, s in enumerate(seq):
        ego = sensor.advance(s)
        poses.append(ego)
        delay = max(0.0, k / db['fps'] - (s - seq[0]) / db['hz'])
        start = perf_counter()
        updated = motion.step(ego, delay, db['frames'][k], db['images'][k], db['bodies'])
        timings.append((perf_counter() - start) * 1000.0)
        results.append(updated)
    return results, poses, timings


def project_pair(db, doc, outputs, models):
    """Share the texture bytes. Reproject them at each actual observation.

    A missed observation has no patch. The viewer may reuse the most recent
    valid texture of that same body during an allowed prediction.
    """
    lenses = {(float(m[0]), float(m[5])): m for m in models.values()}
    if len(lenses) != len(models):
        raise ValueError('camera intrinsics do not uniquely identify patch sources')
    base = doc['adaptive']
    surfaces, updates = [], []
    for k, (before, after) in enumerate(zip(db['frames'], outputs, strict=True)):
        texture, changes = [], {}
        old = doc['frames'][k]
        if len(doc['surfaces'][k]) != len(old):
            raise ValueError('invalid texture count')
        for j, (a, b) in enumerate(zip(before, after, strict=True)):
            if a[:2] != b[:2] or a[12] != b[12] or a[14:] != b[14:]:
                raise ValueError('tracks or visibility changed')
            if a[12]:
                texture.append(None)
                continue
            if j >= len(old) or old[j][12] or old[j][:2] != a[:2]:
                raise ValueError('measurement lost its source texture')
            patch = doc['surfaces'][k][j]
            delta = base['corrections'][k]
            if str(j) in delta:
                correction = delta[str(j)]
                patch = {**(patch or {}), **correction} if correction else None
            texture.append(patch)
            if patch and a[5:8] != b[5:8]:
                left_px, t, w, h = patch['rect']
                size = db['bodies'][f'{b[0]}/{b[1]}']['size']
                geometry = surface_projection(
                    np.array([left_px, t, left_px + w, t + h]),
                    lenses[tuple(patch['lens'])],
                    np.asarray(b[5:7]),
                    rot(b[7]).T,
                    size,
                )
                if geometry is None:
                    raise ValueError('adjustment behind camera')
                changes[j] = geometry
        surfaces.append(texture)
        updates.append(changes)
    out = {
        key: v for key, v in doc.items() if key not in ('adaptive', 'stationary', 'frames', 'surfaces')
    }
    out.update(
        surfaces=surfaces,
        frames=db['frames'],
        hold=db['hold'],
        fit=dict(frames=outputs, corrections=updates),
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('audit', 'report'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--source', type=Path, help='Local texture source for a viewer export.')
    parser.add_argument(
        '--output',
        type=Path,
        help='Destination viewer layer. Omit both viewer paths for a report only.',
    )
    parser.add_argument('--labels', type=Path, help='Optional local review groups for scoring only.')
    parser.add_argument('--prefix', nargs='*', type=int, default=[])
    args = parser.parse_args()
    if bool(args.source) != bool(args.output):
        parser.error('specify --source and --output together')
    paths = [p.resolve() for p in vars(args).values() if isinstance(p, Path)]
    if len(set(paths)) != len(paths):
        parser.error('input and output paths must be distinct')
    db = json.loads(gzip.decompress(args.audit.read_bytes()))
    rig = RIG_PATH.read_bytes()
    digest = hashlib.sha256(rig).hexdigest()
    if (
        db.get('rig') != digest
        or not db.get('telemetry_pose')
        or db.get('control')
        or db.get('origin') != 'first-exposure'
        or 'hold' not in db
    ):
        parser.error('use the active rig and a telemetry-association adaptive audit')
    if args.source:
        src = args.source.read_text(encoding='ascii').strip()
        if not src.startswith('window.hw4AlignedVehicles='):
            parser.error('expected the corresponding aligned viewer data')
        doc = json.loads(src.split('=', 1)[1].rstrip(';'))
        matched_inputs(db, doc, digest)
    models = {cam: np.asarray(v) for cam, v in json.loads(rig)['models'].items()}
    output, poses, times = run_forward(db, models)
    for stop in args.prefix:
        if not 0 < stop < len(output) or run_forward(db, models, stop)[0] != output[:stop]:
            raise ValueError(f'prefix verification failed at {stop}')
    labels = json.loads(args.labels.read_text(encoding='utf8')) if args.labels else {}
    metrics = evaluate(db, output, poses, models, labels)
    metrics.update(
        prefixes=args.prefix,
        input_frames=len(output),
        rig=db['rig'],
        source=db['source'],
        capture=db['capture'],
        motion_only_ms=np.percentile(times, [50, 95, 99]).round(4).tolist(),
    )
    if metrics['overlap']['new']:
        raise ValueError('new vehicle overlaps')
    if args.output:
        dataset = project_pair(db, doc, output, models)
        dataset['odometry'] = [np.round(pose, 8).tolist() for pose in stamp_poses(db, poses)]
        payload = 'window.hw4MotionFit=' + encode(dataset) + ';'
        metrics['payload_sha256'] = hashlib.sha256(payload.encode('ascii')).hexdigest()
        save(args.output, payload)
    save(args.report, encode(metrics))
    print(encode({k: metrics[k] for k in ('input_frames', 'motion_only_ms', 'overlap', 'prefixes')}))


if __name__ == '__main__':
    main()
