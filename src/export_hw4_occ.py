"""Run the independent HW4 occupancy branch, retaining all 16 height layers.

Use either the original six streams with their pre-roll clock report, or the
same decoded BGR packet cache with SHA-256 for each camera group. No object
positions, 2D detections or future frames enter this computation.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from hw4_camera_clock import CAMERAS, fingerprint, verify
from hw4_fixed_calibration import RIG_PATH
from hw4_occ_rig import PackedRunner, Rig, Runner


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def cached(path, record):
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if data.shape != (len(record['seq']), 6, 416, 640, 3) or data.dtype != np.uint8:
        raise ValueError('wrong camera layout')
    for k, expected in enumerate(record['digests']):
        frames = data[k]
        if hashlib.sha256(frames).hexdigest() != expected:
            raise ValueError(f'incorrect camera group {k}')
        yield frames


def decoded(streams, record, checksums=None, workers=1):
    """Only parallelize views within one exposure. Each reader has one task."""
    def view(request):
        name, stamp = request
        reader = streams[name]
        if stamp not in reader.mapping:
            return np.zeros((416, 640, 3), np.uint8)
        return reader.read(stamp)

    if not 1 <= workers <= len(CAMERAS):
        raise ValueError('invalid number of camera workers')
    with (ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        ordered = pool.map if pool is not None else map
        for seq in record['seq']:
            requests = [(name, seq + record['offsets'][name]) for name in CAMERAS]
            images = np.stack(list(ordered(view, requests)))
            if checksums is not None:
                checksums.append(hashlib.sha256(images).hexdigest())
            yield images


def validate(record):
    if record['rig'] != digest(RIG_PATH) or tuple(record['order']) != tuple(CAMERAS):
        raise ValueError('calibration or camera order mismatch')
    seq = record['seq']
    if not seq or any(b <= a for a, b in zip(seq, seq[1:])):
        raise ValueError('exposure stamps must be increasing')
    if 'digests' in record and len(record['digests']) != len(seq):
        raise ValueError('missing camera group hashes')


def forward(runner, rig, camera_groups, ticks, *, keep_depth=False, motion=None):
    """Yield each prediction before asking for another camera group."""
    for k in range(ticks):
        start = perf_counter()
        images = next(camera_groups)
        loaded = perf_counter()
        missing = ~np.any(images, axis=(1, 2, 3))
        if isinstance(runner, PackedRunner):
            pixels = rig.rectify(images)
            norm = perf_counter()
            labels, vehicle, empty = runner.predict(pixels, ~missing)
            times = [start, loaded, norm, perf_counter()]
        else:
            x = rig.normalize(images)
            norm = perf_counter()
            depth, features = runner.encode(x)
            encoded = perf_counter()
            if np.any(missing):
                depth[missing] = 0.0
            pooled = rig.pool(depth, features)
            lifted = perf_counter()
            labels, vehicle, empty = runner.decode(pooled)
            times = [start, loaded, norm, encoded, lifted, perf_counter()]
        if (not np.isfinite(vehicle).all() or not np.isfinite(empty).all() or
                labels.min() < 0 or labels.max() >= 18):
            raise ValueError('invalid network output')
        packet = dict(
            labels=labels.astype(np.uint8), vehicle=vehicle.astype(np.float16),
            empty=empty.astype(np.float16), active=~missing,
            ms=np.diff(times) * 1000,
        )
        if keep_depth:
            packet['depth'] = depth.astype(np.float16)
        if motion is not None:
            begin = perf_counter()
            motion(k, images, packet)
            packet['motion_ms'] = np.float64(1000 * (perf_counter() - begin))
        packet['tick_ms'] = np.float64(1000 * (perf_counter() - start))
        yield packet


def pack_flow(result):
    data = np.dstack((result.velocity, result.confidence))
    if not np.isfinite(data).all() or np.max(np.abs(data[:, :, :2])) > 55.:
        raise ValueError('invalid occupancy flow')
    return data.astype(np.float16)


def observe_motion(models, rig, seq, executor=None):
    from hw4_ego_dynamics import EgoClock
    from hw4_occ_motion import OccupancyMotion

    clock = EgoClock.recording(seq)
    solver = OccupancyMotion(models, rig.coverage, executor=executor)

    def observe(k, images, packet):
        pose = clock.advance(seq[k]).pose()
        _, raw, checked = solver.step(seq[k], pose, images, packet['active'],
                                      packet['labels'], packet['vehicle'])
        packet['pose'] = np.asarray(pose)
        packet['grid_flow'] = pack_flow(raw)
        packet['flow'] = pack_flow(checked)

    return observe


def save(args, record, groups, decoded_hashes=None):
    validate(record)
    clock = record['seq']
    count = args.limit or len(clock)
    if not 1 <= count <= len(clock):
        raise ValueError('invalid benchmark length')
    models = json.loads(RIG_PATH.read_text(encoding='utf-8'))['models']
    rig = Rig(models, args.profile)
    if args.packed:
        runner = PackedRunner(args.packed, args.device, rig)
        networks = [digest(args.packed)]
        stages = ['packed']
        record = dict(record, precision=runner.precision, pooling=rig.signature())
    else:
        runner = Runner(args.networks, args.device, args.batch)
        networks = [digest(args.networks / f'{x}.onnx')
                    for x in (f'images-{args.batch}', 'occupancy')]
        stages = ['image', 'lift', 'volume']
    args.folder.mkdir(parents=True, exist_ok=False)
    arrays = {}
    record = dict(record, seq=clock[:count], profile=args.profile, batch=args.batch,
                  device=args.device, models=networks, parallel_motion=args.parallel_motion)
    if 'digests' in record:
        record['digests'] = record['digests'][:count]
    np.save(args.folder / 'coverage.npy', rig.coverage)
    with (ThreadPoolExecutor(max_workers=1) if args.parallel_motion else nullcontext()) as jobs:
        motion = observe_motion(models, rig, record['seq'], jobs) if args.flow else None
        stream = forward(runner, rig, groups, count, keep_depth=args.depth, motion=motion)
        for k, packet in enumerate(stream):
            for key, value in packet.items():
                if key not in arrays:
                    arrays[key] = np.lib.format.open_memmap(
                        args.folder / (key + '.npy'), mode='w+', dtype=value.dtype,
                        shape=(count, *value.shape))
                arrays[key][k] = value
            if k % 100 == 0:
                print(k, round(float(packet['ms'].sum()), 1), flush=True)
    for array in arrays.values():
        array.flush()
    first = min(10, count - 1)
    if decoded_hashes is not None:
        if len(decoded_hashes) != count:
            raise ValueError('missing decoded image hashes')
        record['digests'] = decoded_hashes
    ms = np.asarray(arrays['ms'])[first:]
    timing = np.column_stack((ms, ms[:, 1:].sum(1), ms.sum(1)))
    record['timings'] = ['load', 'rectify', *stages, 'net_total', 'total']
    if args.flow:
        timing = np.column_stack((timing, arrays['motion_ms'][first:]))
        record['timings'].append('motion')
    timing = np.column_stack((timing, arrays['tick_ms'][first:]))
    record['timings'].append('tick')
    record['p50_p95_ms'] = np.round(np.percentile(timing, [50, 95], axis=0), 2).tolist()
    (args.folder / 'record.json').write_text(json.dumps(record), encoding='ascii')
    print(args.profile, record['p50_p95_ms'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    backend = p.add_mutually_exclusive_group(required=True)
    backend.add_argument('--networks', type=Path)
    backend.add_argument('--packed', type=Path, help='single calibrated graph, six cameras')
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--clock', type=Path)
    p.add_argument('--readers', type=int, default=1, choices=range(1, 7),
                   help='concurrent cameras within a single --clock exposure')
    p.add_argument('--start', type=int, help='first reference-camera index when decoding a new window')
    p.add_argument('--packets', type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--batch', type=int, default=6)
    p.add_argument('--device', type=int, help='DirectML adapter. Without this option use CPU.')
    p.add_argument('--profile', choices=['native', 'matched', 'wide', 'scaled', 'mixed'], default='matched')
    p.add_argument('--limit', type=int)
    p.add_argument('--depth', action='store_true')
    p.add_argument('--flow', action='store_true', help='use readings through this exposure to check grid motion')
    p.add_argument('--parallel-motion', action='store_true',
                   help='check the same exposure in image and grid space concurrently')
    args = p.parse_args()
    if args.parallel_motion and not args.flow:
        p.error('--parallel-motion requires --flow')
    if args.packed and (args.depth or args.batch != 6):
        p.error('--packed needs all six images and cannot export intermediate depth')
    cv2.setNumThreads(2)
    if (args.start is not None or args.readers != 1) and not args.clock:
        p.error('--start and --readers are only valid with --clock')
    if args.packets is not None and args.manifest is not None and args.clock is None:
        record = json.loads(args.manifest.read_text(encoding='ascii'))
        return save(args, record, cached(args.packets, record))
    if args.clock is None or args.packets or args.manifest:
        p.error('use --clock, or --packets with --manifest')
    from hw4_live_vehicles import VIEW
    from hw4_traffic_masks import camera_readers
    report = json.loads(args.clock.read_text(encoding='utf-8'))
    seq = json.loads((VIEW / 'playback_30.js').read_text().split('=', 1)[1].strip().rstrip(';'))['sourceSeq']
    if args.start is not None:
        seq = [args.start + s - seq[0] for s in seq]
    rig = digest(RIG_PATH)
    streams = camera_readers()
    try:
        capture = fingerprint(streams, report['start'], report['stop'])
        offsets = verify(report, rig, capture, seq[0])
        record = dict(rig=rig, offsets=offsets, seq=seq, order=CAMERAS, readers=args.readers)
        checksums = []
        with closing(decoded(streams, record, checksums, args.readers)) as groups:
            save(args, record, groups, checksums)
    finally:
        for reader in streams.values():
            reader.cap.release()


if __name__ == '__main__':
    main()
