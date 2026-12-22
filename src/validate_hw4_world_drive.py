"""Evaluate a disjoint interval without loading a reconstructed viewer scene.

The directory contains six MP4 files indexed by the public camera_frames and
telemetry tables. The first exposure must follow calibration of the clocks.
The generated evidence contains private observations. Keep it local.
"""
import argparse
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import cv2
import duckdb
import numpy as np

from audit_hw4_world import audit
from export_hw4_aligned import Segmenter, generate, encode, save
from export_hw4_display import forward
from export_hw4_joint import replay
from export_hw4_path import run_forward
from hw4_camera_clock import CAMERAS, measure, estimate, verify, offsets, fingerprint
from hw4_detection_audit import SHA
from hw4_fixed_calibration import RIG_PATH
from hw4_frame_tracking import Reader
from hw4_live_vehicles import Replay
from hw4_traffic_masks import CAMS as VIEWER_ORDER


def schedule(start, frames):
    if frames < 1 or start < 0:
        raise ValueError('invalid interval')
    return [start + k*36//30 for k in range(frames)]


def open_streams(folder, clip, streams, order=CAMERAS):
    table = Path(__file__).resolve().parent / 'tesla_hw4/data/camera_frames.parquet'
    with duckdb.connect() as db:
        rows = db.execute("""
            SELECT camera, frame_seq_no, frame_index
            FROM read_parquet(?) WHERE clip_id = ? ORDER BY camera, frame_seq_no
        """, [str(table), clip]).fetchall()
    for name in order:
        mapping = {t: i for cam, t, i in rows if cam == name}
        if not mapping or list(mapping.values()) != list(range(len(mapping))):
            raise ValueError(f'missing or inconsistent camera table for {name}')
        stream = streams[name] = Reader(name, mapping, folder=folder)
        if (not stream.cap.isOpened() or stream.cap.get(cv2.CAP_PROP_FRAME_COUNT) != len(mapping)
                or abs(stream.cap.get(cv2.CAP_PROP_FPS) - 36) >= .01):
            raise ValueError(f'invalid video or frame rate for {name}')


def get_clock(args, streams, models, rig):
    if args.clock:
        result = json.loads(args.clock.read_text(encoding='utf-8-sig'))
        start, end = result['start'], result['stop']
    else:
        start, end = args.pre_roll
    if not 0 <= start < end <= args.start:
        raise ValueError('estimate camera clocks before the evaluation interval')
    digest = fingerprint(streams, start, end)
    if not args.clock:
        confidence = estimate(measure(streams, models, start, end), blocks=2)
        result = dict(start=start, stop=end, reference='front', hz=36, rig_sha256=rig,
                      capture_sha256=digest, offsets=offsets(confidence),
                      evidence={k: asdict(v) for k, v in confidence.items()})
    lags = verify(result, rig, digest, args.start)
    return result, digest, lags


def check_interval(streams, seq, lags):
    """Allow gaps within a recording, but reject the wrong clip or time range."""
    for name in CAMERAS:
        mapping, lag = streams[name].mapping, lags[name]
        if (not mapping or seq[0] + lag < min(mapping) or seq[-1] + lag > max(mapping)
                or not any(t + lag in mapping for t in seq)):
            raise ValueError(f'{name} does not cover the synchronized interval')
    # exposures() leaves isolated drops unobserved. It never borrows an image.


def observe(args, cache):
    raw = RIG_PATH.read_bytes()
    rig = sha256(raw).hexdigest()
    models = {k: np.array(v, float) for k, v in json.loads(raw)['models'].items()}
    seq = schedule(args.start, args.frames)
    streams = {}
    try:
        # Observation order can affect ties in the earlier tracker. Use the
        # original reader order when reproducing a saved viewer export.
        open_streams(args.folder, args.clip, streams,
                     VIEWER_ORDER if args.viewer_order else CAMERAS)
        clock, digest, lags = get_clock(args, streams, models, rig)
        check_interval(streams, seq, lags)
        config = dict(version=1, capture_sha256=digest, rig=rig, offsets=lags,
                      seq=seq, threshold=.24, weights={k: SHA[k] for k in ('m', 'n')},
                      detectors={c: ('m' if c == 'back' else 'n') for c in CAMERAS})
        tracker = Replay(None, joint_centers=True, link_views=True,
                         local_road_axis=not args.reference_axis, recording=(seq, streams))
        source = dict(track_key='check_' + args.clip, rig_sha256=rig, validation_clip=args.clip)
        with Segmenter(cache, config, args.device) as network:
            _, db = generate(tracker, dict(fps=30), source, models, lags, network,
                             review_only=True, adaptive=True, telemetry_association=True)
    finally:
        for reader in streams.values():
            reader.cap.release()
    fits, egos, _ = run_forward(db, models)
    db['fit'] = dict(frames=fits)
    db['odometry'] = [e.pose(max(0., k/30 - (seq[k]-seq[0])/36)).tolist()
                      for k, e in enumerate(egos)]
    return db, clock

def compare(db, cache, prefixes):
    """Recompute association and all motion estimates at each causal cutoff."""
    n = len(db['seq'])
    if any(p < 1 or p >= n for p in prefixes):
        raise ValueError('invalid prefix length')
    result = None
    for size in [n, *prefixes]:
        packet = dict(db)
        for key in ('seq', 'images', 'stamps', 'frames', 'odometry'):
            packet[key] = db[key][:size]
        packet['hold'] = dict(db['hold'], decisions=db['hold']['decisions'][:size])
        packet['fit'] = dict(frames=db['fit']['frames'][:size])
        previous, *_ = forward(packet, packet['images'], size)
        current, _ = replay(packet, dict(frames=previous), cache, size)
        if result is None:
            result = current
            continue
        for key in ('seq', 'frames', 'beforeWorld', 'beforeIMM', 'beforeHeading', 'imm', 'links', 'assigned'):
            if current[key] != result[key][:size]:
                raise ValueError(f'changed {key} at prefix {size}')
        if any(result['bodies'][k] != v for k, v in current['bodies'].items()):
            raise ValueError(f'changed body at prefix {size}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', required=True, help='recording ID in both Parquet tables')
    p.add_argument('--folder', type=Path, required=True, help='directory of the six camera videos')
    p.add_argument('--start', type=int, required=True, help='first front frame_seq_no')
    p.add_argument('--frames', type=int, default=600, help='number of 30 Hz outputs')
    p.add_argument('--out', type=Path, required=True, help='new local output directory')
    p.add_argument('--cache', type=Path, help='reuse an existing aligned mask cache')
    timing = p.add_mutually_exclusive_group(required=True)
    timing.add_argument('--pre-roll', type=int, nargs=2, metavar=('START', 'STOP'))
    timing.add_argument('--clock', type=Path, help='verified clock JSON for this recording')
    p.add_argument('--reference-axis', action='store_true', help='test the original fixed road prior')
    p.add_argument('--viewer-order', action='store_true',
                   help='match the earlier viewer camera iteration order')
    p.add_argument('--prefix', type=int, nargs='*', default=[])
    p.add_argument('--device', type=int, default=0)
    args = p.parse_args()
    if args.cache and not args.cache.is_file():
        p.error('the supplied cache must exist')
    if not args.folder.is_dir() or args.out.exists():
        p.error('supply an existing video folder and an unused output directory')
    if any(x <= 0 or x >= args.frames for x in args.prefix):
        p.error('prefix lengths must be shorter than the interval')
    cv2.setNumThreads(2)
    args.out.mkdir(parents=True)
    cache = args.cache or args.out / 'masks.jsonl.gz'
    db, clock = observe(args, cache)
    save(args.out / 'clock.json', encode(clock))
    evidence = args.out / 'evidence.json.gz'
    save(evidence, encode(db), compress=True)
    db = json.loads(gzip.decompress(evidence.read_bytes()))
    data = compare(db, cache, args.prefix)
    result = audit(db, data)
    result.update(camera_order=list(VIEWER_ORDER if args.viewer_order else CAMERAS),
                  clip=args.clip, first=db['seq'][0], last=db['seq'][-1],
                  road_axis=db.get('road_axis', 'reference'), prefixes=args.prefix,
                  rig=db['rig'], capture=db['capture'], offsets=db['offsets'],
                  missing_exposures={c: sum(row[c] is None for row in db['stamps'])
                                     for c in CAMERAS})
    save(args.out / 'tracks.json.gz', encode(data), compress=True)
    save(args.out / 'summary.json', json.dumps(result, allow_nan=False, indent=2))
    print(f"Checked {result['frames']} frames, {result['rows']} paired records")


if __name__ == '__main__':
    main()
