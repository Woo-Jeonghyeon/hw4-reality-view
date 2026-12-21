"""Replay a recorded rig with measured image times, one exposure at a time.

Clock calibration uses only pre-roll. Positive source lags may require buffering
a live stream. The result is a saved replay, not an end-to-end latency test.
Camera identities, observation times, segmentation caches and viewer data stay
local. No smoothing pass reads future vehicle measurements.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from hw4_camera_clock import CAMERAS, fingerprint, verify
from hw4_ego_dynamics import DynamicsFilter, EgoClock, paint_groups, relative_output
from hw4_hold import MIN_SUPPORT
from hw4_near_vehicles import NearTracker, features
from hw4_stable_vehicles import BodyLedger, Stabilizer
from hw4_trajectory import Trajectory
from hw4_track_visibility import Visibility
from hw4_vehicle_motion import bundle_images, measure


def encode(obj):
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f'expected a JSON value, got {type(value).__name__}')
    return json.dumps(obj, separators=(',', ':'), allow_nan=False, default=scalar)


def exposures(streams, stamp, offsets):
    """Use native frame indices. Missing exposures never duplicate a prior image."""
    images, sources = {}, {}
    for cam in CAMERAS:
        reader = streams[cam]
        value = stamp + offsets[cam]
        if value not in reader.mapping:
            images[cam] = np.zeros((416, 640, 3), np.uint8)
            sources[cam] = None
        else:
            images[cam] = reader.read(value)
            sources[cam] = value
    return images, sources


def image_hash(images):
    digest = hashlib.sha256()
    for name in CAMERAS:
        digest.update(np.ascontiguousarray(images[name]))
    return digest.hexdigest()


class Segmenter:
    """Cache only per-exposure masks. Check model and image identity on reuse."""

    def __init__(self, cache, config, device):
        self.cache = cache
        self.temp = cache.with_suffix('.partial.gz') if cache else None
        self.config = config
        self.device = device
        self.nets = {}
        self.log = None
        self.reading = bool(cache and cache.is_file())

    def __enter__(self):
        if self.reading:
            self.log = gzip.open(self.cache, 'rt', encoding='ascii')
            try:
                if json.loads(self.log.readline()) != self.config:
                    raise ValueError('incompatible vehicle mask cache')
            except Exception:
                self.log.close()
                raise
        elif self.cache:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            self.log = gzip.open(self.temp, 'wt', encoding='ascii', compresslevel=2)
            self.log.write(encode(self.config) + '\n')
        return self

    def __exit__(self, kind, value, trace):
        if self.log is not None:
            with self.log:
                if not kind and self.reading and self.log.readline():
                    raise ValueError('trailing camera exposures in cache')
            if not kind and not self.reading:
                self.temp.replace(self.cache)
        self.nets.clear()

    def masks(self, stamp, sources, images):
        key = [stamp, sources, image_hash(images)]
        if self.reading:
            expected, masks = json.loads(self.log.readline())
            if expected != key or set(masks) != set(CAMERAS):
                raise ValueError(f'camera exposure mismatch at {stamp}')
            return masks
        from hw4_detection_audit import session, detect
        masks = {}
        for cam in CAMERAS:
            tag = self.config['detectors'][cam]
            if tag not in self.nets:
                self.nets[tag] = session(tag, self.device)
            masks[cam] = ([] if sources[cam] is None else
                          detect(self.nets[tag], images[cam], confidence=self.config['threshold']))
        if self.log:
            self.log.write(encode([key, masks]) + '\n')
        return masks


class AlignedVehicles:
    """Own the filter state and the immutable shape ledger for this replay."""

    def __init__(self, models, *, control=False, adaptive=False):
        if control and adaptive:
            raise ValueError('adaptive visibility requires aligned exposures and trajectories')
        self.models = models
        self.segments = DynamicsFilter()
        self.ledger = BodyLedger()
        self.stable = Stabilizer()
        self.near = NearTracker()
        self.motion = Trajectory(models)
        self.visibility = Visibility(models, adaptive=adaptive)
        self.reference = Visibility(models) if adaptive else None
        self.original = None
        self.bodies = {}
        self.control = None
        self.prior = {}
        if control:
            from hw4_vehicle_continuity import Continuity
            self.control = Continuity(self.bodies, models)

    def step(self, packet, masks, images, ego, delay):
        import cv2
        if packet['seq'] != ego.seq or not 0 <= delay < 1/36 + 1e-7:
            raise ValueError('measurement and presentation clocks disagree')
        groups = bundle_images(packet['image_tracks'], masks)
        paints = paint_groups(packet, masks)
        # The dynamics gate and the locked-body filter often request exactly
        # the same solve. Reuse only the current tick, position, mask group,
        # shape and dimensions. A changed template must get a fresh fit.
        pose = ego.pose()
        raw = self.segments.sizes.align(packet['objects'])
        raw_fits = {}
        shapes = {}
        for source in raw:
            i = source['id']
            raw_fits[i] = measure(ego.seq, source, groups[i], self.models, pose)
            shapes[i] = source['body']['shape']
        self.segments.correct(ego.seq, raw_fits, paints)
        self.ledger.update_images(packet)
        observations = {}
        for obj in packet['objects']:
            i = obj['id']
            seg = self.segments.segments.get(i, 0)
            lock = self.ledger.choose((i, seg), ego.seq, obj, groups[i], paints.get(i, []))
            body = lock or obj['body']
            z = raw_fits[i]
            if shapes[i] != body['shape'] or z.size != tuple(body['size']):
                z = measure(ego.seq, {**obj, 'body':body}, groups[i], self.models, pose)
            observations[i] = dict(obs=z, body=lock, segment=seg,
                                    views=[(c, d['box'], d['score']) for c, d, _ in groups[i]])
        self.ledger.expire(ego.seq)
        stable = self.stable.step(ego, observations)
        # Limit the expensive wheel feature fit only. Keep every detection.
        near = {i: features(ego, ob, groups[i], self.models) for i, ob in observations.items()
                if ob['obs'].radius <= 30}
        tracked = self.near.step(ego, observations, stable, near)
        rows = []
        for i, obj in tracked.items():
            key = f'{i}/{obj.segment}'
            if self.bodies.setdefault(key, obj.body) != obj.body:
                raise ValueError(f'body changed within a segment {key}')
            st = obj.state
            disp, cap, rel = relative_output(st, ego, delay)
            rows.append([i, obj.segment, *disp, *cap, *st.x[2:], *rel,
                         int(st.coast), obj.status, obj.event, st.observed_seq, obj.gain])
        gray = {c: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for c, im in images.items()}
        if self.control is None:
            measured = self.motion.step(ego, delay, rows, self.bodies, groups, gray)
            inputs = (ego, delay, measured, self.bodies, packet['image_tracks'], gray)
            covariances = None
            if self.reference is not None:
                # Both policies consume the exact same unrounded measurements.
                # Each has its own visibility history and re-entry offsets.
                self.original = self.pack(self.reference.step(*inputs))
                covariances = {tuple(r[:2]): self.motion.tracks[tuple(r[:2])].cov for r in measured}
            shown = self.visibility.step(*inputs, covariances)
        else:
            # Run the previous forward tracker at the same camera times for
            # a controlled comparison, never as an input to the new tracker.
            extra = self.control.step(ego, delay, rows, packet['image_tracks'], gray)
            shown = [r + ['legacy' if r[12] else 'observed'] for r in rows]
            for r in rows:
                if not r[12]:
                    self.prior[r[0]] = r
            for e in extra:
                p = self.prior[e[0]]
                shown.append([*p[:2], *e[2:8], *p[8:10], *e[8:10],
                              1, p[13], 'predict', p[15], 0., 'legacy'])
            self.prior = {i:r for i,r in self.prior.items() if i in self.control.tracks}
        return self.pack(shown)

    @staticmethod
    def pack(shown):
        return [[*r[:2], *[round(float(x), 6) for x in r[2:12]], *r[12:16],
                 round(float(r[16]), 5), r[17]] for r in shown]


def generate(replay, timeline, db, models, offsets, detector, *, review_only=False, adaptive=False,
             telemetry_association=False):
    from evaluate_hw4_stability import pack_surfaces
    seq = replay.frames
    fps = timeline['fps']
    clock = EgoClock.recording(seq, clip=db.get('validation_clip', 'clip_00'))
    run = AlignedVehicles(models, control=replay.links is None, adaptive=adaptive)
    original, decisions, corrections = [], [], []
    frames, surfaces, observations, times, stamps, egos = [], [], [], [], [], []
    by_reason = Counter()
    origin = None
    for k, s in enumerate(seq):
        start = perf_counter()
        ego = clock.advance(s)
        egos.append(ego)
        if telemetry_association:
            # The scene's fixed lane prior is referenced to the start of the
            # clip. The observer also integrates pre-roll to initialise rates.
            # Remove that translation once, using only the first exposure.
            pose = ego.pose()
            if origin is None:
                origin = pose[:2].copy()
            pose[:2] -= origin
            replay.ego[k] = pose
        elif review_only:
            replay.ego[k] = ego.pose()
        images, sources = exposures(replay.streams, s, offsets)
        read = perf_counter()
        masks = detector.masks(s, sources, images)
        inferred = perf_counter()
        packet = replay.step(k, masks, images=images)
        linked = perf_counter()
        dt = max(0., k/fps - (s-seq[0])/36.)
        rows = run.step(packet, masks, images, ego, dt)
        filtered = perf_counter()
        base = run.original if adaptive else rows
        if adaptive:
            original.append(base)
            decisions.append(run.visibility.decisions)
            if [r[:2] for r in rows if not r[12]] != [r[:2] for r in base if not r[12]]:
                raise ValueError('visibility policy changed a measured identity')
        if not review_only and replay.links is not None:
            args = (packet['objects'], db['frames'][k], run.bodies, models)
            surfaces.append(pack_surfaces(base, *args))
            if adaptive:
                # Re-entry offsets affect the texture projection. Share the
                # original image pixels and record only changed projections.
                delta = {}
                changed = [j for j,r in enumerate(rows) if not r[12] and r[5:8] != base[j][5:8]]
                if changed:
                    patches = pack_surfaces([rows[j] for j in changed], *args)
                    for j, patch in zip(changed, patches):
                        old = surfaces[-1][j]
                        if patch is None or old is None:
                            delta[j] = patch
                        else:
                            delta[j] = {k:v for k,v in patch.items() if k not in ('rgba','ref')}
                corrections.append(delta)
        by_reason.update(row[17] for row in rows)
        observations.append(packet['image_tracks'])
        stamps.append(sources)
        frames.append(rows)
        times.append(1000*np.diff([start, read, inferred, linked, filtered, perf_counter()]))
        if k % 100 == 99:
            print('Completed', k+1, 'of', len(seq), dict(by_reason), flush=True)

    config = detector.config
    doc = dict(schema=2, source=db['track_key'], rig=db['rig_sha256'], fps=fps, seq=seq,
               frames=frames, bodies=run.bodies, surfaces=surfaces,
               detectors=config['detectors'], offsets=offsets, stamps=stamps,
               capture=config['capture_sha256'], timing='front', hz=36)
    metrics = dict(masks=sum(len(a) for frame in observations for a in frame.values()),
                   bodies=len(run.bodies), exposure_count=len(seq), counts=dict(by_reason),
                   camera_misses={c: sum(x[c] is None for x in stamps) for c in CAMERAS},
                   cached=detector.reading, median_ms=dict(zip(
                       ('read', 'segmentation_or_cache', 'association', 'motion', 'surface'),
                       np.round(np.median(times, axis=0), 3).tolist())))
    audit = {k:v for k,v in doc.items() if k != 'surfaces'}
    if adaptive:
        audit['hold'] = dict(minimum=MIN_SUPPORT, decisions=decisions)
        doc['frames'] = original
        doc['adaptive'] = dict(frames=frames, corrections=corrections, **audit['hold'])
    audit.update(metrics=metrics, images=observations, config=config,
                 telemetry_pose=review_only or telemetry_association, control=run.control is not None)
    if 'validation_clip' in db:
        audit['validation_clip'] = db['validation_clip']
    if telemetry_association:
        doc['telemetry_pose'] = True
        doc['origin'] = audit['origin'] = 'first-exposure'
        if getattr(replay, 'local_road_axis', False):
            doc['road_axis'] = audit['road_axis'] = 'acquisition-ego-yaw'
    if run.control is None and not telemetry_association:
        # All forward measurements are complete before the optional,
        # independently labelled offline comparison is constructed.
        from hw4_stationary_fit import review_layer
        reference = dict(audit, frames=original) if adaptive else audit
        doc['stationary'] = review_layer(reference, egos, models, surfaces or None)
        metrics['offline_review'] = doc['stationary']['summary']
    return doc, audit


def save(path, text, *, compress=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.part')
    data = text.encode('ascii')
    temp.write_bytes(gzip.compress(data, compresslevel=3, mtime=0) if compress else data)
    temp.replace(path)


def main():
    from hw4_detection_audit import SHA, cv2
    from hw4_live_vehicles import Replay
    from export_hw4_motion import load_replay, VIEW

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clock', type=Path, required=True, help='pre-roll from hw4_camera_clock.py')
    parser.add_argument('--cache', type=Path, help='optional verified local mask cache (.gz)')
    parser.add_argument('--audit', type=Path, required=True, help='private output .json.gz')
    parser.add_argument('--output', type=Path, help='viewer aligned_vehicle_data.js')
    parser.add_argument('--device', type=int, default=0, help='DirectML GPU index')
    parser.add_argument('--check-start', type=int, help='telemetry-only holdout at this stamp, no viewer')
    parser.add_argument('--control', action='store_true',
                        help='audit the previous tracker using identical mask exposures')
    parser.add_argument('--adaptive', action='store_true',
                        help='compare per-vehicle confidence with the standard aligned replay')
    parser.add_argument('--telemetry-association', action='store_true',
                        help='use causal telemetry even for 3D association, skip offline anchor analysis')
    parser.add_argument('--local-road-axis', action='store_true',
                        help='seed new vehicles from ego yaw for a drive without the reference lane prior')
    args = parser.parse_args()
    if args.local_road_axis and not args.telemetry_association:
        parser.error('--local-road-axis requires --telemetry-association')
    if args.control and args.adaptive:
        parser.error('--control and --adaptive select different trackers')
    if args.telemetry_association and not args.adaptive:
        parser.error('--telemetry-association requires --adaptive')
    if (args.output is None) != (args.check_start is not None or args.control):
        parser.error('provide --output only for the new viewer replay, use --control or --check-start for audits')
    paths = [p.resolve() for p in (args.clock, args.audit, args.cache, args.output) if p]
    if len(paths) != len(set(paths)):
        parser.error('input and output paths must differ')
    cv2.setNumThreads(2)
    report = json.loads(args.clock.read_text(encoding='utf-8'))
    db, timeline, models = load_replay(VIEW)
    replay = Replay(None, joint_centers=True, link_views=not args.control,
                    local_road_axis=args.local_road_axis)
    try:
        if replay.frames != db['seq']:
            raise ValueError('viewer and automatic tracks use different timestamps')
        hold = args.check_start is not None
        if hold:
            delta = args.check_start - replay.frames[0]
            replay.frames = [s + delta for s in replay.frames]
        if hold or args.telemetry_association:
            replay.ego = [None] * len(replay.frames)
        capture = fingerprint(replay.streams, report['start'], report['stop'])
        offsets = verify(report, db['rig_sha256'], capture, replay.frames[0])
        config = dict(version=1, capture_sha256=capture, rig=db['rig_sha256'],
                      offsets=offsets, seq=replay.frames, threshold=.24,
                      weights={k:SHA[k] for k in ('m','n')},
                      detectors={c:('m' if c == 'back' else 'n') for c in CAMERAS})
        with Segmenter(args.cache, config, args.device) as detector:
            doc, audit = generate(replay, timeline, db, models, offsets, detector,
                                  review_only=hold, adaptive=args.adaptive,
                                  telemetry_association=args.telemetry_association)
        save(args.audit, encode(audit), compress=True)
        if args.output:
            save(args.output, 'window.hw4AlignedVehicles='+encode(doc)+';')
        print(json.dumps(audit['metrics'], indent=2))
    finally:
        for r in replay.streams.values():
            r.cap.release()


if __name__ == '__main__':
    main()
