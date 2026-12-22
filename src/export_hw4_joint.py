"""Build a six-camera identity replay from aligned, time-ordered vehicle evidence."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from hw4_ego_dynamics import EgoClock
from hw4_fixed_calibration import RIG_PATH
from hw4_joint_matching import JointTracker
from hw4_joint_state import MotionBank
from hw4_world_motion import WorldMotionBank
from hw4_motion_review import MotionReviewBank
from hw4_pose_continuity import HeadingFilter


def replay(db, before, cache, stop):
    models = {c:np.asarray(v) for c,v in json.loads(RIG_PATH.read_bytes())['models'].items()}
    clock = EgoClock.recording(db['seq'][:stop], clip=db.get('validation_clip', 'clip_00'))
    tracker = JointTracker(models, db['hz'])
    motion = MotionBank(models)
    world = WorldMotionBank(models)
    review = MotionReviewBank(models)
    heading = HeadingFilter(models)
    before_heading = []
    before_world, before_imm, posterior = [], [], []
    frames, links, assigned, times = [], [], [], []
    archive = {}
    with gzip.open(cache, 'rt', encoding='ascii') as stream:
        if json.loads(stream.readline()) != db['config']:
            raise ValueError('incompatible masks or camera clocks')
        for k in range(stop):
            stamp = db['seq'][k]
            sig, masks = json.loads(stream.readline())
            if sig[:2] != [stamp, db['stamps'][k]]:
                raise ValueError('wrong camera exposures')
            ego = clock.advance(stamp)
            delay = max(0., k/db['fps'] - (stamp-db['seq'][0])/db['hz'])
            rows = before['frames'][k]
            bodies = {'%d/%d'%tuple(r[:2]):db['bodies']['%d/%d'%tuple(r[:2])] for r in rows}
            start = perf_counter()
            result, source, views = tracker.step(ego, delay, rows, db['images'][k], masks, bodies, db['hold']['decisions'][k])
            boxes = {(camera, det['id']): det for camera, objects in db['images'][k].items()
                     for det in objects}
            sizes = [np.asarray(tracker.states[tuple(row[:2])].body['size']) for row in result]
            result = motion.step(stamp/db['hz'], ego, delay, result, views, boxes, sizes)
            before_world.append(result)
            result = world.step(stamp/db['hz'], ego, delay, result, views, boxes, sizes)
            before_imm.append(result)
            result = review.step(stamp/db['hz'], ego, delay, result, views, boxes, sizes)
            posterior.append([review.metadata(review.tracks[tuple(r[:2])]) for r in result])
            before_heading.append(result)
            by_id = {(camera, det['id']): mask for camera, objects in db['images'][k].items()
                     for det, mask in zip(objects, masks[camera], strict=True)}
            result = heading.step(stamp/db['hz'], ego, delay, result, views, by_id, sizes)
            times.append((perf_counter()-start)*1000.)
            for row in result:
                key = '%d/%d' % tuple(row[:2])
                body = tracker.states[tuple(row[:2])].body
                if archive.setdefault(key, body) != body:
                    raise ValueError('locked vehicle body changed')
            frames.append(result)
            links.append(source)
            assigned.append(views)
    return dict(seq=db['seq'][:stop], rig=db['rig'], frames=frames, bodies=archive,
                links=links, assigned=assigned, beforeWorld=before_world,
                beforeIMM=before_imm, imm=posterior, beforeHeading=before_heading), times


def validate(db, before, source):
    if (db['seq'] != before['seq'] or db['rig'] != before['rig'] or
            db['rig'] != sha256(RIG_PATH.read_bytes()).hexdigest() or
            db['control'] or not db['telemetry_pose'] or
            sha256(source).hexdigest() != before['sourceSha256']):
        raise ValueError('incompatible vehicle source or calibration')
    fit = json.loads(source.decode().strip().removeprefix('window.hw4MotionFit=').rstrip(';'))
    for name in ('seq','rig','timing','stamps','offsets','capture','bodies','hz','fps','hold'):
        if db[name] != fit[name]:
            raise ValueError('mismatched '+name)
    if any(f != rows[:len(f)] for f, rows in zip(fit['fit']['frames'], before['frames'], strict=True)):
        raise ValueError('gap input does not preserve source estimates')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--before', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prefix', type=int, nargs='*', default=[])
    args = p.parse_args()
    paths = [f.resolve() for f in vars(args).values() if isinstance(f, Path)]
    if len(set(paths)) != len(paths):
        p.error('use distinct input and output files')
    db = json.loads(gzip.decompress(args.audit.read_bytes()))
    script = args.before.read_bytes()
    before = json.loads(script.decode().strip().removeprefix('window.hw4GapReview=').rstrip(';'))
    validate(db, before, args.source.read_bytes())
    n = len(db['seq'])
    full, times = replay(db, before, args.cache, n)
    for length in args.prefix:
        if not 0 < length < n:
            p.error('invalid prefix length')
        short, _ = replay(db, before, args.cache, length)
        for name in ('seq', 'frames', 'beforeWorld', 'beforeIMM', 'beforeHeading', 'imm', 'links', 'assigned'):
            if short[name] != full[name][:length]:
                raise ValueError(f'prefix mismatch {name} at {length}')
        if any(full['bodies'][i] != v for i,v in short['bodies'].items()):
            raise ValueError('a locked vehicle body changed')
    full.update(sourceSha256=sha256(script).hexdigest())
    text = json.dumps(full, separators=(',', ':'), allow_nan=False)
    args.output.write_text('window.hw4MultiReview='+text+';', encoding='ascii')
    print(f"{n} frames, {sum(map(len,full['frames']))} rows, "
          f"{np.median(times):.2f} ms median, {np.percentile(times,95):.2f} ms p95, "
          f"{len(args.prefix)} prefixes matched")


if __name__ == '__main__':
    main()
