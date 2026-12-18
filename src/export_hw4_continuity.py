"""Export sparse vehicle predictions and separately score gaps on the full replay."""
from collections import Counter, defaultdict
import json

import numpy as np

from hw4_ego_dynamics import EgoClock
from hw4_vehicle_continuity import Continuity
from hw4_vehicle_motion import world_pose


def replay(base, images, models, captures, clock):
    timeline = base['seq']
    if not len(timeline) == len(base['frames']) == len(images):
        raise ValueError('unmatched timelines')
    engine = Continuity(base['bodies'], models)
    result, poses = [], []
    for k, seq in enumerate(timeline):
        ego = clock.advance(seq)
        delay = max(0., k/base['fps'] - (seq-timeline[0])/engine.rate)
        extra = engine.step(ego, delay, base['frames'][k], images[k], next(captures))
        result.append(extra)
        poses.append(ego.pose())
    return result, poses


def audit(base, extra, poses):
    """Future observations are read only here, after all predictions are frozen."""
    before = defaultdict(dict)
    filled = defaultdict(set)
    for k, (old, new) in enumerate(zip(base['frames'], extra, strict=True)):
        ids = {r[0] for r in old}
        for r in old:
            before[tuple(r[:2])][k] = r
        for row in new:
            i, ref = row[:2]
            if i in ids or ref >= k:
                raise ValueError('duplicate or future reference')
            ids.add(i)
            r = next(x for x in base['frames'][ref] if x[0] == i)
            if r[12] or base['seq'][k]-r[15] > .20*36 or not np.isfinite(row).all():
                raise ValueError('invalid prediction')
            filled[tuple(r[:2])].add(k)
    gaps, closed, partial, tails = Counter(), Counter(), 0, Counter()
    errors = []
    for key, track in before.items():
        added = filled[key]
        end = max(track)
        tails[sum(k > end for k in added)] += 1
        for a, b in zip(track, list(track)[1:]):
            n = b-a-1
            if not n:
                continue
            gaps[n] += 1
            hits = [k in added for k in range(a+1, b)]
            if hits != sorted(hits, reverse=True):
                raise ValueError('prediction restarted without observation')
            if all(hits):
                closed[n] += 1
                row = next(x for x in extra[b-1] if x[0] == key[0])
                start = track[row[1]]
                xy, _ = world_pose(row[5:8], poses[b-1])
                dt = (base['seq'][b]-base['seq'][b-1])/36
                now, _ = world_pose(track[b][5:8], poses[b])
                errors.append(float(np.linalg.norm(xy+dt*np.asarray(start[8:10])-now)))
            elif any(hits):
                partial += 1
    return dict(segments=len(before), baseline=sum(map(len, base['frames'])),
                added=sum(map(len, extra)), gaps=dict(sorted(gaps.items())),
                closed=dict(sorted(closed.items())), remaining=gaps.total()-closed.total(),
                partial=partial, tail_lengths=dict(sorted(tails.items())),
                return_median_p95_m=np.percentile(errors, [50, 95]).tolist() if errors else [])


def main():
    from evaluate_hw4_stability import CAMS, S, VIEW, js, read_input
    import cv2
    root = VIEW/'fixed_calibration/joint_fit'
    db, orig, timeline, models = read_input()
    base = js(root/'near_vehicle_data.js')
    if (base['rig'] != db['rig_sha256'] or base['hybrid'] != db['track_key'] or
            base['source'] != orig['track_key'] or base['seq'] != db['seq'] or
            base['fps'] != timeline['fps']):
        raise ValueError('regenerate the matching near replay first')
    handle = cv2.VideoCapture(str(root/'detector_inputs.mp4'))

    def captures():
        for seq in base['seq']:
            ok, image = handle.read()
            if not ok or image.shape != (832, 1920, 3):
                raise ValueError(f'missing exposure {seq}')
            grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            yield {cam: grey[j//3*416:j//3*416+416, j%3*640:j%3*640+640]
                   for j, cam in enumerate(CAMS)}
    try:
        rows, poses = replay(base, db['image_tracks'], models, captures(), EgoClock.recording(base['seq']))
        if handle.read()[0]:
            raise ValueError('extra exposure')
    finally:
        handle.release()
    report = audit(base, rows, poses)
    print(json.dumps(report, indent=2))
    (S/'continuity_metrics.json').write_text(json.dumps(report, indent=2), encoding='ascii')
    data = {key: base[key] for key in ('source', 'rig', 'hybrid', 'fps', 'seq')}
    data.update(schema=1, frames=rows)
    dest = root/'continuity_vehicle_data.js'
    tmp = dest.with_suffix('.part')
    tmp.write_text('window.hw4Continuity='+json.dumps(data, separators=(',', ':'), allow_nan=False)+';',
                   encoding='ascii')
    tmp.replace(dest)


if __name__ == '__main__':
    main()
