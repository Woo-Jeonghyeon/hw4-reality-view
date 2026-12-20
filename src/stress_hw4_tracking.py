"""Remove detections while retaining the images, with independent state per trial.

Each intervention forks the normal replay before a scheduled exposure, hides
all six cameras' detector outputs, then restores them after N frames. A clean
mask correspondence is a reproducible reference, not identity ground truth.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

from audit_hw4_aligned import read_file
from export_hw4_aligned import AlignedVehicles, Segmenter, exposures
from hw4_camera_clock import CAMERAS
from hw4_ego_dynamics import EgoClock


LENGTHS = (1, 2, 3, 4, 6)


def measured(rows, images):
    """Which masks received a directly measured (ID, segment) in this pass?"""
    keys = {r[0]: tuple(r[:2]) for r in rows if not r[12]}
    return {(cam, j): keys[d['track_id']] for cam, obs in images.items()
            for j, d in enumerate(obs) if d['track_id'] in keys}


def unambiguous(left, right):
    """Require shared mask indices and a one-to-one match across all cameras."""
    forward, reverse = defaultdict(set), defaultdict(set)
    for mask in left.keys() & right.keys():
        a, b = left[mask], right[mask]
        forward[a].add(b)
        reverse[b].add(a)
    return {(a,b) for a, hits in forward.items() if len(hits) == 1
            for b in hits if len(reverse[b]) == 1}


def record(counts, pairs, reference, visible, recovered):
    """Check uninterrupted drawing and the same direct ID on the first return."""
    restored = [unambiguous(full, actual) for full, actual in zip(reference, recovered)]
    for pair in pairs:
        counts['vehicles'] += 1
        for i, name in enumerate(('previous', 'aligned')):
            track = pair[i]
            stayed = track in visible[i]
            back = (track, track) in restored[i]
            counts[name+'_visible'] += int(stayed)
            counts[name+'_return'] += int(back)
            counts[name+'_both'] += int(stayed and back)


def advance(states, k, sample, drop=False):
    images, masks, ego, delay = sample
    keys, shown, rows = [], [], []
    for replay, tracker in states:
        items = {c: [] for c in CAMERAS} if drop else deepcopy(masks)
        packet = replay.step(k, items, images=images)
        row = tracker.step(packet, items, images, ego, delay)
        if drop and any(not r[12] for r in row):
            raise ValueError('measurement during an empty detection frame')
        keys.append(measured(row, packet['image_tracks']))
        shown.append({tuple(r[:2]) for r in row})
        rows.append(row)
    return keys, shown, rows


def experiment(states, audits, samples):
    """Fork isolated outages every 11 frames, rotating through capture phases."""
    n = len(audits[0]['seq'])
    results = {h: Counter() for h in LENGTHS}
    last = set()
    pending = None
    k = -1
    for k, sample in enumerate(samples):
        if k >= 10 and (k-10) % 11 == 0 and k+max(LENGTHS) < n:
            pending = deepcopy(states)
            start = k
            common = last.copy()
            visible = [set(x) for x in zip(*common)] if common else [set(),set()]
        clean, _, rows = advance(states, k, sample)
        # The run without interventions must reproduce both original exports.
        for i, (row, db) in enumerate(zip(rows, audits)):
            if row != db['frames'][k] or clean[i] != measured(row, db['images'][k]):
                raise ValueError(f'unmodified replay diverged at frame {k}')
        last = unambiguous(*clean)
        if pending is None:
            continue
        h = k-start
        common &= last
        if h in results:
            restored, _, _ = advance(deepcopy(pending), k, sample)
            results[h]['bursts'] += 1
            record(results[h], common, clean, visible, restored)
        if h < max(LENGTHS):
            _, shown, _ = advance(pending, k, sample, drop=True)
            for before, current in zip(visible,shown):
                before.intersection_update(current)
        else:
            pending = None
    if not results[1]['bursts'] or pending is not None or k+1 != n:
        raise ValueError('incomplete intervention replay')
    return results


def check_pair(a,b):
    """Compare consecutive policies on identical input masks and camera times."""
    if ('hold' in a or b['control'] or a['control'] == ('hold' in b)):
        raise ValueError('compare legacy to aligned, or aligned to adaptive')


def main():
    import cv2
    from export_hw4_motion import load_replay, VIEW
    from hw4_live_vehicles import Replay
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('control', 'audit', 'cache'):
        parser.add_argument('--'+opt, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    audits = [read_file(f) for f in (args.control, args.audit)]
    a,b = audits
    db, timeline, models = load_replay(VIEW)
    check_pair(a,b)
    if (not args.cache.is_file()
            or a['telemetry_pose'] or b['telemetry_pose'] or b['seq'] != db['seq']
            or b['rig'] != db['rig_sha256'] or b['fps'] != timeline['fps']
            or any(a[p] != b[p] for p in ('seq','stamps','rig','config','offsets','fps'))):
        raise ValueError('need paired main-interval audits and their common mask cache')
    states = []
    readers = []
    try:
        # No decoder handles inside the forked state. Images come from a single
        # verified read, shared by the reference and every branch at that tick.
        for doc in audits:
            replay = Replay(None, joint_centers=True, link_views=not doc['control'])
            readers.append(replay.streams)
            replay.streams = dict.fromkeys(replay.streams)
            tracker = AlignedVehicles(models, control=doc['control'], adaptive='hold' in doc)
            states.append((replay, tracker))

        def samples(detector):
            clock = EgoClock.recording(b['seq'])
            for k, stamp in enumerate(b['seq']):
                images, which = exposures(readers[0], stamp, b['offsets'])
                if which != b['stamps'][k]:
                    raise ValueError('input exposure mismatch')
                masks = detector.masks(stamp, which, images)
                delay = max(0., k/b['fps']-(stamp-b['seq'][0])/36.)
                yield images, masks, clock.advance(stamp), delay
        with Segmenter(args.cache, b['config'], None) as detector:
            result = experiment(states, audits, samples(detector))
        if 'hold' in b:
            result = {h: {k.replace('aligned_', 'adaptive_').replace('previous_', 'aligned_'):v
                          for k,v in counts.items()} for h,counts in result.items()}
        print(json.dumps(result, indent=2))
    finally:
        for group in readers:
            for reader in group.values():
                reader.cap.release()


if __name__ == '__main__':
    main()
