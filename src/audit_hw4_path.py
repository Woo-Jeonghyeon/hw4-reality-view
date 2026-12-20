"""Paired diagnostics for two sets of poses at identical display ticks.

All look-ahead, reviewed group labels and camera residuals in this module are
strictly evaluation-only. They are never inputs to the vehicle estimator.
"""

from collections import defaultdict
from itertools import combinations

import numpy as np

from hw4_frame_tracking import project
from hw4_track_visibility import collides
from hw4_vehicle_motion import angle, rot, world_pose


def summary(values):
    data = np.asarray(values, dtype=float)
    if not len(data):
        return {'n': 0}
    if not np.isfinite(data).all():
        raise ValueError('non-finite metric')
    return dict(
        n=len(data),
        p50_p95=np.percentile(data, (50, 95), axis=0).round(5).tolist(),
        mean=data.mean(axis=0).round(5).tolist(),
    )


def stamp_poses(db, egos):
    return [
        ego.pose(max(0.0, k / db['fps'] - (ego.seq - db['seq'][0]) / db['hz']))
        for k, ego in enumerate(egos)
    ]


def project_boxes(model, poses, size):
    """Project 3D envelopes for a batch. Returns box centre x, bottom y and minimum z."""
    sn, cs = np.sin(poses[:, 2]), np.cos(poses[:, 2])
    q = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    a, b = (0.5 * size[:, None, :2] * q).transpose(2, 0, 1)
    points = np.zeros((len(a), 8, 3))
    points[:, :4, 0] = poses[:, :1] + cs[:, None] * a + sn[:, None] * b
    points[:, :4, 1] = poses[:, 1:2] - sn[:, None] * a + cs[:, None] * b
    points[:, 4:, :2] = points[:, :4, :2]
    points[:, 4:, 2] = size[:, 2, None]
    uv, z = project(model, points)
    return np.column_stack(
        ((uv[:, :, 0].min(1) + uv[:, :, 0].max(1)) * 0.5, uv[:, :, 1].max(1), z.min(1))
    )


def collision_pairs(rows, sizes):
    result = set()
    for a, b in combinations(rows, 2):
        if collides(a, sizes[tuple(a[:2])], b, sizes[tuple(b[:2])]):
            result.add(tuple(sorted((a[0], b[0]))))
    return result


def evaluate(db, frames, egos, models, labels=None, details=False):
    """No interpolation across disappearances, no selection based on the new output.

    'step_200ms' uses whole displacements at 30 Hz. Lateral stride and
    chord error are along the common ego right axis at the intermediate tick.
    Turning and road curvature can contribute, so these are stability proxies.
    """
    hz = db['fps']
    if hz != 30 or len(egos) != len(db['frames']) or len(frames) != len(egos):
        raise ValueError('expected paired 30 fps records')
    display = stamp_poses(db, egos)
    sizes = {tuple(map(int, key.split('/'))): np.asarray(b['size']) for key, b in db['bodies'].items()}
    labels = labels or {}
    groups = defaultdict(list)
    for name, keys in labels.items():
        for raw in keys:
            key = tuple(raw) if isinstance(raw, (list, tuple)) else (raw, 0)
            groups[key].append(name)
    cams = defaultdict(list)
    tracks = defaultdict(list)
    totals = [0, 0, 0, 0]
    violations = []
    for k, (left, right) in enumerate(zip(db['frames'], frames, strict=True)):
        if [r[:2] + r[12:13] + r[14:] for r in left] != [
            r[:2] + r[12:13] + r[14:] for r in right
        ] or len(left) != len({r[0] for r in left}):
            raise ValueError(f'IDs or visibility changed at {k}')
        ids = {}
        for a, b in zip(left, right):
            key = tuple(a[:2])
            if not a[12]:
                ids[a[0]] = key, a, b
            x0, h0 = world_pose(a[2:5], display[k])
            x1, h1 = world_pose(b[2:5], display[k])
            tracks[key].append((k, *x0, *x1, h0, h1, a[13] == 'stopped', b[13] == 'stopped', a[12]))
        left_pairs, right_pairs = (collision_pairs(rows, sizes) for rows in (left, right))
        held = {r[0] for r in left if r[12]}
        totals[0] += len(left_pairs)
        totals[1] += len(right_pairs)
        totals[2] += len(right_pairs - left_pairs)
        totals[3] += sum(bool(held.intersection(pair)) for pair in right_pairs)
        if right_pairs - left_pairs:
            violations.append((k, sorted(right_pairs - left_pairs)))
        for cam, detections in db['images'][k].items():
            for item in detections:
                if item['track_id'] not in ids:
                    continue
                left_px, t, r, bottom = item['box']
                if min(left_px, t, 640 - r, 416 - bottom) < 3:
                    continue
                key, a, b = ids[item['track_id']]
                cams[cam].append((key, k, a, b, [(left_px + r) / 2, bottom]))
    if not set(groups).issubset(tracks):
        raise ValueError('review group includes an unknown segment')
    per = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)

    def tags(key):
        return ['all', *groups[key]] + ([str(key[0]) + '/' + str(key[1])] if details else [])

    for key, records in tracks.items():
        a = np.asarray(records)
        keys = tags(key)
        xy = a[:, 1:5].reshape(-1, 2, 2)
        for name in keys:
            counts[name] += 1
            per[name]['stopped'].extend(a[:, 7:9])
            per[name]['change_m'].extend(np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1))
            per[name]['angle_change_deg'].extend(
                np.degrees(np.abs(np.arctan2(np.sin(a[:, 5] - a[:, 6]), np.cos(a[:, 5] - a[:, 6]))))
            )
        for half in (1, 3):
            ok = np.where(a[2 * half :, 0] - a[: -2 * half, 0] == 2 * half)[0]
            if not len(ok):
                continue
            k = a[ok + half, 0].astype(int)
            axis = np.column_stack(
                (np.cos([display[t][2] for t in k]), -np.sin([display[t][2] for t in k]))
            )
            delta = xy[ok + 2 * half] - xy[ok]
            mid = xy[ok + half] - 0.5 * (xy[ok + 2 * half] + xy[ok])

            def lateral(arr, right_axis=axis):
                return np.abs(np.einsum('nij,nj->ni', arr, right_axis))

            if half == 1:
                metrics = {'chord_67ms_cm': 100 * lateral(mid)}
            else:
                dy = a[ok + 6, 5:7] - a[ok, 5:7]
                metrics = {
                    'step_200ms_cm': 100 * np.linalg.norm(delta, axis=2),
                    'yaw_200ms_deg': np.degrees(abs(np.arctan2(np.sin(dy), np.cos(dy)))),
                    'lateral_200ms_cm': 100 * lateral(delta),
                    'chord_200ms_cm': 100 * lateral(mid),
                }
            for name in keys:
                for m, values in metrics.items():
                    per[name][m].extend(values)
        for j in range(1, len(a)):
            if a[j, 0] != a[j - 1, 0] + 1:
                continue
            change = np.linalg.norm(xy[j] - xy[j - 1], axis=1)
            if a[j - 1, 9] and not a[j, 9]:
                for name in keys:
                    per[name]['return_step_m'].append(change)
    for cam, items in cams.items():
        keys, ticks, old, new, targets = zip(*items)
        dims = np.asarray([sizes[key] for key in keys])
        anchors = np.asarray([r[5:8] for r in old])
        near = np.linalg.norm(anchors[:, :2], axis=1) <= 20.0
        seen = np.ones(len(keys), bool)
        for mode in ('reprojection_px', 'forecast_200ms_px'):
            good = seen.copy()
            errors = []
            for records in (old, new):
                pts = np.asarray([r[5:8] for r in records])
                if mode != 'reprojection_px':
                    for idx, tick in enumerate(ticks):
                        if tick < 6:
                            good[idx] = False
                            continue
                        key = keys[idx]
                        earlier = db['frames'] if records is old else frames
                        prev = next(
                            (r for r in earlier[tick - 6] if tuple(r[:2]) == key and not r[12]), None
                        )
                        if prev is None:
                            good[idx] = False
                            continue
                        ego = egos[tick - 6]
                        dt = (egos[tick].seq - ego.seq) / db['hz']
                        estimate = ego.pose(dt)
                        point, heading = world_pose(prev[5:8], ego.pose())
                        pts[idx, :2] = (point + np.asarray(prev[8:10]) * dt - estimate[:2]) @ rot(
                            estimate[2]
                        )
                        pts[idx, 2] = angle(heading - estimate[2])
                boxes = project_boxes(models[cam], pts, dims)
                good &= boxes[:, 2] > 0.3
                errors.append(np.linalg.norm(boxes[:, :2] - targets, axis=1))
            values = np.stack(errors, axis=1)
            for i in np.where(good)[0]:
                for name in tags(keys[i]):
                    per[name][mode].append(values[i])
                    if near[i]:
                        per[name]['near_' + mode].append(values[i])
    result = {}
    for name, data in per.items():
        info = {k: summary(v) for k, v in data.items()}
        info.update(
            segments=counts[name],
            poses=len(data['stopped']),
            stationary_counts=np.asarray(data['stopped']).sum(axis=0).astype(int).tolist(),
        )
        result[name] = info
    return dict(
        groups=result,
        overlap=dict(
            before=totals[0],
            after=totals[1],
            new=totals[2],
            predicted=totals[3],
            examples=violations[:8],
        ),
    )
