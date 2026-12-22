"""Paired stability and image checks for one exported six-camera motion replay.

Read-only. All windows use a single ID and segment, consecutive display
samples and (for state-specific metrics) a single state throughout the window.
Repeating windows overlap. These are consistency checks, not ground truth.
"""
import argparse
from collections import defaultdict, deque
import gzip
from hashlib import sha256
import json
from math import cos, degrees, sin
from pathlib import Path

import numpy as np

from audit_hw4_path import collision_pairs, project_boxes
from hw4_ego_dynamics import EgoClock
from hw4_fixed_calibration import RIG_PATH
from hw4_vehicle_motion import angle, world_pose


def read_export(path):
    text = path.read_text(encoding="ascii").strip()
    return json.loads(text.removeprefix("window.hw4MultiReview=").rstrip(";"))


def summarize(samples):
    """Paired sample counts and quantiles. Missing groups have no quantiles."""
    result = {}
    for name, values in sorted(samples.items()):
        if not values:
            continue
        q = np.percentile(values, [50, 95, 99], axis=0)
        result[name] = dict(n=len(values), median=q[0].tolist(), p95=q[1].tolist(),
                            p99=q[2].tolist())
    return result


def consistent(track, state):
    return all(t[1] == state for t in track)


def measure(track, keys, values):
    """The last seven display samples span 200 ms at 30 Hz."""
    if len(track) >= 7:
        window = list(track)[-7:]
        _, state, _, _ = window[-1]
        groups = (*keys, state) if consistent(window, state) else keys
        a, b, c = window[0][2], window[3][2], window[-1][2]
        h = window[3][3]
        x, y = np.array([[cos(h), -sin(h)], [sin(h), cos(h)]]) @ (
            b[:, :2] - (a[:, :2] + c[:, :2]) * .5).T
        turn = [abs(degrees(angle(m - p) + angle(m - q)) * .5)
                for p, m, q in zip(a[:, 2], b[:, 2], c[:, 2])]
        for key in groups:
            values[key + ".lateral_cm"].append(abs(x) * 100.)
            values[key + ".longitudinal_cm"].append(abs(y) * 100.)
            values[key + ".heading_deg"].append(turn)
    if len(track) == 16:
        delta = track[-1][2][:, :2] - track[0][2][:, :2]
        dist = np.linalg.norm(delta, axis=1)
        for key in keys:
            values[key + ".distance_500ms_m"].append(dist)
        if consistent(track, "stopped"):
            values["stopped.distance_500ms_m"].append(dist)


def pixel_errors(views, models, values):
    """Same detected bottom-centres against the two capture-time projections."""
    skipped = 0
    for camera, samples in views.items():
        before, after, sizes, targets, groups = zip(*samples)
        boxes = [project_boxes(models[camera], np.asarray(p), np.asarray(sizes))
                 for p in (before, after)]
        visible = (boxes[0][:, 2] > .3) & (boxes[1][:, 2] > .3)
        skipped += int(np.count_nonzero(~visible))
        errors = np.stack([np.linalg.norm(p[:, :2] - targets, axis=1)
                           for p in boxes], axis=1)
        for mask, pair, names in zip(visible, errors, groups):
            if mask:
                for name in names:
                    values[name + ".contact_px"].append(pair)
    return skipped


def reference(replay):
    """Select the two most recent stages actually present in this export."""
    if "beforeHeading" in replay and "beforeIMM" not in replay:
        raise ValueError("missing IMM baseline")
    if ("beforeIMM" in replay) != ("imm" in replay):
        raise ValueError("incomplete IMM replay")
    if "beforeIMM" not in replay:
        return replay["beforeWorld"], "joint_to_world", {}
    counts = dict(stationary=0, straight=0, turn=0)
    for frame, scores in zip(replay["frames"], replay["imm"], strict=True):
        for row, values in zip(frame, scores, strict=True):
            if (len(values) != 8 or not np.isfinite(values).all()
                    or min(values[:3]) < 0. or abs(sum(values[:3])-1.) > .00002
                    or values[3] < 0. or any(v not in (0, 1) for v in values[5:])
                    or bool(values[5]) != (row[13] == "stopped")
                    or (values[6] and not values[5])):
                raise ValueError("invalid mixture diagnostics")
            counts[("stationary", "straight", "turn")[int(np.argmax(values[:3]))]] += 1
    if "beforeHeading" in replay:
        return replay["beforeHeading"], "imm_to_heading", counts
    return replay["beforeIMM"], "world_to_imm", counts


def evaluate(db, replay, models, poses, cohorts=None):
    if db["fps"] != 30 or db["seq"] != replay["seq"] or replay["rig"] != db["rig"]:
        raise ValueError("incompatible synchronized replay")
    groups = defaultdict(list)
    for name, keys in (cohorts or {}).items():
        for key in keys:
            groups[key].append(name)
    sizes = {tuple(map(int, key.split("/"))): np.asarray(x["size"])
             for key, x in replay["bodies"].items()}
    recent = defaultdict(lambda: deque(maxlen=16))
    values, views = defaultdict(list), defaultdict(list)
    status = defaultdict(int)
    total = predicted = 0
    seen = set()
    baseline, comparison, counts_by_mode = reference(replay)
    packets = zip(baseline, replay["frames"], replay["assigned"],
                  db["images"], poses, db["seq"], strict=True)
    for k, (old, new, assigned, images, ego, _) in enumerate(packets):
        if len({r[0] for r in old}) != len(old):
            raise ValueError(f"duplicate identity at {k}")
        if collision_pairs(new, sizes) - collision_pairs(old, sizes):
            raise ValueError(f"new overlap at {k}")
        boxes = {(cam, o["id"]): o["box"] for cam, objects in images.items()
                 for o in objects}
        for a, b, refs in zip(old, new, assigned, strict=True):
            if a[:2] != b[:2] or a[12:] != b[12:] or not np.isfinite([a[2:12], b[2:12]]).all():
                raise ValueError(f"identity, visibility or state changed, or invalid pose at {k}")
            key = tuple(a[:2])
            seen.add(key)
            names = ("all", *groups[key])
            state = a[13]
            status[state] += 1
            total += 1
            history = recent[key]
            if history and k != history[-1][0] + 1:
                history.clear()
            pair = np.array([[*xy, yaw] for xy, yaw in
                             (world_pose(r[2:5], ego) for r in (a, b))])
            if state == "stopped" and history and history[-1][1] == state:
                step = np.linalg.norm(pair[:, :2] - history[-1][2][:, :2], axis=1)
                values["stopped.step_m"].append(step)
                if a[12] and not refs:
                    values["stopped.blind_step_m"].append(step)
            history.append((k, state, pair, ego[2]))
            measure(history, names, values)
            if a[12]:
                predicted += 1
                continue
            for cam, num in refs:
                l, t, r, bot = boxes[cam, num]
                if min(l, t, 640 - r, 416 - bot) < 3 or min(r - l, bot - t) < 6:
                    continue
                views[cam].append((a[5:8], b[5:8], sizes[key], ((l+r)*.5, bot),
                                   (*names, state, "camera." + cam)))
    skipped = pixel_errors(views, models, values)
    counts = {key: len(x) for key, x in values.items()}
    diagnostics = {}
    for field, threshold in [("stopped.step_m", .001), ("all.lateral_cm", 10.),
                             ("moving.lateral_cm", 10.), ("all.contact_px", 25.)]:
        if counts.get(field):
            diagnostics[field] = dict(threshold=threshold,
                                      above=(np.array(values[field]) > threshold).sum(0).tolist())
    return dict(order=["before", "after"], comparison=comparison,
                modes=counts_by_mode, frames=len(db["seq"]), rows=total,
                predicted=predicted, segments=len(seen), states=dict(status),
                behind_camera=skipped, metrics=summarize(values), diagnostics=diagnostics)


def display_poses(db):
    if "odometry" in db:
        return np.asarray(db["odometry"], float)
    clock = EgoClock.recording(db["seq"], clip=db.get('validation_clip', 'clip_00'))
    return [clock.advance(s).pose(max(0., k/db["fps"] - (s-db["seq"][0])/db["hz"]))
            for k, s in enumerate(db["seq"])]


def acquisition(replay, captures, hz):
    """Measure corrections against one-step constant-velocity predictions.

    The last camera set can predate a short outage. The prediction always
    starts at the preceding capture for the same ID and segment. This is
    an innovation metric. It cannot confirm physical identity or position.
    """
    direct = {}
    previous = {}
    values = defaultdict(list)
    baseline = replay.get('beforeHeading', replay['beforeIMM'])
    packets = zip(replay['seq'], captures, baseline, replay['frames'],
                  replay['assigned'], strict=True)
    for k, (stamp, pose, before, after, assigned) in enumerate(packets):
        for a, b, refs in zip(before, after, assigned, strict=True):
            key = tuple(a[:2])
            lenses = {c for c, _ in refs} if not a[12] else set()
            pair = [world_pose(r[5:8], pose) for r in (a, b)]
            xy, yaw = (np.asarray(component) for component in zip(*pair))
            continuous = key in previous and previous[key][0] == k-1
            if continuous:
                _, t, position, velocity, observed, prior_yaw = previous[key]
                residual = xy - position - velocity*((stamp-t)/hz)
                values['innovation_m'].append(np.linalg.norm(residual, axis=1))
                values['heading_step_deg'].append([abs(degrees(angle(v))) for v in yaw-prior_yaw])
            if lenses and continuous:
                cm = 100.*np.linalg.norm(residual, axis=1)
                if not observed:
                    values['reacquired_cm'].append(cm)
                if key in direct:
                    last, cameras = direct[key]
                    if k-last <= 15 and lenses.isdisjoint(cameras):
                        values['changed_camera_cm'].append(cm)
            if lenses:
                direct[key] = k, lenses
            previous[key] = k, stamp, xy, np.array([a[8:10], b[8:10]]), bool(lenses), yaw
    metrics = summarize(values)
    for field, threshold in [('heading_step_deg', 10.), ('innovation_m', 1.)]:
        if field in metrics:
            samples = np.asarray(values[field])
            metrics[field].update(threshold=threshold, above=(samples > threshold).sum(0).tolist(),
                                  maximum=samples.max(0).tolist())
    return metrics


def audit(db, replay, cohorts=None):
    data = RIG_PATH.read_bytes()
    if sha256(data).hexdigest() != replay["rig"]:
        raise ValueError("calibration mismatch")
    models = {name: np.asarray(v) for name, v in json.loads(data)["models"].items()}
    report = evaluate(db, replay, models, display_poses(db), cohorts)
    if report["comparison"] in ("world_to_imm", "imm_to_heading"):
        clock = EgoClock.recording(db["seq"], clip=db.get("validation_clip", "clip_00"))
        captures = (clock.advance(s).pose() for s in db["seq"])
        report["innovation"] = acquisition(replay, captures, db["hz"])
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", required=True, type=Path, help="aligned vehicle evidence (.json.gz)")
    p.add_argument("--replay", required=True, type=Path, help="paired export from export_hw4_joint.py")
    args = p.parse_args()
    db = json.loads(gzip.decompress(args.audit.read_bytes()))
    report = audit(db, read_export(args.replay))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
