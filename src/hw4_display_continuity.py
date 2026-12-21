"""Causal display continuity after multi-view vehicle fitting.

The measurement and motion filters never ingest these extra poses. One step
receives a single exposure and the visibility decisions made at that exposure.
An ID can survive a short ambiguity but cannot restart on a prediction.
"""
from dataclasses import dataclass
from math import hypot

import numpy as np

from hw4_track_visibility import collides, iou
from hw4_frame_tracking import project
from hw4_vehicle_motion import local_pose, world_pose, rot


@dataclass
class History:
    body: np.ndarray
    count: int
    camera_ids: frozenset
    measured: int
    position: np.ndarray
    yaw: float
    speed: np.ndarray
    row: list
    confidence: float
    stamp: int
    sightings: int
    views: dict
    cause: str = ''
    limit: float = 0.


def source_keys(images):
    keys = {}
    for camera, objects in images.items():
        for obj in objects:
            if obj['track_id'] is not None:
                keys.setdefault(obj['track_id'], set()).add((camera, obj['id']))
    return keys


def image_support(t, pose, models, images):
    """Does a detection still cover the expected angular neighbourhood?

    The mask may be merged with a neighbour. It can explain an occlusion,
    but it never becomes a fresh 3D fix for this vehicle.
    """
    half = .5 * t.body[2]
    best = 0.
    for (cam, track_id), (box, prior) in t.views.items():
        rays, depth = project(models[cam], [[*prior, half], [*pose[:2], half]])
        if np.min(depth) < .3:
            continue
        factor = np.clip(depth[0] / depth[1], .7, 1.4)
        x, y, u, v = ((np.reshape(box,(2,2)) - rays[0]) * factor + rays[1]).ravel()
        if min(640.,u) - max(0.,x) < 5 or min(416.,v) - max(0.,y) < 4:
            continue
        for obs in images[cam]:
            a,b,r,s = obs['box']
            area = max(0.,min(u,r)-max(x,a))*max(0.,min(v,s)-max(y,b))
            best = max(best, area / max(1., (u-x)*(v-y)))
    return best


def horizon(track, record, age):
    """Remaining lifetime comes from evidence *before* the first veto.

    In the older policy an image-box conflict resets existence to zero
    even when two cameras had already distinguished the two vehicles.
    Do not use that sentinel as a new measurement of range or velocity.
    """
    if not record:
        return track.cause, track.limit
    _, _, anchor, existence, lateral, depth, support, reason = record
    if track.measured != anchor:
        return '', 0.
    if track.cause:
        return track.cause, track.limit
    if reason in ('conflict', 'occupied'):
        if max(track.count, track.sightings) < 2 or track.confidence < .55:
            return '', 0.
        # Repeated direct measurements increase the occlusion budget.
        # Weight predicted centre uncertainty by the dimensions of the car.
        uncertainty = hypot(lateral / track.body[0], depth / track.body[1])
        weight = min(1., (track.count - 1) / 6)
        budget = (.14 + .14 * weight) * track.confidence
        return reason, budget / (1. + .35 * uncertainty)
    if reason == 'uncertain' and track.count >= 5:
        # Hysteresis for established vehicles in a camera seam. The last
        # supporting image is never advanced when a prediction is drawn.
        if track.row[17] == 'seam' and existence >= .78 and support >= .43:
            return 'seam', min(.25, age + .027)
    return '', 0.


def protect_neighbours(row, track, occupied, co_seen, ego):
    """Constrain a forecast only along the smallest separating axis.

    Keep the existing conservative footprint clearance. A correction needs
    prior simultaneous detections of both IDs. A displacement above 10% of
    the car width or a second competing body leaves the hypothesis hidden.
    """
    conflicts = [(b, size) for b,size in occupied if collides(row, track.body, b, size)]
    if not conflicts:
        return row, None
    if len(conflicts) != 1:
        return None
    b, size = conflicts[0]
    if b[12] or tuple(b[:2]) not in co_seen:
        return None
    moves = []
    for i, pose in ((2, ego[0]), (5, ego[1])):
        delta = np.subtract(row[i:i+2], b[i:i+2])
        a1, a2 = rot(row[i+2]), rot(b[i+2])
        axes = np.column_stack((a1, a2))
        radius = .41 * (track.body[:2] @ abs(a1.T @ axes) + size[:2] @ abs(a2.T @ axes))
        signed = delta @ axes
        gap = radius - abs(signed)
        j = int(np.argmin(gap))
        if gap[j] >= 0.:
            moves.append((gap[j] + .005) * np.sign(signed[j]) * (rot(pose[2]) @ axes[:,j]))
    if not moves:
        return None
    offset = max(moves, key=lambda x: float(x@x))
    if np.linalg.norm(offset) > .10 * track.body[0]:
        return None
    corrected = row.copy()
    for start,pose in ((2,ego[0]),(5,ego[1])):
        corrected[start:start+2] = (np.array(row[start:start+2]) + offset @ rot(pose[2])).round(6).tolist()
    if any(collides(corrected, track.body, z, s) for z,s in occupied):
        return None
    return corrected, offset


class DisplayContinuity:
    def __init__(self, models, hz=36.):
        self.models = models
        self.hz = hz
        self.sequence = None
        self.last_seen = {}
        self.separate = {}
        self.camera_age = {}
        self.live = {}
        self.reasons = {}

    def step(self, ego, delay, rows, decisions, images, bodies):
        """Return the input rows followed by any safe display predictions."""
        now = ego.seq
        if self.sequence is not None and now <= self.sequence:
            raise ValueError('expected monotonically increasing camera clock')
        if not 0 <= delay < 1 / self.hz + 1e-6:
            raise ValueError('presentation clock outside the exposure interval')
        self.sequence = now
        measured_pose, display_pose = ego.pose(), ego.pose(delay)
        active = {r[0] for r in rows}
        if len(active) != len(rows):
            raise ValueError('duplicate vehicle ID')
        claims = source_keys(images)
        boxes = {(c, x['id']): x['box'] for c, objects in images.items() for x in objects}
        self.camera_age = {k:v for k,v in self.camera_age.items() if now - v[0] < .13*self.hz}
        for cam, objects in images.items():
            for obj in objects:
                k = (cam, obj['id'])
                _, count, owner = self.camera_age.get(k, (0, 0, None))
                current_id = obj['track_id']
                if owner is not None and current_id is not None and current_id != owner:
                    count = 0
                self.camera_age[k] = (now, count+1, current_id if current_id is not None else owner)
        self.last_seen = {key: v for key, v in self.last_seen.items() if now - v[0] < .32*self.hz}
        used = {m for i in active for m in claims.get(i, ())}
        scores = {tuple(row[:2]): row for row in decisions}
        current, occupied, choices = {}, [], []
        self.reasons = {}
        for row in rows:
            key = tuple(row[:2])
            if row[15] > now:
                raise ValueError('future observation')
            body = np.asarray(bodies['%d/%d' % key]['size'], dtype=float)
            occupied.append((row, body))
            previous = self.live.get(key)
            if row[12]:
                if previous is None or row[15] != previous.measured:
                    raise ValueError('prediction has no matching measurement')
                count, cameras, views = previous.count, previous.camera_ids, previous.views
            else:
                if row[15] != now:
                    raise ValueError('measurement belongs to another exposure')
                count = 1 + self.last_seen.get(key, (0, 0))[1]
                self.last_seen[key] = (now, count)
                cameras = frozenset(claims.get(row[0], ()))
                views = {c:(boxes[c], row[5:7]) for c in cameras}
            xy, yaw = world_pose(row[5:8], measured_pose)
            vel = np.zeros(2) if row[13] == 'stopped' else np.array(row[8:10])
            current[key] = History(body, count, cameras, row[15], xy, yaw,
                                   vel, row, scores[key][3], now,
                                   previous.sightings if row[12] else
                                   max((self.camera_age[c][1] for c in cameras), default=0), views)
        # Two separately tracked silhouettes in one camera are needed to
        # support two bodies at a tight boundary. Remember only recent pairs.
        self.separate = {pair: stamp for pair, stamp in self.separate.items()
                         if now - stamp <= .32*self.hz}
        measured = {r[0]:tuple(r[:2]) for r in rows if not r[12]}
        for cam, objects in images.items():
            visible = [(measured[o['track_id']], o['box']) for o in objects
                       if o['track_id'] in measured]
            for j, (left, b1) in enumerate(visible):
                for right, b2 in visible[:j]:
                    if left != right and iou(b1,b2) < .45:
                        self.separate[left,right] = self.separate[right,left] = now
        for key, prev in self.live.items():
            if key[0] in active:
                continue
            age = (now - prev.measured) / self.hz
            reason, limit = horizon(prev, scores.get(key), age)
            if not reason or age + delay > limit:
                self.reasons[key] = 'expired'
                continue
            # A camera track can belong to at most one live vehicle.
            if prev.camera_ids & used:
                self.reasons[key] = 'claimed'
                continue
            choices.append((prev.confidence, prev.count, key, reason, limit))
        out = list(rows)
        for _, _, key, reason, limit in sorted(choices, reverse=True):
            t = self.live[key]
            if t.camera_ids & used:
                self.reasons[key] = 'claimed'
                continue
            # Forecast both times independently. The presentation offset is
            # not accumulated on the next exposure.
            xy = t.position + t.speed * ((now - t.stamp) / self.hz)
            pose = local_pose(xy, t.yaw, measured_pose)
            if reason != 'seam':
                evidence = image_support(t, pose, self.models, images)
                repeated = now - t.stamp > 2
                edge = all(min(x,640-u)<4 for (x,y,u,v), prior in t.views.values())
                # A single overlapping box becomes weaker evidence as the
                # predicted centre moves away from the original image.
                dt = (now - t.stamp) / self.hz
                minimum = .24 + max(0., dt - .09) * 1.5
                if ((repeated or now - t.measured > .14*self.hz) and evidence < minimum) or (
                        edge and repeated and evidence < .55) or (
                        reason == 'uncertain' and not edge and evidence < .42):
                    self.reasons[key] = 'unsupported'
                    continue
            shown = local_pose(xy + t.speed * delay, t.yaw, display_pose)
            source = 'seam' if reason == 'seam' else 'motion'
            row = [*key, *shown, *pose, *t.speed, *ego.relative(xy, t.speed)[2:],
                   1, t.row[13], 'predict', t.measured, 0., source]
            row[2:12] = [round(float(n), 6) for n in row[2:12]]
            validated = protect_neighbours(row,t,occupied,
                                             {b for (a,b) in self.separate if a == key},
                                             (display_pose, measured_pose))
            if validated is None:
                self.reasons[key] = 'overlap'
                continue
            row, offset = validated
            if offset is not None:
                row[10:12] = np.round(ego.relative(xy + offset, t.speed)[2:],6).tolist()
            t.cause, t.limit = reason, limit
            current[key] = t
            out.append(row)
            used.update(t.camera_ids)
            occupied.append((row, t.body))
            self.reasons[key] = reason
        self.live = current
        return out
