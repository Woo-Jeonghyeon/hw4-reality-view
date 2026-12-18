"""Bounded, causal visibility for a locked vehicle temporarily missing in 3D.

The near tracker owns all measurements, including its existing handoffs. This
stage emits only additions. A prediction never becomes a new observation.
"""
from dataclasses import dataclass
from math import hypot

import numpy as np

from hw4_vehicle_motion import local_pose, rot, world_pose


@dataclass
class Track:
    frame: int
    stamp: int
    row: list
    center: np.ndarray
    yaw: float
    velocity: np.ndarray
    count: int
    samples: list


def overlap(a, size_a, b, size_b):
    """Reject a substantial common footprint, including a new ID at a handoff."""
    delta = np.subtract(a[:2], b[:2])
    axes_a, axes_b = rot(a[2]), rot(b[2])
    axes = np.column_stack((axes_a, axes_b))
    # Shrink the rectangles slightly so neighbouring parked cars can coexist.
    radius = .41 * (size_a[:2] @ abs(axes_a.T @ axes) + size_b[:2] @ abs(axes_b.T @ axes))
    return bool(np.all(abs(delta @ axes) < radius))


def image_samples(rows, grey):
    """Save the inside of each observed vehicle, excluding most road and sky."""
    samples = []
    for camera, obs in rows:
        x, y, r, b = map(int, obs['box'])
        w, h = r - x, b - y
        if w < 12 or h < 9:
            continue
        u, v = int(.13*w), int(.13*h)
        patch = grey[camera][y+v:b-v, x+u:r-u]
        if patch.size and patch.std() >= 5:
            height, width = grey[camera].shape
            whole = min(x, y, width-r, height-b) >= 3
            samples.append((camera, obs['id'], x+u, y+v, patch.copy(), whole))
    return samples


def image_support(track, pose, size, models, grey, images, visible):
    """Check for the last appearance near the motion projection.

    Use *displacement* between projections to keep an existing box bias from
    becoming a tracking offset. This check never moves a car to a nearby patch.
    """
    import cv2
    from hw4_frame_tracking import project
    best = 0.
    for camera, image_id, x, y, patch, whole in track.samples:
        for obs in images[camera]:
            if obs['id'] == image_id and obs['track_id'] in visible:
                return -1.
        if track.count == 1 and not whole:
            # A single clipped box can fit a car in the wrong lane even when
            # the few pixels on its visible edge have high correlation.
            continue
        h, w = patch.shape
        points = np.array([[*p[:2], size[2]*.5] for p in (track.row[5:8], pose)])
        uv, depth = project(models[camera], points)
        if min(depth) <= .3:
            continue
        dx, dy = np.rint(uv[1]-uv[0]).astype(int)
        a, b = x+dx, y+dy
        mx, my = min(20, 3+w//5), min(12, 2+h//4)
        frame = grey[camera]
        if a+w <= 0 or b+h <= 0 or a >= frame.shape[1] or b >= frame.shape[0]:
            continue
        roi = frame[max(0,b-my):b+h+my, max(0,a-mx):a+w+mx]
        if roi.shape[0] >= h and roi.shape[1] >= w:
            best = max(best, float(cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED).max()))
    return best


class Continuity:
    def __init__(self, bodies, models, rate=36.):
        self.bodies = bodies
        self.models = models
        self.rate = rate
        self.tracks = {}
        self.last = None
        self.frame = -1

    def size(self, row):
        return np.asarray(self.bodies[f'{row[0]}/{row[1]}']['size'])

    def step(self, ego, delay, rows, images, grey):
        """Accept one source exposure. Return compact references to earlier bodies."""
        if self.last is not None and self.last >= ego.seq:
            raise ValueError('non-increasing exposure')
        self.last = ego.seq
        self.frame += 1
        visible = {row[0] for row in rows}
        if len(visible) != len(rows):
            raise ValueError('duplicate ID')
        views = {}
        for camera, items in images.items():
            for obs in items:
                views.setdefault(obs['track_id'], []).append((camera, obs))
        occupied = [(row[5:8], self.size(row)) for row in rows]
        for row in rows:
            i, segment = row[:2]
            old = self.tracks.get(i)
            if old and old.row[1] != segment:
                del self.tracks[i]
                old = None
            if row[12]:
                continue
            if row[15] != ego.seq:
                raise ValueError('observation clock mismatch')
            xy, yaw = world_pose(row[5:8], ego.pose())
            velocity = np.array(row[8:10]) if row[13] != 'stopped' else np.zeros(2)
            count = old.count + 1 if old and ego.seq-old.stamp <= .25*self.rate else 1
            self.tracks[i] = Track(self.frame, ego.seq, row, xy, yaw, velocity, count,
                                   image_samples(views.get(i, ()), grey))
        proposals = []
        for i, t in list(self.tracks.items()):
            if i in visible:
                continue
            elapsed = (ego.seq-t.stamp)/self.rate
            # The body lock already requires repeated 2D or 3D evidence.
            # A newly acquired track has a weak velocity estimate.
            limit = .06 if t.count == 1 else .09 if t.count < 4 else .115
            if elapsed > limit:
                del self.tracks[i]
                continue
            xy = t.center + elapsed*t.velocity
            pose = local_pose(xy, t.yaw, ego.pose())
            size = self.size(t.row)
            support = image_support(t, pose, size, self.models, grey, images, visible)
            # A brief detector miss is allowed even during total occlusion.
            # Require visual support for weak/new tracks and longer absences.
            threshold = .78 if t.count == 1 else 0. if elapsed <= .06 else .80
            if support < threshold:
                del self.tracks[i]
                continue
            proposals.append((support, t.count, i, pose, size, xy))

        extra = []
        for support, _, i, pose, size, xy in sorted(proposals, reverse=True):
            t = self.tracks[i]
            if any(overlap(pose, size, p, s) for p, s in occupied
                   if hypot(pose[0]-p[0], pose[1]-p[1]) < .5*(hypot(*size[:2])+hypot(*s[:2]))):
                del self.tracks[i]
                continue
            occupied.append((pose, size))
            disp = local_pose(xy + delay*t.velocity, t.yaw, ego.pose(delay))
            rel = ego.relative(xy, t.velocity)[2:]
            extra.append([i, t.frame, *[round(float(v), 6) for v in (*disp, *pose, *rel)],
                          round(support, 3)])
        return extra
