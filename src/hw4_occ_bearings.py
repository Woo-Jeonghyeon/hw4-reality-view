"""Use image motion at first-hit vehicle voxels to test the metric flow.

The camera check only measures the component normal to an earlier viewing
ray. A small residual along a forward-looking ray cannot prove a stop.
"""

import cv2
import numpy as np

from calibrate_hw4_road import basis
from hw4_camera_clock import CAMERAS
from hw4_occ_flow import XY, norm
from hw4_occ_rig import SIDE
from hw4_occ_surface import RayTable
from hw4_vehicle_motion import rot


def bearings(model, uv):
    rel = (uv - [319.5, 207.5]) / model[0]
    rays = np.column_stack((rel, 1. - model[5] * (rel * rel).sum(1))) @ basis(*model[1:4])
    return rays[:, :2] / np.maximum(norm(rays[:, :2])[:, None], 1e-9)


def constraint(model, points, current_uv, previous_uv, pose, old_pose, elapsed):
    """Return the old ray normal, observed transverse speed and camera baseline.

    For horizontal motion X_old = X_now - v dt. Project X_now - C_old
    onto the old ray normal to measure n.v. Use the exact ray for X_now
    to avoid magnifying half a voxel of angular error into a false velocity.
    """
    c = np.asarray(model[6:8])
    local = (np.asarray(old_pose[:2]) - pose[:2]) @ rot(pose[2])
    turn = rot(pose[2] - old_pose[2])
    previous_center = c @ turn + local
    direction = bearings(model, current_uv)
    old_direction = bearings(model, previous_uv) @ turn
    normal = old_direction[:, ::-1] * [1, -1]
    depth = ((points - c) * direction).sum(1)
    now_xy = c + depth[:, None] * direction
    transverse = ((now_xy - previous_center) * normal).sum(1) / elapsed
    baseline = normal @ (c - previous_center) / elapsed
    return normal, transverse, baseline, depth


class RayMotion:
    """Depth-aware image motion, computed from two exposures already received."""

    def __init__(self, models, rate=36., stride=8):
        self.rate = rate
        self.models = models
        self.table = RayTable(models, stride)
        self.previous = None
        self.lk = dict(winSize=(15, 15), maxLevel=2, criteria=(3, 18, .03), minEigThreshold=.00012)

    def pair(self, model, image, old, pose, old_pose, elapsed, flat, uv):
        p = np.float32(uv).reshape(-1, 1, 2)
        q, ok, err = cv2.calcOpticalFlowPyrLK(image, old, p, None, **self.lk)
        r, other, _ = cv2.calcOpticalFlowPyrLK(old, image, q, None, **self.lk)
        residual = norm((p - r)[:, 0])
        valid = ((ok.ravel() != 0) & (other.ravel() != 0) & (residual < 1.05) &
                 (err.ravel() < 18.) & (q[:, 0, 0] > 4) & (q[:, 0, 0] < 635) &
                 (q[:, 0, 1] > 4) & (q[:, 0, 1] < 411))
        flat = flat[valid]
        y, x = np.divmod(flat, SIDE)
        normal, tangential, base, depth = constraint(
            model, XY[y, x], p[valid, 0], q[valid, 0], pose, old_pose, elapsed)
        weight = np.exp(-1.8 * residual[valid] ** 2 - (err[valid, 0] / 13.) ** 2)
        good = (np.abs(tangential) < 48.) & (depth > 1.3)
        return np.column_stack((y, x, normal, tangential, base, depth, weight))[good].astype('f')

    def step(self, now, labels, images, active):
        gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if enabled else None
                for im, enabled in zip(images, active, strict=True)]
        last = self.previous
        if last is not None and last[0] >= now.seq:
            raise ValueError('non-causal image pair')
        self.previous = now.seq, now.pose.copy(), gray
        stats = [np.empty((0, 8), np.float32)]
        if last is None or now.seq - last[0] > 3:
            return stats[0]
        elapsed = (now.seq - last[0]) / self.rate
        category, index = self.table.trace(labels)
        for i, name in enumerate(CAMERAS):
            prev, curr = last[2][i], gray[i]
            if prev is None or curr is None:
                continue
            mask = self.table.cars[category[i].ravel()]
            cells = index[i].ravel() // 16
            mask &= now.cars.ravel()[cells]
            if not np.any(mask):
                continue
            stats.append(self.pair(self.models[name], curr, prev, now.pose, last[1],
                                   elapsed, cells[mask], self.table.pixels[mask]))
        return np.concatenate(stats)
