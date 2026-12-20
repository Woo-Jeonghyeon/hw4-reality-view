"""Causal ground-relative BEV flow from repeated single-exposure occupancy.

No track, class-specific vehicle ID, later exposure or camera detection enters
the solver. Results are velocities in the current (right, forward) axes, m/s.
Missing evidence has zero confidence and must never be treated as a stop.
"""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from hw4_occ_rig import CELL, SIDE, VEHICLES, grid_xy
from hw4_vehicle_motion import rot

XY = grid_xy()
SELF = (np.abs(XY[..., 0]) < 1.15) & (np.abs(XY[..., 1]) < 2.65)
VEHICLE = np.isin(np.arange(18), VEHICLES)
AXES = np.array([CELL, -CELL], np.float32)


def reprojection(current, past):
    """Map a current destination pixel to its sample location in a past grid."""
    delta = (np.asarray(current[:2]) - past[:2]) @ rot(past[2])
    offset = np.float32(delta) / AXES + 99.5
    return XY @ (np.float32(rot(past[2] - current[2])) / AXES) + offset


def support(coverage, active):
    bits = sum(1 << i for i, present in enumerate(active) if present)
    return ((coverage & bits) != 0) & ~SELF


def warp(image, coordinates, nearest=False):
    return cv2.remap(image, coordinates, None, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def top_class(labels):
    nonfree = labels != 17
    top = 15 - nonfree[:, :, ::-1].argmax(axis=2)
    return np.take_along_axis(labels, top[..., None], axis=2)[..., 0]


def norm(vectors):
    return np.sqrt(vectors[..., 0] ** 2 + vectors[..., 1] ** 2)


@dataclass
class Evidence:
    seq: int
    pose: np.ndarray
    support: np.ndarray
    cars: np.ndarray
    signal: np.ndarray

    @classmethod
    def make(cls, seq, pose, valid, labels, probability):
        if valid.shape != (SIDE, SIDE) or labels.shape != (SIDE, SIDE, 16):
            raise ValueError('wrong occupancy grid')
        if probability.shape != valid.shape or not np.isfinite(probability).all():
            raise ValueError('invalid vehicle probability')
        height = VEHICLE[labels].sum(2, dtype=np.uint8)
        hard = (height > 0) & valid
        energy = np.maximum(0, np.float32(probability) - .08) * 192 + np.minimum(height, 5) * 15
        signal = cv2.GaussianBlur(np.where(valid, energy, 0).astype(np.uint8), (3, 3), .65)
        return cls(int(seq), np.array(pose, dtype=float), valid.copy(), hard, signal)


@dataclass
class Estimate:
    velocity: np.ndarray
    confidence: np.ndarray

    @classmethod
    def empty(cls):
        return cls(np.zeros_like(XY), np.zeros(XY.shape[:2], np.float32))


class GridFlow:
    """Fit a backward displacement and check it by tracking in the other direction."""

    def __init__(self, rate=36., lags=(6, 12)):
        self.rate = rate
        self.lags = tuple(sorted(set(lags)))
        self.history = deque()
        if not self.lags or min(self.lags) < 3 or self.rate <= 0:
            raise ValueError('invalid motion baseline or frequency')
        self.lk = dict(winSize=(15, 15), maxLevel=2, criteria=(3, 18, .03), minEigThreshold=.00008)

    def pair(self, now, old):
        elapsed = (now.seq - old.seq) / self.rate
        sampling = reprojection(now.pose, old.pose)
        ref = warp(old.signal, sampling)
        curr = now.signal
        result = Estimate.empty()
        # About 1.2 m spacing. Estimate a local field only where there is vehicle evidence.
        y, x = np.nonzero((now.cars & (curr > 55))[1::3, 1::3])
        if not len(y):
            return result
        y, x = y * 3 + 1, x * 3 + 1
        p = np.column_stack((x, y)).astype(np.float32).reshape(-1, 1, 2)
        q, status, err = cv2.calcOpticalFlowPyrLK(curr, ref, p, None, **self.lk)
        r, other, _ = cv2.calcOpticalFlowPyrLK(ref, curr, q, None, **self.lk)
        cycle = norm((p - r)[:, 0])
        velocity = (p - q)[:, 0] * AXES / elapsed
        match = warp(ref, q).ravel()
        seen = warp(warp(old.support.astype(np.uint8), sampling, True), q, True).ravel()
        good = ((status.ravel() != 0) & (other.ravel() != 0) & (cycle < 1.75) &
                (norm(velocity) < 46) & (seen > 0) & (match > 50))
        dg = err.ravel()[good]
        weight = np.exp(-np.minimum(15., .5 * cycle[good] ** 2 + (dg / 68.) ** 2))
        y, x = y[good], x[good]
        values = np.zeros((SIDE, SIDE, 4), np.float32)
        values[y, x, :2] = velocity[good] * weight[:, None]
        values[y, x, 2] = weight
        values[y, x, 3] = weight * norm(velocity[good]) ** 2
        average = cv2.GaussianBlur(values, (7, 7), 1.5) * 9
        w = np.maximum(1e-6, average[..., 2])
        result.velocity[:] = average[..., :2] / w[..., None]
        variance = np.maximum(0., average[..., 3] / w - norm(result.velocity) ** 2)
        result.confidence[:] = np.where(now.cars, np.minimum(w, 1.) / (1 + variance / 25), 0.)
        return result

    def step(self, now):
        if self.history and now.seq <= self.history[-1].seq:
            raise ValueError('exposures must be strictly increasing')
        while self.history and now.seq - self.history[0].seq > max(self.lags) + 1:
            self.history.popleft()
        result = Estimate.empty()
        used = set()
        for lag in self.lags:
            if not self.history:
                break
            past = min(self.history, key=lambda p: abs(now.seq - p.seq - lag))
            if past.seq in used or abs(now.seq - past.seq - lag) > 1:
                continue
            used.add(past.seq)
            pair = self.pair(now, past)
            weight = pair.confidence
            result.velocity += pair.velocity * weight[..., None]
            result.confidence += weight
        self.history.append(now)
        result.velocity /= np.maximum(result.confidence[..., None], 1e-6)
        result.confidence /= len(self.lags)
        return result
