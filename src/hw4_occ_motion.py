"""Confidence-gated local motion for the HW4 occupancy experiment.

The underlying checkpoint supplies occupancy only. The displacement solver,
camera check and all temporal state here are geometric, with no vehicle IDs.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from hw4_occ_bearings import RayMotion
from hw4_occ_flow import AXES, XY, Estimate, Evidence, GridFlow, norm, reprojection, support, warp
from hw4_occ_rig import SIDE
from hw4_vehicle_motion import rot

MIN_CONFIDENCE = .21
UNKNOWN, STATIONARY, MOVING = 0, 1, 2


def classify(velocity, confidence):
    """Codes describe motion only. Keep the vehicle occupancy mask separately."""
    known = confidence >= MIN_CONFIDENCE
    speed = norm(velocity)
    return np.select([known & (speed <= 1.5), known & (speed >= 3.)],
                     [STATIONARY, MOVING], default=UNKNOWN).astype('u1')


def local_checks(rays):
    """Accumulate finite-range votes. A long connected row need not move as one."""
    y, x, nx, ny, transverse, baseline, depth, weight = rays.T
    # Conservative speed error proxy in m/s. Terms model flow noise,
    # relative depth error and pixel error amplified with distance.
    sigma = np.sqrt(1. + (.21 * baseline) ** 2 + (.04 * depth) ** 2)
    observable = np.clip((np.abs(baseline) - 2.7) / 3.5, 0, 1)
    stopped = np.abs(transverse) < sigma * 1.18
    going = np.abs(transverse) > sigma * 1.58
    evidence = np.column_stack((
        weight, weight * nx, weight * ny, weight * transverse, weight * observable * stopped,
        weight * observable * going, weight * observable, weight * np.abs(transverse)))
    fields = np.zeros((SIDE, SIDE, 8), np.float32)
    np.add.at(fields, (y.astype(int), x.astype(int)), evidence)
    # Four cells of standard deviation, or 1.6 m. Normalise for unit centre weight.
    sums = cv2.GaussianBlur(fields, (19, 19), 4.) * 100.
    count = sums[:, :, 0]
    average = sums[:, :, 1:] / np.maximum(.01, count[:, :, None])
    normal = average[:, :, :2]
    tangent = average[:, :, 2]
    votes = average[:, :, 3:6]
    absolute = average[:, :, 6]
    return count, normal, tangent, votes, absolute


@dataclass
class History:
    seq: int
    pose: np.ndarray
    votes: np.ndarray
    moving: np.ndarray


class MotionCheck:
    """Warp stationary evidence with ego motion and advect moving evidence separately."""

    def __init__(self, rate=36.):
        self.rate = rate
        self.previous = None

    @staticmethod
    def advect(estimate, raw, moving, confidence, can_continue, prev, mapping, turn, dt):
        # A velocity is in the axes of the exposure that produced it.
        # Rotate before taking the displacement and rotate back after sampling.
        back = mapping - ((estimate * dt) @ turn) / AXES
        advected = warp(prev.moving, back)
        quality = advected[:, :, 2] * np.exp(-dt / .11)
        prior = (advected[:, :, :2] @ turn.T) / np.maximum(advected[:, :, 2:3], 1e-5)
        consistent = (norm(prior - estimate) < 6.) & (quality > .12)
        continued = consistent & can_continue & (norm(prior) > 2.25)
        confidence = np.where(continued, np.maximum(confidence, quality), confidence).astype('f')
        influence = np.minimum(.83, quality / (quality + .38 * raw.confidence + .001))
        moving |= continued
        use = (consistent & moving)[:, :, None]
        estimate += np.where(use, influence[:, :, None] * (prior - estimate), 0)
        return estimate, moving, confidence

    def step(self, now, raw, rays):
        count, normal, tangent, votes, absolute = local_checks(rays)
        moving_vote, observed = votes[:, :, 1], votes[:, :, 2]
        evidence = votes * np.minimum(1., count[:, :, None] / 3.)
        diff = tangent - np.sum(raw.velocity * normal, axis=2)
        speed = norm(raw.velocity)
        previous = self.previous
        dt = (now.seq - previous.seq) / self.rate if previous else float('inf')
        if dt <= 0:
            raise ValueError('time reversed')
        baseline = np.full_like(speed, np.inf)
        if dt < .16:
            mapping = reprojection(now.pose, previous.pose)
            ego = (now.pose[:2] - previous.pose[:2]) @ rot(now.pose[2]) / dt
            baseline = np.abs(ego[0] * XY[:, :, 1] - ego[1] * XY[:, :, 0]) / np.maximum(1, norm(XY))
            old = warp(previous.votes, mapping)
            # Contradictory image motion quickly releases a stopped cell.
            retain = np.where(moving_vote > .48, np.float32(.2), np.float32(1))
            evidence += np.exp(-dt / .18) * old * retain[:, :, None]
        evidence *= now.cars[:, :, None]
        fixed, traffic, views = np.moveaxis(evidence, -1, 0)
        # A single exposure contributes at most one vote. Require repeated evidence.
        stopped = ((fixed > 1.) & (fixed > .61 * views) &
                   (traffic < .23 * views) & (moving_vote < .5))
        dynamic = ((count >= .75) & (moving_vote > .48) &
                   (np.abs(diff) < 3.5 + absolute * .45))
        # Little observable transverse motion in this direction. Keep a strong
        # range-change estimate instead of forcing stationary from parallax.
        visible = ((count >= .75) & (observed > .37)) | (views > .75)
        radial = (baseline < 3.75) & ~visible & (speed > 3.25)
        moving = ((dynamic | radial) & (raw.confidence > MIN_CONFIDENCE) &
                  (speed > 2.25) & ~stopped & now.cars)
        estimate = raw.velocity + np.clip(diff, -4., 4.)[:, :, None] * normal * .65
        confidence = np.where(stopped, np.minimum(1., .25 + fixed * .27),
                              np.where(moving, raw.confidence, 0.))
        if dt < .16:
            eligible = ((raw.confidence > .12) & now.cars & (moving_vote > .28) &
                        (count > .35) & ~stopped & (speed > 2.))
            turn = np.float32(rot(previous.pose[2] - now.pose[2]))
            estimate, moving, confidence = self.advect(
                estimate, raw, moving, confidence, eligible, previous, mapping, turn, dt)
        moving &= norm(estimate) >= 3.
        confidence = np.where(moving | stopped, confidence, 0.)
        velocity = np.where(moving[:, :, None], estimate, 0.)
        packet = np.dstack((velocity * confidence[:, :, None], confidence * moving)).astype('f')
        self.previous = History(now.seq, now.pose.copy(), evidence, packet)
        return Estimate(velocity, confidence)


class OccupancyMotion:
    """Inputs per call: calibrated exposures, current telemetry pose and M0 output."""

    def __init__(self, models, coverage, rate=36., executor=None):
        self.executor = executor
        self.coverage = coverage
        self.motion = GridFlow(rate=rate)
        self.optical = RayMotion(models, rate=rate)
        self.check = MotionCheck(rate=rate)

    def step(self, seq, pose, images, active, labels, vehicle):
        valid = support(self.coverage, active)
        now = Evidence.make(seq, pose, valid, labels, vehicle)
        # The two estimators own separate histories and read the same exposure.
        # Complete both before advancing the joint check or accepting a new packet.
        if self.executor is None:
            rough = self.motion.step(now)
            rays = self.optical.step(now, labels, images, active)
        else:
            grid = self.executor.submit(self.motion.step, now)
            rays = self.optical.step(now, labels, images, active)
            rough = grid.result()
        return now, rough, self.check.step(now, rough, rays)
