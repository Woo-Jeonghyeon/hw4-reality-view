"""Causal motion classification for vehicles shared by multiple cameras.

Each ID keeps a history of unclipped silhouettes in world coordinates. Compare
a single stationary rectangle against a translating one, then test new bearings
against the stationary anchor. The association proposals remain independent so
that a vehicle can leave a stop even when its displayed speed has reached zero.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import exp, hypot

import numpy as np

from hw4_bearing_fit import hypotheses, sightline
from hw4_stationary_fit import batch_samples, residual
from hw4_vehicle_motion import local_pose, world_pose, rot
from hw4_joint_footprints import protect, translated


def range_motion(data, size, yaw, velocity):
    """Test nearly axial travel, where azimuth alone cannot reveal a start.

    The apparent height times the distance to the near face should be stable.
    Compare two time windows under the assumption that the car never moved,
    then check the observed change against world displacement and speed.
    """
    dt = data[-1, 0] - data[:, 0]
    first, last = dt >= .39, dt <= .14
    if first.sum() < 3 or last.sum() < 3:
        return False
    beam = sightline(data[-1], yaw, size)[0]
    rate = beam @ velocity
    if abs(rate) < 1.2:
        return False
    extent = .5 * (size[:2] @ np.abs(beam @ rot(yaw)))
    height = data[:, 8] - data[:, 9]
    old = np.median(data[first, 1:3], axis=0)
    distance = (old - data[:, 4:6]) @ beam - extent
    if distance.min() < 3. or height.min() <= 0.:
        return False
    scale = height * distance
    baseline = np.median(scale[first])
    along = (np.median(data[last, 1:3], axis=0) - old) @ beam
    # Inferred displacement in metres after accounting for camera translation.
    observed = np.median((baseline / scale[last] - 1.) * distance[last])
    expected = rate * (np.median(dt[first]) - np.median(dt[last]))
    noise = np.median(abs(scale[first] - baseline)) / baseline
    return (abs(observed) > max(.52, (.023 + 1.6*noise)*np.median(distance[last]))
            and .48 < observed / expected < 1.70 and .56 < along / expected < 1.55)


@dataclass
class MotionEvidence:
    samples: deque = field(default_factory=deque)
    state: str = 'unknown'
    last_tick: float = -100.
    last_fit: float = -100.
    last_seen: float = -100.
    last_direct: float = -100.
    stop: float = 0.
    go: float = 0.
    disagreement: float = 0.
    anchor: object = None
    position: object = None
    correction: np.ndarray = field(default_factory=lambda: np.zeros(2))
    rate: np.ndarray = field(default_factory=lambda: np.zeros(2))
    gradient: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def observe(self, now, samples, direct, raw, velocity, heading, size):
        """Accumulate evidence once per exposure, irrespective of camera count."""
        self.samples.extend(samples)
        while self.samples and now - self.samples[0][0] > .84:
            self.samples.popleft()
        if direct:
            self.last_direct = now
        if not samples:
            return
        age = now - self.last_seen
        self.last_seen = now
        if self.anchor is not None:
            depth, width, side, extent = residual(
                np.asarray(samples), self.anchor.xy, self.anchor.axis, size)
            # Reacquiring a partially occluded car can change its apparent width.
            # A consistent change of bearing is stronger evidence of departure.
            scale = .25 + .005 * depth + .045 * width
            # A car pulling away along the optical axis mainly changes size.
            aspect = extent/(.32 + .12*np.maximum(width, 0.))
            cost = np.where(depth > 1., np.maximum(side/scale, aspect), 10.)
            self.disagreement = max(0., self.disagreement +
                                    min(.065, age) * (1. if min(cost) > 1. else -1.5))
        if len(self.samples) < 5 or now - self.last_fit < .063:
            return
        history = np.asarray(self.samples)
        estimate = hypotheses(history, size, heading, velocity)
        if estimate is None:
            return
        fixed, mobile = estimate
        step = min(.085, now - self.last_fit)
        self.last_fit = now
        speed = hypot(*velocity)
        fitted = hypot(*mobile.velocity)
        margin = fixed.loss - mobile.loss
        span = now - self.samples[0][0]
        # Both fits share a scale prior. Nearly collinear rays still need
        # an independent indication of motion from the size or range history.
        coherent = (fitted > 2.2 and speed > 1.5 and
                    mobile.velocity @ velocity > .48 * speed * fitted)
        moving = (coherent and (margin > .33 or
                  (speed > 6. and fitted > 4. and margin > .12)))
        # A better moving fit is insufficient when both rectangles fit
        # poorly. Overlap with another car often changes the measured width.
        clean = (mobile.transverse < .21 and mobile.width < .56
                 and .68 < mobile.height < 1.43 and .62 < mobile.ratio < 1.48)
        moving &= clean and (mobile.loss < 1.45 or margin > 1.9)
        stable = (speed < .5 and fitted < 1. and fixed.transverse < .1 and
                  (raw == 'stopped' or (fixed.sweep > 1. and fixed.loss < .7)))
        credible = ((fixed.sweep > 2.8 or stable) and .72 < fixed.height < 1.42 and
                    .59 < fixed.ratio < 1.55 and abs(fixed.z) < .86 and
                    fixed.loss < 2.6 and fixed.transverse < .26 and fixed.width < .66)
        stationary = (credible and span >= .23 and margin < .29 and
                      (speed < 4.8 or fitted < 3.4 or margin < -.15))
        if not stationary and credible and fixed.sweep > 5. and margin < .45:
            stationary = fitted < 2.8 or (speed < 2.5 and raw == 'stopped')
        radial = (direct and speed > 1.3 and fixed.sweep < 2.8 and
                  range_motion(history, size, heading, velocity))
        if radial:
            stationary = False
            moving = True
            self.disagreement = max(self.disagreement, self.go + step)
        if self.state == 'moving':
            stationary &= (speed < 2.5 or (fitted < 2.3 and speed < 4.5) or
                           (margin < -.20 and fixed.sweep > 9. and speed < 4.))
        if self.state == 'stopped':
            # Re-estimate the stationary centre after gaining parallax. An early
            # range estimate can be metres off even for a genuinely parked car.
            if stationary and fixed.transverse < .20:
                self.anchor = fixed
                self.disagreement = 0.
            moving &= radial or (self.disagreement > .08 and margin > .42 and
                       (fixed.transverse > .17 or fixed.loss > 1.95 or
                        (margin > .65 and fitted > 3.5)))
        if stationary:
            self.stop = min(.48, self.stop + step)
            self.go = max(0., self.go - step * 1.5)
        elif moving:
            self.go = min(.48, self.go + step)
            self.stop = max(0., self.stop - step * 1.5)
        else:
            self.stop = max(0., self.stop - step * .28)
            self.go = max(0., self.go - step * .28)
        if self.state == 'stopped':
            if moving and self.go > .30 and self.disagreement >= .22 and now-self.last_direct < .14:
                self.state = 'moving'
                self.anchor = None
                self.disagreement = self.stop = 0.
            elif (self.disagreement > .58 and margin > .28 and speed > 2.5
                  and not credible and now-self.last_direct < .15):
                self.state = 'unknown'
                self.anchor = None
                self.disagreement = self.stop = 0.
            return
        if now-self.last_direct > .16 and not (self.state == 'moving' and stationary and span > .6):
            return
        if self.stop >= (.30 if self.state == 'moving' else .14) and stationary:
            self.state, self.anchor = 'stopped', fixed
            self.disagreement = self.go = 0.
        elif moving:
            # Distant or occluded vehicles can appear to shift sideways as
            # more of the body becomes visible. Wait for sustained agreement
            # if either the short-term estimator or the silhouette is unsure.
            required = .14 if raw == 'moving' else .24
            if mobile.loss > 1.0 and mobile.width > .38:
                required = max(required, .34)
            if self.go >= required:
                self.state = 'moving'

    def refine(self, row, samples, size, now, capture, display):
        point, yaw = world_pose(row[5:8], capture)
        velocity = np.asarray(row[8:10])
        dt = now - self.last_tick
        self.last_tick = now
        self.observe(now, samples, not row[12], row[13], velocity, yaw, size)
        output = list(row)
        output[13] = self.state
        if self.state != 'stopped':
            self.correction *= exp(-dt/.15)
            if hypot(*self.correction) > .0001:
                output = translated(output, self.correction @ rot(capture[2]))
            return output
        # Filter the stationary body in the world frame. A prediction supplies
        # no new depth. A mask can still constrain position across the image.
        if self.position is not None and dt < .30:
            delta = point - self.position
            # Keep the existing measured trajectory, with a small, slowly
            # varying lateral correction from the mask edges.
            if samples:
                offsets = []
                for sample in samples:
                    _, normal, bias = sightline(sample, yaw, size)
                    err = bias - normal @ (point - sample[4:6])
                    offsets.append(normal * np.clip(err, -.90, .90))
                self.gradient += (1.-exp(-dt/.16)) * (np.mean(offsets, axis=0) - self.gradient)
            step = (delta + .65*self.gradient) * (1.-exp(-dt/.042))
            if row[12]:
                # No 3D fix. Hold if fully blind. A fresh mask can constrain
                # transverse drift but should not endorse a runaway trajectory.
                if samples:
                    step *= .18 / (1. + (hypot(*velocity)/3.)**4)
                else:
                    step[:] = 0.
            step /= (1. + (hypot(*step)/(dt*4.8))**4)**.25
            self.rate += (1.-exp(-dt/.04)) * (step / dt - self.rate)
            if row[12] and not samples:
                self.rate[:] = 0.
            self.correction = self.position + dt*self.rate - point
        else:
            self.correction.fill(0.)
            self.rate.fill(0.)
            self.gradient.fill(0.)
        point = point + self.correction
        output[2:10] = [round(float(v), 6) for v in
                        (*local_pose(point, yaw, display), *local_pose(point, yaw, capture), 0., 0.)]
        return output


class MotionBank:
    """One bank per drive. The 3D key survives changes of 2D camera and ID."""

    def __init__(self, models):
        self.models = models
        self.tracks = {}
        self.clock = -1.

    def step(self, now, ego, delay, rows, assigned, boxes, sizes):
        if now <= self.clock:
            raise ValueError('motion clock must increase')
        self.clock = now
        self.tracks = {k: tr for k, tr in self.tracks.items() if now-tr.last_tick < .7}
        capture, display = ego.pose(), ego.pose(delay)
        requests = defaultdict(list)
        for i, (row, refs) in enumerate(zip(rows, assigned, strict=True)):
            for cam, uid in refs:
                det = boxes[cam, uid]
                left, _, right, _ = det['box']
                # The apparent width of a car entering from the edge is often
                # biased even before its detector box reaches the image limit.
                margin = min(40., .85 * (right - left))
                if det['score'] >= .30 and min(left, 640 - right) >= margin:
                    requests[cam].append((i, det['box'], row[5:8]))
        samples = defaultdict(list)
        for camera in sorted(requests):
            for i, s in batch_samples(self.models[camera], requests[camera], capture, now):
                samples[i].append(s)
        trial = []
        for i, (row, size) in enumerate(zip(rows, sizes, strict=True)):
            key = tuple(row[:2])
            tr = self.tracks.setdefault(key, MotionEvidence())
            trial.append(tr.refine(row, samples[i], size, now, capture, display))
        # Retain the same set of identities and avoid introducing overlaps.
        adjusted = protect(rows, trial, sizes)
        result = []
        for src, correction, proposal in zip(rows, adjusted, trial):
            tr = self.tracks[tuple(src[:2])]
            out = list(correction)
            out[13] = proposal[13]
            xy, _ = world_pose(out[5:8], capture)
            if tr.state == 'stopped':
                out[8:10] = [0., 0.]
                tr.position = xy
                tr.correction = xy - world_pose(src[5:8], capture)[0]
            else:
                tr.position = None
            out[10:12] = [round(float(v), 6) for v in ego.relative(xy, out[8:10])[2:]]
            result.append(out)
        return result
