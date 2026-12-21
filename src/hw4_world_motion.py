"""World-space motion refinement for a causal, multi-camera vehicle replay.

One update per exposure per canonical body. A stationary hypothesis stores a
world anchor. A mobile one propagates speed, acceleration and turn rate until
the next image. Association, motion-state decisions, visibility and body
selection remain upstream. No part of this module uses a clip-wide fit.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from math import exp, hypot, isfinite

import numpy as np

from hw4_bearing_fit import sightline
from hw4_joint_footprints import protect, separation, translated
from hw4_track_visibility import collides
from hw4_stationary_fit import batch_samples
from hw4_vehicle_motion import angle, local_pose, rot, world_pose


def gain(dt, tau):
    return 1. - exp(-dt / tau)


def limit(v, magnitude):
    return v * (magnitude / max(magnitude, hypot(*v)))


def clamp(value, maximum):
    return max(-maximum, min(maximum, value))


def zero():
    return np.zeros(2)


def measurements(models, rows, assigned, boxes, capture, now):
    """Bearing constraints from the visible edges of unclipped bodies."""
    requests = defaultdict(list)
    for i, (row, refs) in enumerate(zip(rows, assigned, strict=True)):
        for camera, uid in refs:
            det = boxes[camera, uid]
            l, _, r, _ = det['box']
            if det['score'] >= .25 and min(l, 640.-r) >= min(.2*(r-l), 10.):
                requests[camera].append((i, det['box'], row[5:8]))
    samples = defaultdict(list)
    for camera in sorted(requests):
        for i, s in batch_samples(models[camera], requests[camera], capture, now):
            samples[i].append(s)
    return samples


def residuals(samples, point, yaw, size):
    """Signed distance to each calibrated centre ray, in metres."""
    for sample in samples:
        beam, normal, bias = sightline(sample, yaw, size)
        delta = point - sample[4:6]
        distance = beam @ delta
        if distance > 1.:
            yield normal, bias - normal @ delta, distance


class Parking:
    """Finite lifetime spatial prior from independent stationary triangulations."""
    def __init__(self):
        self.points = {}

    def suggest(self, key, capture, measured, now):
        # Local rows need at least three other bodies with enough parallax.
        right = rot(capture[2])[:, 0]
        pts = [pos for uid, (t, pos) in self.points.items()
               if t>=now-4. and uid != key]
        if len(pts)<3:
            return None
        offset = (np.array(pts)-measured) @ rot(capture[2])
        r = (measured-capture[:2])@right
        x, y = offset.T
        gate = (abs(y)<55.) & (abs(x)<max(2., abs(r)*.27))
        if gate.sum()<3:
            return None
        x, y = x[gate], y[gate]
        support = (np.abs(x[:, None]-x)<1.65)
        group = support[np.argmax(support.sum(1))]
        if group.sum()<3 or np.ptp(y[group]) < 6.:
            return None
        return right, float(np.median(x[group]))

    def commit(self, key, now, body):
        if body.estimate is None or body.state != 'stopped' or not body.window or body.window[-1][0] != now:
            return
        rows = np.asarray(body.window)
        if len(rows)<9:
            return
        n = rows[:, 1:3]
        if np.linalg.eigvalsh(n.T@n/len(n))[0] < .009:
            return
        if np.median(np.abs(n@body.estimate-rows[:, 3])) < .34:
            self.points[key]=(now, body.estimate.copy())


@dataclass
class Body:
    xy: np.ndarray
    yaw: float
    velocity: np.ndarray
    stamp: float
    state: str
    acceleration: float = 0.
    turn: float = 0.
    adjustment: np.ndarray = field(default_factory=zero)
    age: float = 0.
    window: list = field(default_factory=list)
    estimate: np.ndarray | None = None
    layout: tuple | None = None
    parked: bool = False

    def parallax(self, now, samples, size, measured):
        for sample in samples:
            _, n, offset = sightline(sample, self.yaw, size)
            self.window.append((now, *n, n @ sample[4:6]+offset))
        while self.window and now-self.window[0][0] > 1.1:
            self.window.pop(0)
        if len(self.window) < 4:
            self.estimate = None
            return
        if not samples:
            return
        rows = np.asarray(self.window)
        n, target = rows[:, 1:3], rows[:, 3]
        residual = target-n @ measured
        point = np.zeros(2)
        for _ in range(2):
            weights = np.minimum(1., .35 / (.01+abs(residual-n@point)))
            info = n.T * weights
            point = np.linalg.solve(info @ n + np.eye(2)*.022, info @ residual)
        self.estimate = measured + point

    def hold(self, dt, observed, direct, samples, size, eye):
        """Lock the centre in world coordinates inside an angular tolerance."""
        self.velocity = zero()
        self.acceleration = self.turn = 0.
        direction = observed-eye
        distance = max(1., hypot(*direction))
        beam = direction/distance
        side = np.array([beam[1], -beam[0]])
        cues = list(residuals(samples, observed, self.yaw, size))
        if not cues and not direct:
            self.adjustment.fill(0.)
            return
        shift = sum(n*clamp(r, 1.2) for n, r, d in cues) / max(1, len(cues))
        err = observed - self.xy + .94*shift
        across = side @ err
        radial = beam @ err
        if self.estimate is not None:
            delta = self.estimate - self.xy
            error = (delta-err) @ side
            trust = 1./(1. + (error/(.1+.008*distance))**2)
            radial += .34*trust*clamp(beam @ (delta-err), 2.8)
            across += .24*trust*error
        across -= clamp(across, .02+.0065*distance)
        if across == 0.:
            self.adjustment.fill(0.)
            return
        radial -= clamp(radial, .07+.034*distance)
        step = gain(dt, .065)*across*side
        if direct:
            step += gain(dt, .5)*radial*beam
        self.adjustment += gain(dt, .085)*(limit(step/dt, 3.5)-self.adjustment)
        self.xy += dt*self.adjustment

    def accepts(self, samples, target, yaw, size):
        """Does the apparent width relative to height support this axis?"""
        for sample in samples:
            beam, _, _ = sightline(sample, yaw, size)
            width = 2.*abs(np.sin(.5*angle(sample[7]-sample[6])))
            height = sample[8] - sample[9]
            distance = (target-sample[4:6]) @ beam
            if width < .01 or height < .01 or distance < 3.:
                continue
            def mismatch(theta):
                side, forward = abs(beam @ rot(theta))
                w = .94*(size[0]*forward+size[1]*side)
                h = size[2] + .5*height*(size[0]*side+size[1]*forward)
                return abs(width*distance-w) + .6*abs(height*distance-h)
            if mismatch(yaw) < min(1.35, mismatch(self.yaw) + .12):
                return True
        return False

    def guide(self, observed, samples, eye):
        """Soft range prior only. Never attach an ID or decide motion from a row."""
        if self.layout is None:
            return observed
        right, value = self.layout
        offset = value - right @ observed
        eye = samples[-1][4:6] if samples else eye
        beam = observed - eye
        beam /= max(1., hypot(*beam))
        dot = beam @ right
        if abs(dot) < .32:
            return observed
        depth = offset/dot
        if abs(depth) > .36*hypot(*(observed-eye)):
            return observed
        return observed + .60 * depth * beam

    def predict(self, dt):
        """Short coordinated turn with damped longitudinal acceleration."""
        dtheta = self.turn * dt
        speed = hypot(*self.velocity)
        unit = self.velocity / max(.5, speed)
        change = max(-speed, self.acceleration * dt)
        self.xy += dt * (rot(.5 * dtheta) @ (self.velocity + .5 * change * unit))
        self.velocity = rot(dtheta) @ (self.velocity + change * unit)
        self.yaw = angle(self.yaw + dtheta)
        self.acceleration *= exp(-dt/.35)
        self.turn *= exp(-dt/.4)

    def travel(self, dt, observed, heading, measured_v, direct, samples, size, eye, moving):
        """Position-velocity observer with a damped acceleration and turn prior."""
        if self.state == 'stopped':
            self.velocity = measured_v.copy() if direct else zero()
            self.adjustment.fill(0.)
        self.predict(dt)
        if direct:
            error = clamp(angle(heading - self.yaw), .35)
            self.yaw = angle(self.yaw + gain(dt, .13)*error)
            if moving and hypot(*measured_v) > 1.5:
                self.turn = clamp(self.turn + (gain(dt, .27)**2/dt)*error, .65)
            else:
                self.turn = 0.
        prior = self.velocity.copy()
        speed = hypot(*self.velocity)
        if direct:
            dv = limit(measured_v - self.velocity, 20.)
            if moving and speed > 2.:
                self.acceleration = clamp(self.acceleration + (gain(dt, .36)**2/dt)*(dv @ self.velocity)/speed, 5.)
            # New fast tracks start with an uncertain speed. Retaining that
            # initial velocity too long forces a large position catch-up at
            # the next camera. Let a fresh estimate correct it sooner.
            normal = .2 if moving else .085
            rate = .022 + (normal - .022)/(1. + (hypot(*dv)/3.5)**2)
            step = gain(dt, rate)*dv
            if moving and self.age > .55:
                # Bound the measurement update once the velocity has settled.
                # The 24 m/s^2 cap is an innovation limit, not a tyre model.
                step = limit(step, 24.*dt)
            self.velocity += step
        if moving and speed > 3.:
            side = rot(self.yaw)[:, 0]
            self.velocity -= side * gain(dt, .35) * clamp(side @ self.velocity, 1.2)
        # Account for the viewing geometry. Longitudinal errors are well
        # observed from the side, where a depth glitch can displace a car
        # across its lane. A clear front or rear edge constrains lateral offset.
        if direct or samples:
            err = limit(observed - self.xy, 3.)
            side, along = rot(self.yaw).T
            rays = list(residuals(samples, observed, self.yaw, size))
            if rays:
                # When more than one camera sees this track, a partial side
                # silhouette can pull against a full front/rear observation.
                if len(rays) > 1:
                    rays = [(n, r/(1.+(r/(.08+.021*d))**2), d) for n, r, d in rays]
                shift = sum(n * clamp(r, .9) for n, r, d in rays)/len(rays)
                # The upstream estimate is a prior during a 3D coast.
                # Only the component across a measured ray gets an image update.
                err += (.28 if moving else .36)*shift
                lateral = sum((n @ side)**2 for n, r, d in rays)/len(rays)
            else:
                beam = observed-eye
                lateral = (beam @ along)**2 / max(1., beam @ beam)
            cross = err @ side
            long = err @ along
            tx = .60 - .24*lateral if moving else .30 - .14*lateral
            ty = .20 if moving else .048 + .031*lateral
            rate = (gain(dt, tx)*cross*side + gain(dt, ty)*long*along)/dt
            if moving and rays:
                # When the prediction and the visible centre have separated,
                # use observed angular support as a bound on position lag.
                press = zero()
                for n, r, d in rays:
                    residual = n @ (observed - self.xy) + .7*r
                    margin = .022 + .012*d
                    y = n @ along
                    axis = (n+12.*y*along)/(1.+12.*y*y)
                    pressure = residual - clamp(residual, margin)
                    # Suppress contradictory bearings at a handoff.
                    press += axis * (pressure / (1.+(abs(pressure)/(.035*d+.5))**2))
                rate += limit(press/len(rays), 1.) * gain(dt, .12)/dt
            self.adjustment += gain(dt, .066 if moving else .042)*(rate-self.adjustment)
            if moving and direct:
                self.velocity += gain(dt, .42)*limit(self.adjustment, 3.5)
        else:
            self.adjustment *= exp(-dt/.08)
        self.xy += dt*(self.adjustment+.5*(self.velocity-prior))

    def update(self, now, row, observed, heading, samples, size, capture):
        dt = now - self.stamp
        self.stamp = now
        self.age += dt
        if row[13] != 'moving':
            self.parallax(now, samples, size, observed)
        else:
            self.window.clear()
            self.estimate = None
        if row[13] == 'stopped':
            if self.state != 'stopped':
                self.adjustment.fill(0.)
            self.hold(dt, observed, not row[12], samples, size, capture[:2])
        else:
            self.travel(dt, observed, heading, np.asarray(row[8:10]), not row[12],
                        samples, size, capture[:2], row[13] == 'moving')
        self.state = row[13]

    def pack(self, row, capture, display, delay):
        # Do not feed the extrapolated display pose into the next update.
        velocity = self.velocity if self.state == 'stopped' else self.velocity + self.adjustment
        shown = local_pose(self.xy + delay*velocity, self.yaw, display)
        sensed = local_pose(self.xy, self.yaw, capture)
        out = list(row)
        out[2:10] = [round(float(x), 6) for x in (*shown, *sensed, *self.velocity)]
        return out


def along_ray(row, other, size, other_size, ray):
    """Offsets along the viewing direction that just separate two boxes.

    Intersect the overlap intervals on both rectangles' local axes. A
    displacement in the capture frame rotates with the ego at display time.
    """
    a, b = rot(row[7]), rot(other[7])
    axes = np.column_stack((a, b))
    extent = .41 * (size[:2] @ abs(a.T @ axes) + other_size[:2] @ abs(b.T @ axes))
    rate = ray @ axes
    valid = np.abs(rate) > 1.e-6
    if not valid.any():
        return
    for offset in (np.subtract(row[5:7], other[5:7]),
                   np.subtract(row[2:4], other[2:4]) @ rot(row[4] - row[7])):
        projected = offset @ axes
        if np.any(np.abs(projected[~valid]) >= extent[~valid]):
            continue
        left = (-extent[valid] - projected[valid]) / rate[valid]
        right = (extent[valid] - projected[valid]) / rate[valid]
        low, high = np.minimum(left, right).max(), np.maximum(left, right).min()
        if low < high:
            for distance in (low - .001, high + .001):
                if abs(distance) <= size[1]:
                    yield distance * ray


def admit(rows, trial, sizes, arrivals):
    """A newly visible car must not dislodge an established neighbour.

    Try the unadjusted range and the closest separating move first. For
    tightly packed rows prefer a displacement along the camera direction.
    Both clocks must be feasible. Do not suppress any observation.
    """
    out = list(trial)
    fixed = [i for i, new in enumerate(arrivals) if not new]
    for i, new in enumerate(arrivals):
        if not new:
            continue
        row = trial[i]
        allowed = [j for j in fixed
                   if not collides(rows[i], sizes[i], rows[j], sizes[j])]

        def conflicts(proposal):
            return [j for j in allowed
                    if collides(proposal, sizes[i], out[j], sizes[j])]

        bad = conflicts(row)
        if bad:
            size = sizes[i]
            ray = np.array(row[5:7], float)
            ray /= max(.01, hypot(*ray))
            normal = np.array([ray[1], -ray[0]])
            moves = [separation(row, out[j], sizes[i], sizes[j]) for j in bad]
            moves.append(np.subtract(rows[i][5:7], row[5:7]))
            # Ray alternatives are only needed for rare multi-body conflicts.
            for j in allowed:
                if hypot(*np.subtract(row[5:7], out[j][5:7])) <= size[1] + sizes[j][1]:
                    moves.extend(along_ray(row, out[j], size, sizes[j], ray))
            moves.sort(key=lambda v: hypot(*v) + 1.2 * abs(normal @ v))
            for move in moves:
                proposal = translated(row, move)
                if not conflicts(proposal):
                    out[i] = proposal
                    break
        fixed.append(i)
    return out


def resolve(rows, trial, sizes, weights):
    """Move new arrivals first to preserve previously established anchors."""
    out = list(trial)
    radii = [.5*hypot(*s[:2]) for s in sizes]
    for _ in range(12):
        changed = False
        for i in range(len(out)):
            for j in range(i):
                a, b = out[i], out[j]
                if (abs(a[5]-b[5]) > radii[i]+radii[j] and
                        abs(a[2]-b[2]) > radii[i]+radii[j]):
                    continue
                if not collides(a, sizes[i], b, sizes[j]) or collides(rows[i], sizes[i], rows[j], sizes[j]):
                    continue
                changed = True
                step = separation(a, b, sizes[i], sizes[j])
                total = weights[i] + weights[j]
                first = weights[i]/total if total else .5
                out[i] = translated(a, first * step)
                out[j] = translated(b, (first-1.) * step)
        if not changed:
            return out
    return protect(rows, out, sizes)


class WorldMotionBank:
    """Keep a single causal motion state across camera and detector IDs."""

    def __init__(self, models):
        self.models = models
        self.parking = Parking()
        self.tracks = {}
        self.clock = -float('inf')

    def step(self, now, ego, delay, rows, assigned, boxes, sizes):
        if not isfinite(delay) or not 0. <= delay <= .5:
            raise ValueError('invalid sensor to display delay')
        if len(rows) != len({r[0] for r in rows}):
            raise ValueError('duplicate canonical body in exposure')
        if not isfinite(now) or now <= self.clock:
            raise ValueError('world motion clock must increase')
        if not len(rows) == len(assigned) == len(sizes):
            raise ValueError('invalid measurement count')
        if rows and not np.isfinite([r[2:12] for r in rows]).all():
            raise ValueError('invalid vehicle pose')
        self.clock = now
        self.tracks = {k: v for k, v in self.tracks.items() if now - v.stamp <= .5}
        capture, display = ego.pose(), ego.pose(delay)
        self.parking.points = {k: pt for k, pt in self.parking.points.items() if now-pt[0]<4.}
        cues = measurements(self.models, rows, assigned, boxes, capture, now)
        trial = []
        for i, (row, size) in enumerate(zip(rows, sizes, strict=True)):
            key = tuple(row[:2])
            measured, heading = world_pose(row[5:8], capture)
            b = self.tracks.get(key)
            if b is None:
                velocity = zero() if row[13] == 'stopped' else np.asarray(row[8:10], dtype=float)
                b = self.tracks[key] = Body(measured, heading, velocity, now, row[13])
                # Infer a cross-row axis only at birth, with silhouette support.
                if row[13] != 'moving' and hypot(*velocity) < 3.:
                    layout = self.parking.suggest(key, capture, measured, now)
                    if layout is not None:
                        normal, offset = layout
                        b.layout = normal, offset + normal @ measured
                        b.xy = b.guide(measured, cues[i], capture[:2])
                        sign = np.sign(normal @ (measured-capture[:2]))
                        proposal = angle(capture[2] - sign*np.pi/2)
                        # An unoriented silhouette cannot distinguish front
                        # from rear. Face a supported cross-row axis inwards.
                        if b.accepts(cues[i], b.xy, proposal, size):
                            b.yaw = proposal
                            b.parked = True
            else:
                if row[13] == 'moving':
                    self.parking.points.pop(key, None)
                    b.layout, b.parked = None, False
                elif (b.layout is None and b.age < 2.5 and row[13] == 'stopped'
                      and hypot(*b.velocity) < .8):
                    # A row may become measurable after the car first appears.
                    # Use it as a bounded range cue, never as a new heading.
                    layout = self.parking.suggest(key, capture, measured, now)
                    if layout is not None:
                        normal, offset = layout
                        if abs(offset) < .18*hypot(*(measured-capture[:2])):
                            b.layout = normal, offset + normal @ measured
                if b.parked:
                    heading = b.yaw
                estimate = b.guide(measured, cues[i], capture[:2])
                b.update(now, row, estimate, heading, cues[i], size, capture)
            trial.append(b.pack(row, capture, display, delay))
        for row in rows:
            key = tuple(row[:2])
            self.parking.commit(key, now, self.tracks[key])
        result = []
        weights = []
        for i, r in enumerate(rows):
            b = self.tracks[tuple(r[:2])]
            weight = (.14 if r[13] == 'stopped' else 1.) * (1.5 if r[12] else 1.)
            weight += 25.*exp(-b.age/.045)
            # A blind stopped car cannot provide evidence for moving its anchor.
            if b.age and r[13] == 'stopped' and r[12] and not cues[i]:
                weight = 0.
            weights.append(weight)
        trial = admit(rows, trial, sizes, [self.tracks[tuple(r[:2])].age == 0. for r in rows])
        for proposal, row, checked in zip(trial, rows, resolve(rows, trial, sizes, weights), strict=True):
            b = self.tracks[tuple(row[:2])]
            out = list(checked)
            pos = world_pose(out[5:8], capture)[0]
            if proposal != checked or b.age == 0.:
                b.xy, b.yaw = world_pose(out[5:8], capture)
            out[10:12] = [round(float(x), 6) for x in ego.relative(pos, out[8:10])[2:]]
            result.append(out)
        return result
