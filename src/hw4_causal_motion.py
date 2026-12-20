"""Streaming motion estimates on top of the visibility-preserving vehicle tracks.

Coordinates are metres in a local map, yaw clockwise from +y. Inputs are the
current clock packet, locked dimensions, observed image boxes and stage-A
poses. The session has no reference to the replay, trajectory labels, future
masks or offline stationary fits. Keep this separate from view interpolation.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import exp, hypot, radians, tanh

import numpy as np

from hw4_bearing_fit import bearing_innovation, hypotheses, sightline
from hw4_stationary_fit import batch_samples, residual, sample
from hw4_vehicle_motion import angle, local_pose, rot, world_pose


def saturate(x):
    return max(0.0, min(1.0, x))


def bounded(v, length):
    return v * min(1.0, length / max(1.0e-9, hypot(*v)))


def blend(dt, tau):
    return 1.0 - exp(-dt / tau)


@dataclass
class StopTest:
    """Test a world-fixed rectangle against recent and incoming mask edges.

    A moving car approaching along the road can produce a plausible stationary
    triangulation with an implausibly short range. Test its scale, ground
    contact and both sides, not only transverse parallax. Once confirmed,
    challenge the anchor with new observations before admitting another fit.
    """

    samples: deque = field(default_factory=deque)
    anchor: object = None
    moving: object = None
    last_try: float = -1.0
    trust: float = 0.0
    reject: float = 0.0
    current: float = 0.0
    stamp: float = -1.0
    verified: float = -1.0

    @staticmethod
    def credible(fit, moving, speed):
        scale = 0.84 <= fit.height <= 1.39 and abs(fit.z) < 0.83 and 0.67 <= fit.ratio <= 1.42
        shape = fit.transverse < 0.33 and fit.width < 0.63 and fit.loss < 2.25
        parallax = fit.sweep >= 4.0
        plausible = speed < 4.6 and fit.loss < moving.loss + 0.32
        # Translation must not explain the measured shape and ground contact
        # better. A large baseline alone is insufficient for this decision.
        return (
            scale
            and shape
            and parallax
            and (
                plausible
                or (
                    speed < 11.0
                    and fit.loss < moving.loss + 0.08
                    and fit.height > 0.89
                    and fit.ratio > 0.74
                )
            )
        )

    def update(self, obs, size, now, velocity, yaw):
        self.samples.extend(obs)
        while self.samples and self.samples[0][0] < now - 1.05:
            self.samples.popleft()
        if not obs:
            return
        dt = min(0.07, max(0.01, now - self.stamp))
        self.stamp = now
        speed = hypot(*velocity)
        if self.anchor is not None:
            sol = self.anchor
            dep, width, side, extent = residual(np.asarray(obs), sol.xy, sol.axis, size)
            score = np.maximum(side / (0.23 + 0.075 * width), extent / (0.55 + 0.19 * width))
            self.current = float(np.min(np.where(dep > 1.0, score, 10.0)))
            # A departing vehicle can move almost along the camera ray.
            # Let a new translating fit challenge even an excellent old edge.
            if speed > 3.6 and now - self.last_try >= 0.08:
                fit = hypotheses(np.asarray(self.samples), size, yaw, velocity)
                if fit:
                    fixed, mobile = fit
                    self.last_try = now
                    if self.credible(fixed, mobile, speed):
                        self.verified = now
                    if (
                        mobile.loss + 0.2 < fixed.loss
                        and mobile.velocity @ velocity > 0.5 * speed * speed
                        and mobile.spread < 2.0
                    ):
                        self.reject += 0.12
            if self.current > 1.0:
                self.reject += (
                    dt * min(2.5, self.current) * (0.15 if now - self.verified < 0.16 else 1.0)
                )
            else:
                self.reject = max(0.0, self.reject - (0.6 if speed > 3.6 else 2.0) * dt)
            if self.reject < 0.20:
                return
            self.anchor = self.moving = None
            self.trust = 0.0
            self.samples.clear()
            self.samples.extend(obs)
            self.reject = 0.0
            self.last_try = now
            return
        if now - self.last_try < 0.07:
            return
        estimates = hypotheses(np.asarray(self.samples), size, yaw, velocity)
        if estimates is None:
            return
        span = min(0.1, now - self.last_try)
        self.last_try = now
        fit, self.moving = estimates
        if self.credible(fit, self.moving, speed):
            self.trust = min(1.0, self.trust + span * 4.6)
            if self.trust >= 0.65:
                self.verified = now
                self.anchor = fit
                self.reject = self.current = 0.0
        else:
            self.trust = max(0.0, self.trust - span * 5.0)


@dataclass
class State:
    time: float
    xy: np.ndarray
    velocity: np.ndarray
    yaw: float
    size: tuple
    status: str
    stop: StopTest = field(default_factory=StopTest)
    confidence: float = 0.0
    dt: float = 0.0
    feedback: np.ndarray = field(default_factory=lambda: np.zeros(2))
    stopped_source: np.ndarray | None = None

    def predict(self, now):
        """No measurement update on an autoregressive or gap-filled pose."""
        self.dt = now - self.time
        self.xy = self.xy + self.dt * (self.velocity + self.feedback)
        self.feedback *= exp(-self.dt / 0.18)
        self.time = now

    def correct(self, row, position, yaw, now, samples, stationary=True, hint=None):
        dt = min(1 / 18, self.dt)
        velocity = np.asarray(row[8:10])
        distance = hypot(*row[5:7])
        if stationary:
            self.stop.update(samples, self.size, now, velocity, self.yaw)
        lock = self.stop.anchor
        if dt <= 1.0e-7:
            if hint is not None:
                self.confidence = 0.5
            return
        # Unknown velocity and zero velocity are different hypotheses.
        speed = hypot(*velocity)
        near = 1.0 - saturate((distance - 8.0) / 13.0)
        slow = (1.0 - saturate((speed - 1.7) / 5.0)) * (1.0 - near)
        neighbour = 0.0
        if hint is not None:
            # A coherent line of stationary tracks can disambiguate an
            # apparent breakout in a low-parallax, noisy range estimate.
            neighbour = 0.62 * saturate(1.0 - speed / 13.0)
            if self.stop.trust > 0.2:
                neighbour += 0.32
        weight = max(0.91 * slow, self.stop.trust, neighbour)
        self.confidence += blend(dt, 0.09) * ((weight if lock is None else 1.0) - self.confidence)
        self.status = 'stopped' if lock is not None else row[13]
        if lock is None:
            steering = 0.28 + 0.72 * saturate(speed / 4.0)
            dyaw = angle(yaw - self.yaw)
            turn = radians(14.0 + 25.0 * near) * dt
            gain = blend(dt, (0.29 - 0.13 * near) / steering)
            self.yaw = angle(self.yaw + max(-turn, min(turn, dyaw * gain)))

        # Use measured speed to follow a moving vehicle without the delay of
        # an additional position-only low-pass filter. In uncertain periods
        # use a smaller fraction of an isolated, low-speed range estimate.
        target = velocity * (1.0 - self.confidence) if lock is None else np.zeros(2)
        fit = self.stop.moving
        if fit and now - self.stop.last_try < 0.16 and fit.loss < 2.4 and lock is None:
            gain = 0.22 * saturate(1.5 - 0.4 * fit.spread)
            target += gain * (1.0 - self.confidence) * bounded(fit.velocity - velocity, 5.0)
        self.xy += 0.55 * dt * (target - self.velocity)
        self.velocity = target
        axes = rot(self.yaw)
        error = position - self.xy
        # Less tolerance for lateral slip than longitudinal changes. Use
        # the same metric to distribute a camera bearing innovation.
        drive = (error @ axes) * np.array([1.35 + 5.0 * near, 6.0 + 4.0 * near])
        drive = (1.0 - 0.92 * self.confidence) * (axes @ drive)
        if hint is not None and self.confidence > 0.4:
            trust = saturate((self.confidence - 0.4) * 1.5)
            drive = (1.0 - trust) * drive + trust * bounded(hint - self.xy, 0.85)
        if samples:
            corrections = []
        for obs in samples:
            beam, n, offset = sightline(obs, self.yaw, self.size)
            side = offset - n @ (self.xy - obs[4:6])
            # For a head-on view, a lateral ray is already constrained by
            # the previous wheel/box solution. Avoid shaking a steady pose
            # because of one-pixel bounding-box changes.
            frontal = saturate((abs(beam @ axes[:, 1]) - 0.76) / 0.23)
            trust = 0.94 - 0.72 * frontal
            side = trust * side + (1.0 - trust) * (error @ n)
            projection = axes @ ((n @ axes) * [0.18 + 0.75 * self.confidence + 0.22 * near, 1.0])
            if lock is not None:
                drive = bounded(lock.xy - self.xy, 0.75)
                side = side - max(-0.23, min(0.23, side))
            correction = (16.0 - 12.0 * frontal) * side - n @ drive
            corrections.append(correction * projection / (projection @ n))
        if samples:
            # Simultaneous silhouettes already share a joint centre. Use
            # their mean correction without switching to the wider box.
            drive += sum(corrections) / (len(samples) ** 2)
        drive = bounded(drive, 9.0 + 5.0 * near)
        response = blend(dt, 0.053 - 0.022 * near)
        dv = response * (drive - self.feedback)
        self.feedback += dv
        self.xy += 0.84 * dt * dv

    def pack(self, row, capture):
        cap = local_pose(self.xy, self.yaw, capture)
        speed = self.velocity + 0.76 * self.feedback
        result = list(row)
        result[5:10] = [*cap, *speed]
        result[13] = self.status
        return result


class Pending:
    """Keep a short history of complete 2D silhouettes preceding a 3D birth.

    Do not reuse a camera ID that was owned by another vehicle or bridge a
    long absence. No backfilling: all poses before acquisition are immutable.
    """

    def __init__(self):
        self.rows = {}

    def step(self, images, capture, now, births, models, lifetimes):
        prior = defaultdict(list)
        self.rows = {key: q for key, q in self.rows.items() if now - q[-1][0] <= 0.14}
        for cam, dets in images.items():
            for det in dets:
                key = cam, det['id']
                owner = det['track_id']
                identity = (owner, lifetimes.get(owner)) if owner is not None else None
                q = self.rows.get(key)
                # The camera track may already have an ID before a 3D
                # lifetime is allocated. An unknown lifetime is compatible
                # with its first assignment, but two known ones must match.
                if (
                    identity is not None
                    and q
                    and any(
                        old is not None
                        and (
                            old[0] != owner
                            or (
                                old[1] is not None
                                and identity[1] is not None
                                and old[1] != identity[1]
                            )
                        )
                        for _, _, _, old in q
                    )
                ):
                    self.rows.pop(key, None)
                    q = None
                if owner in births and q and det['score'] >= 0.34:
                    row = births[owner]
                    xy, yaw = world_pose(row[5:8], capture)
                    for t, past, box, _ in q:
                        if now - t > 0.65:
                            continue
                        p = local_pose(xy + (t - now) * np.asarray(row[8:10]), yaw, past)
                        s = sample(models[cam], box, past, p, t)
                        if s is not None:
                            prior[owner].append(s)
                if det['score'] >= 0.34:
                    if not q:
                        self.rows[key] = q = deque(maxlen=20)
                    q.append((now, capture, det['box'], identity))
        return prior


def weight(radius, size):
    # The existing wheel-contact solution matters most within two car
    # lengths. Gradually hand over at smaller apparent angular sizes.
    reach = max(9.0, 2.0 * size[1])
    u = saturate((radius - reach) / 8.0)
    return u * u * (3.0 - 2.0 * u)


def supported(row, track, previous, ego, delay, obs, capture, display, now):
    size = track.size
    x, y = row[5:7]
    r = hypot(x, y)
    gain = weight(r, size)
    # Range on a head-on, well-centred track is harder to infer from
    # parallax. Keep the strong contact prior and only trim lateral noise.
    frontal = saturate((abs(y) / max(0.1, r) - 0.79) / 0.19)
    rapid = saturate((hypot(*row[8:10]) - 8.0) / 11.0)
    gain *= (1.0 - 0.60 * frontal) * (1.0 - 0.25 * rapid)
    if not gain:
        return list(row)
    # When both vehicles have stopped there is no new translational
    # parallax. Preserve the last accepted world position under small mask
    # changes. Release immediately on an observed departure or range jump.
    queue = abs(ego.speed) < 0.15 and row[13] == 'stopped' and hypot(*row[8:10]) < 1.0e-5
    previous_source = track.stopped_source
    track.stopped_source = world_pose(row[5:8], capture)[0] if queue else None
    if queue and previous is None:
        return list(row)
    beam = np.array([x, y]) / r
    across = np.array([beam[1], -beam[0]])
    new = track.pack(row, capture)
    diff = np.subtract(new[5:7], row[5:7])

    def soft(a, width):
        return width * tanh(a / width)

    rad = soft(diff @ beam, 0.24 + 0.17 * r)
    side = soft(diff @ across, 0.07 + 0.019 * r)
    displacement = gain * (rad * beam + side * across)
    for s in obs:
        _, normal, bias = sightline(s, s[3], size)
        p = normal @ rot(ego.yaw)
        err = bias - normal @ np.subtract(s[1:3], s[4:6])
        revised = err - p @ displacement
        margin = hypot(err, 0.055 + 0.006 * r)
        displacement += 0.38 * p * (revised - max(-margin, min(margin, revised)))
    out = list(new)
    out[5:7] = row[5:7] + displacement
    out[7] = angle(row[7] + gain * angle(new[7] - row[7]))
    trust = 0.57 + 0.38 * saturate((hypot(*row[8:10]) - 3.0) / 5.0)
    out[8:10] = [a + gain * trust * (b - a) for a, b in zip(row[8:10], new[8:10])]
    if out[13] == 'stopped':
        out[8:10] = [0.0, 0.0]
    point, facing = world_pose(out[5:8], capture)
    correction = bearing_innovation(
        track.stop.samples, size, point, facing, np.array(out[8:10]), now
    )
    if correction is not None:
        axis, offset, rate, certainty = correction
        stopped = out[13] == 'stopped'
        fraction = 0.78 if stopped else 0.18
        point += certainty * saturate((r - 9.0) / 7.0) * fraction * soft(offset, 0.4) * axis
        out[5:7] = local_pose(point, facing, capture)[:2]
        if not stopped and hypot(*out[8:10]) > 0.0:
            innovation = rate + 2.5 * offset * (1.0 - fraction)
            out[8:10] = np.array(out[8:10]) + axis * (certainty * 0.5) * soft(innovation, 4.0)
    if previous is not None:
        # Resolve the public capture pose to the same precision at each step.
        out[5:10] = [round(float(x), 6) for x in out[5:10]]
        point, facing = world_pose(out[5:8], capture)
        reconcile_position(out, point, facing, previous, track.confidence, size, capture, now)
    if queue and out[13] == 'stopped':
        prior_time, prior_xy, prior_velocity = previous
        if (
            previous_source is not None
            and hypot(*(track.stopped_source - previous_source)) < 0.001
            and now - prior_time < 0.12
            and hypot(*prior_velocity) < 1.0e-5
            and hypot(*(point - prior_xy)) < 0.25
        ):
            point = prior_xy
            out[5:7] = local_pose(point, facing, capture)[:2]
    out[10:12] = ego.relative(point, out[8:10])[2:]
    # Derive the display pose from the same corrected capture state.
    out[2:5] = local_pose(point + delay * np.array(out[8:10]), facing, display)
    out[2:12] = [round(float(x), 6) for x in out[2:12]]
    return out


def reconcile_position(row, point, yaw, prior, confidence, size, capture, now):
    """Reconcile the current estimate with the previous accepted pose.

    Range from one camera is noisy. When motion evidence is weak, resist
    range changes for longer than angular changes. Fast movers retain
    their integrated velocity. The exponential response is continuous in
    elapsed time, and never creates a track or extends its visibility.
    """
    last_time, previous, last_velocity = prior
    dt = now - last_time
    distance = hypot(*row[5:7])
    reach = weight(distance, size)
    if not 0 < dt < 0.12 or not reach:
        return

    velocity = np.array(row[8:10], dtype=float)
    stopped = row[13] == 'stopped'
    rest = saturate((confidence - 0.32) / 0.5) * saturate(1.5 - hypot(*velocity) / 5.0)
    if stopped:
        rest = 1.0
    predicted = previous + dt * (last_velocity + velocity) * 0.5 * (1.0 - rest)
    residual = point - predicted
    beam = (point - capture[:2]) / distance
    normal = np.array([beam[1], -beam[0]])
    # A bounded correction lets a strong new measurement win during a
    # departure. The filter must not keep an old position indefinitely.
    width = 0.08 + 0.008 * distance + rest * 0.004 * distance
    depth = 0.9 + 2.0 * rest
    across = width * tanh((normal @ residual) / width)
    along = depth * tanh((beam @ residual) / depth)
    lateral_gain = reach * exp(-dt / (0.14 + 0.045 * rest))
    depth_gain = reach * exp(-dt / (0.14 + rest))
    shift = lateral_gain * normal * across + depth_gain * beam * along
    point -= shift
    if not stopped:
        # Include a bounded catch-up component in the next prediction.
        velocity += 2.7 * shift
    row[5:8] = local_pose(point, yaw, capture)
    row[8:10] = velocity


def protect(rows, proposed, sizes):
    """Do not introduce footprint overlaps at either clock. Interpolate
    neighbouring poses back towards their accepted observations. Every pass
    is monotone, and the original paired poses are a feasible fallback.
    """
    from hw4_track_visibility import collides

    radii = [0.5 * hypot(*s[:2]) for s in sizes]
    n = len(rows)
    gains = [1.0] * n
    out = proposed.copy()

    def mix(i, g):
        a, b = rows[i], proposed[i]
        if g == 0.0:
            return a
        q = list(b)
        for j in range(2, 12):
            if j in (4, 7):
                q[j] = round(angle(a[j] + g * angle(b[j] - a[j])), 6)
            else:
                q[j] = round(a[j] + g * (b[j] - a[j]), 6)
        if q[13] == 'stopped' and hypot(*q[8:10]) > 0.00001:
            q[13] = 'unknown'
        return q

    def hit(i, j, a, b):
        return collides(a, sizes[i], b, sizes[j])

    for attempt in range(5):
        dirty = False
        for i in range(n):
            for j in range(i):
                r = radii[i] + radii[j]
                if abs(out[i][2] - out[j][2]) > r + 1.0 and abs(out[i][5] - out[j][5]) > r + 1.0:
                    continue
                if not hit(i, j, out[i], out[j]) or hit(i, j, rows[i], rows[j]):
                    continue
                dirty = True
                best = (0.0, 0.0, 0.0)
                if attempt < 3:
                    for fa, fb in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
                        lo, hi = 0.0, 1.0
                        if hit(i, j, mix(i, gains[i] * (1.0 - fa)), mix(j, gains[j] * (1.0 - fb))):
                            continue
                        for _ in range(6):
                            x = (lo + hi) / 2
                            ai = mix(i, gains[i] * (1.0 - x * fa))
                            bj = mix(j, gains[j] * (1.0 - x * fb))
                            if hit(i, j, ai, bj):
                                lo = x
                            else:
                                hi = x
                        u, v = gains[i] * (1.0 - hi * fa), gains[j] * (1.0 - hi * fb)
                        quality = u * (1.0 - 0.5 * rows[i][12]) + v * (1.0 - 0.5 * rows[j][12])
                        best = max(best, (quality, u, v))
                _, gains[i], gains[j] = best
                out[i], out[j] = mix(i, gains[i]), mix(j, gains[j])
        if not dirty:
            return out
    return rows


def seed_range(point, yaw, size, views):
    """Initial range from body height and the current ground-contact ray.
    Keep measured wheel-supported and head-on centres. For an oblique,
    distant silhouette, allow a range correction before velocity is known.
    """
    if len(views) != 1:
        return point
    obs = views[0]
    eye = np.asarray(obs[4:6])
    beam, _, _ = sightline(obs, yaw, size)
    depth = (point - eye) @ beam
    if depth < 18.0 or obs[8] <= obs[9] or obs[9] >= 0.0:
        return point
    side = abs(beam @ rot(yaw)[:, 0])
    gain = saturate((side - 0.22) / 0.35) * saturate((depth - 18.0) / 10.0)
    extent = 0.37 * (size[0] + size[1])
    height = size[2] / (obs[8] - obs[9]) + extent
    contact = -obs[10] / obs[9] + extent
    shift = 0.58 * (height - depth) + 0.17 * (contact - depth)
    return point + beam * gain * max(-0.2 * depth, min(0.2 * depth, shift))


class LocalRow:
    """Causal cue from neighbouring stationary cars. A heading-compatible
    line requires different IDs, a non-trivial separation and agreement of
    their world centres. This only informs initial range and stop confidence.
    """

    def __init__(self):
        self.anchors = {}

    def remember(self, tracks, now):
        for key, tr in tracks.items():
            fit = tr.stop.anchor
            if fit is None:
                self.anchors.pop(key, None)
            elif fit.loss < 1.7 and tr.stop.current <= 1.0 and fit.sweep >= 6.0:
                self.anchors[key] = (tr.stop.stamp, fit.xy)
        self.anchors = {key: a for key, a in self.anchors.items() if now - a[0] < 3.0}

    def suggest(self, key, xy, obs, ego):
        if len(self.anchors) < 2 or len(obs) != 1:
            return None
        eye = obs[0][4:6]
        normal = rot(ego.yaw)[:, 0]
        vec = xy - eye
        distance = hypot(*vec)
        if distance < 18.0 or abs(vec @ normal) < 0.4 * distance:
            return None
        points = [
            pt
            for i, (_, pt) in self.anchors.items()
            if i[0] != key[0]
            and hypot(*(xy - pt)) < 21.0
            and abs((xy - pt) @ normal) < 0.24 * abs(vec @ normal)
        ]
        if len(points) < 2:
            return None
        extent = np.asarray(points) @ rot(ego.yaw)
        mid = np.median(extent[:, 0])
        ok = abs(extent[:, 0] - mid) < 1.6
        if ok.sum() < 2 or np.ptp(extent[ok, 1]) < 2.5:
            return None
        factor = (np.mean(extent[ok, 0]) - eye @ normal) / (vec @ normal)
        if abs(factor - 1.0) > 0.23:
            return None
        return xy + (factor - 1.0) * vec


class CausalMotion:
    """One instance per drive. All state is keyed by (3D ID, lifetime)."""

    def __init__(self, models, hz=36.0, *, stationary=True):
        self.models = models
        self.hz = hz
        self.stationary = stationary
        self.time = -1.0
        self.pending = Pending()
        self.local = LocalRow()
        self.previous = {}
        self.tracks = {}
        self.audit = []

    def step(self, ego, delay, rows, images, bodies):
        now = ego.seq / self.hz
        if now <= self.time or not (0.0 <= delay <= 1.0 / self.hz + 1.0e-6):
            raise ValueError('invalid measurement or presentation time')
        self.time = now
        self.local.remember(self.tracks, now)
        self.tracks = {k: s for k, s in self.tracks.items() if now - s.time < 0.5}
        self.audit = []
        capture, display = ego.pose(), ego.pose(delay)
        by_id = {r[0]: r for r in rows if not r[12]}
        births = {i: r for i, r in by_id.items() if tuple(r[:2]) not in self.tracks}
        lifetimes = {r[0]: r[1] for r in rows}
        history = self.pending.step(images, capture, now, births, self.models, lifetimes)
        views = defaultdict(list)
        for cam, dets in images.items():
            requests = []
            for det in dets:
                key = det['track_id']
                # A fast existing track can leave a camera between two
                # strong detections. Keep a weaker associated bearing only
                # for that exposure. Never use it to add a new ID.
                if key not in by_id:
                    continue
                minimum = 0.18 if hypot(*by_id[key][8:10]) > 5.0 else 0.34
                if det['score'] >= minimum:
                    requests.append((key, det['box'], by_id[key][5:8]))
            for key, obs in batch_samples(self.models[cam], requests, capture, now):
                views[key].append(obs)
        output = []
        for row in rows:
            key = tuple(row[:2])
            size = tuple(bodies['%d/%d' % key]['size'])
            tr = self.tracks.get(key)
            if tr is None and row[12]:
                output.append(list(row))
                continue
            if not row[12]:
                xy, yaw = world_pose(row[5:8], capture)
                hint = self.local.suggest(key, xy, views[key[0]], ego)
                if tr is None:
                    seed = seed_range(xy, yaw, size, views[key[0]])
                    if hint is not None:
                        seed = 0.34 * seed + 0.66 * hint
                    tr = self.tracks[key] = State(
                        now, seed, np.array(row[8:10], float), yaw, size, row[13]
                    )
                    tr.stop.samples.extend(sorted(history[key[0]], key=lambda a: a[0]))
            if tr.size != size:
                raise ValueError('changing dimensions within a track')
            tr.predict(now)
            if not row[12]:
                tr.correct(row, xy, yaw, now, views[key[0]], self.stationary, hint)
            output.append(
                supported(
                    row,
                    tr,
                    self.previous.get(key),
                    ego,
                    delay,
                    views[key[0]],
                    capture,
                    display,
                    now,
                )
            )
            if tr.stop.anchor is not None:
                self.audit.append([*key, round(tr.stop.current, 3)])
        sizes = [np.asarray(bodies['%d/%d' % tuple(r[:2])]['size']) for r in rows]
        accepted = protect(rows, output, sizes)
        self.previous = {
            tuple(row[:2]): (now, world_pose(row[5:8], capture)[0], np.array(row[8:10]))
            for row in accepted
        }
        return accepted


def replay(db, egos, models, **options):
    motion = CausalMotion(models, db['hz'], **options)
    frames, log = [], []
    for k, (rows, image, ego) in enumerate(zip(db['frames'], db['images'], egos, strict=True)):
        delay = max(0.0, k / db['fps'] - (ego.seq - db['seq'][0]) / db['hz'])
        if db['seq'][k] != ego.seq:
            raise ValueError('sensor clock mismatch')
        frames.append(motion.step(ego, delay, rows, image, db['bodies']))
        log.append(motion.audit)
    return frames, log
