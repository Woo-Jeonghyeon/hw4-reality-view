"""Correct cross-traffic geometry and suppress unsupported lateral accelerations."""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import atan2, cos, hypot, sin

import numpy as np

from hw4_body_projection import Rig
from hw4_identity import bounded, encode
from hw4_joint_footprints import separation
from hw4_track_visibility import collides
from hw4_vehicle_motion import angle, rot, world_pose
from refit_hw4_public import ground, rays


@dataclass
class Kinematics:
    t: float
    p: np.ndarray
    v: np.ndarray
    yaw: float
    lateral: bool = False
    side: float = 0.0
    last: float = 0.0


class MotionGuard:
    """One forward pass. A new camera cannot reset longitudinal velocity."""

    def __init__(self, models):
        self.models = models
        self.rig = Rig(models)
        self.states = {}
        self.seeds = set()
        self.retreat = set()
        self.bias = {}
        self.display_state = {}
        self.hist = {}
        self.clock = -1.0

    def _bootstrap(
        self, key, prev, now, ego, eye, row, refs, obs, size, point, velocity
    ):
        # A narrow first glimpse can place an emerging cross-traffic vehicle
        # far behind the measured wheels. Require two agreeing range cues.
        dt = now - prev.t if prev else 0.0
        if prev and key not in self.seeds:
            return None
        o = obs.get(tuple(refs[0])) if len(refs) == 1 and not row[12] else None
        if not prev:
            if (
                abs(ego.speed) > 0.4
                or not o
                or o.clipped
                or o.height < 20
                or o.score < 0.32
                or row[13] != "unknown"
                or o.width < o.height * 0.8
            ):
                return None
            model = self.models[o.ref[0]]
            top, base = rays(model, np.array([[o.x, o.rect[1]], [o.x, o.rect[3]]]))
            slope = top[2] / hypot(*top[:2]) - base[2] / hypot(*base[:2])
            height = size[2] / max(0.001, slope)
            foot = ground(model, np.array([[o.x, o.rect[3]]]))[0]
            depth = hypot(*(foot - model[6:8])) + 0.5 * size[0]
            origin = eye[:2] + rot(eye[2]) @ model[6:8]
            if not (
                12.0 < depth < 60.0
                and 0.80 < height / depth < 1.22
                and hypot(*(point - origin)) > max(height, depth) * 1.29
            ):
                return None
            az = o.bearing + eye[2]
            self.seeds.add(key)
            return origin + np.array([sin(az), cos(az)]) * (
                0.65 * depth + 0.35 * height
            ), np.zeros(2)
        projected = prev.p + dt * prev.v
        if hypot(*(point - projected)) < 0.32:
            self.seeds.remove(key)
            return None
        if o and not o.clipped and abs(ego.speed) < 0.4:
            packet = self._measurement(o, eye, size)
            if packet:
                az, origin, ray, dist, clear = packet
                right = np.array([ray[1], -ray[0]])
                side = right @ (origin - projected)
                v = prev.v + right * np.clip(side * 1.3, -dt * 18, dt * 18)
                move = right * np.clip(side * 0.30, -dt * 7, dt * 7)
                return projected + move + bounded(point - projected, dt * 1.2), v
        return projected + bounded(point - projected, dt * 5.0), prev.v + bounded(
            velocity - prev.v, dt * 6.0
        )

    def _measurement(self, o, eye, size):
        model = self.models[o.ref[0]]
        point = ground(model, np.array([[o.x, o.rect[3]]]))[0]
        if not np.isfinite(point).all():
            return None
        foot = hypot(*(point - model[6:8])) + 0.45 * size[0]
        extent = size[1] / max(o.span, 0.001)
        # The bottom is biased by the kerb. Downweight the length cue
        # when the object is truncated, merged or facing the lens.
        if not 5.0 < foot < 85.0:
            return None
        clear = (
            not o.clipped
            and o.score > 0.35
            and 1.65 < o.width / o.height < 4.1
            and 0.60 < extent / foot < 1.6
        )
        dist = foot
        if clear:
            top, base = rays(model, np.array([[o.x, o.rect[1]], [o.x, o.rect[3]]]))
            slope = top[2] / hypot(*top[:2]) - base[2] / hypot(*base[:2])
            height = size[2] / max(0.001, slope)
            if 0.63 < height / foot < 1.7:
                dist = 0.58 * foot + 0.16 * extent + 0.26 * height
        az = angle(o.bearing + eye[2])
        origin = eye[:2] + rot(eye[2]) @ model[6:8]
        ray = np.array([sin(az), cos(az)])
        return az, origin, ray, dist, clear

    def _crossing(self, key, now, e, eye, row, refs, obs, size, old, action):
        if (
            not old
            or action == "anchor"
            or abs(e.speed) > 0.45
            or (old.lateral and now - old.last > 0.85)
        ):
            return None
        dt = now - old.t
        packet = None
        o = obs.get(tuple(refs[0])) if len(refs) == 1 and not row[12] else None
        if o is not None:
            packet = self._measurement(o, eye, size)
        history = self.hist.setdefault(key, deque(maxlen=18))
        if packet:
            az, origin, ray, dist, clear = packet
            if clear:
                history.append((now, az, dist, o.ref[0]))
        side = old.side
        last = old.last
        if not old.lateral:
            # Demand signed angular travel over several independently observed
            # masks. A stationary object or a single new side box cannot turn.
            if len(history) < 4 or not packet or not clear or row[13] == "stopped":
                return None
            good = [h for h in history if now - h[0] < 0.36 and h[3] == o.ref[0]]
            if len(good) < 4 or now - good[0][0] < 0.095:
                return None
            sweep = angle(az - good[0][1])
            rate = sweep / (now - good[0][0])
            if not (
                0.022 < abs(sweep) < 0.55
                and 0.115 < abs(rate) < 1.7
                and abs(rate) * dist > 3.0
            ):
                return None
            if sum(
                abs(angle(b[1] - a[1])) for a, b in zip(good, good[1:])
            ) > 1.45 * abs(sweep):
                return None
            side = 1.0 if rate > 0 else -1.0
        # Start with a bounded depth correction and follow the tangential
        # velocity. Never treat a changing clipped width as radial motion.
        v = old.v.copy()
        p = old.p + dt * v
        if packet:
            last = now
            az, origin, ray, dist, clear = packet
            tangent = np.array([ray[1], -ray[0]])
            offset = p - origin
            radial = ray @ offset
            if o.clipped:
                if o.rect[0] < 3 or o.rect[2] > 637:
                    extra = max(0.0, size[1] / max(dist, 8.0) - o.span) * 0.5
                    az = angle(
                        az + (-1.0 if o.rect[0] < 3 else 1.0) * min(extra, 0.055)
                    )
                    ray = np.array([sin(az), cos(az)])
                    tangent = np.array([ray[1], -ray[0]])
            if not old.lateral:
                v = (
                    side * tangent * min(22.0, abs(rate) * dist) * 0.45
                    + bounded(old.v, 12.0) * 0.55
                )
                v -= ray * (v @ ray) * 0.4
                if clear and abs(radial - dist) > 5.0:
                    v += ray * np.clip((dist - radial) * 0.2, -6.0, 6.0)
            fresh = [h for h in history if now - h[0] < 0.43 and h[3] == o.ref[0]]
            if len(fresh) > 3 and fresh[-1][0] - fresh[0][0] > 0.10:
                rate = angle(fresh[-1][1] - fresh[0][1]) / (fresh[-1][0] - fresh[0][0])
                if 0.045 < side * rate < 1.7:
                    goal = min(28.0, abs(rate) * max(dist, radial))
                    v += tangent * np.clip(
                        0.25 * (side * goal - tangent @ v), -dt * 15, dt * 15
                    )
            lateral = -tangent @ offset
            v += tangent * np.clip(0.45 * lateral, -dt * 10, dt * 10)
            if clear:
                # Angular motion measures tangential speed only. Damping
                # radial velocity to zero turns a straight road into an arc.
                v -= ray * np.clip(0.064 * (v @ ray), -dt * 6, dt * 6)
                v += ray * np.clip(0.090 * (dist - radial), -dt * 6, dt * 6)
            correction = ray * (dist - radial) * (0.032 if clear else 0.005)
            correction += tangent * lateral * (0.19 if clear else 0.078)
            p += bounded(correction, min(0.65, dt * 12.0))
        yaw = angle(
            old.yaw + np.clip(angle(atan2(*v) - old.yaw), -2.45 * dt, 2.45 * dt)
        )
        return p, yaw, v, side, last

    def step(self, now, ego, delay, items, obs, actions):
        if now <= self.clock:
            raise ValueError("Out-of-order timestamp")
        self.clock = now
        eye = ego.pose()
        display = ego.pose(delay)
        current = {}
        retreat = set()
        rejected = set()
        output = list(items)
        for j, (row, refs, size) in enumerate(items):
            key = tuple(row[:2])
            prev = self.states.get(key)
            point, yaw = world_pose(row[5:8], eye)
            vel = np.asarray(row[8:10])
            if prev is not None and now - prev.t > 0.1:
                prev = None
            crossing = self._crossing(
                key, now, ego, eye, row, refs, obs, size, prev, actions.get(key)
            )
            side = last = 0.0
            change = False
            if crossing:
                point, yaw, vel, side, last = crossing
                change = True
            else:
                seed = self._bootstrap(
                    key, prev, now, ego, eye, row, refs, obs, size, point, vel
                )
                if seed:
                    point, vel = seed
                    change = True
            # An untrusted first view may have proposed a very different
            # depth. On loss of support unwind that difference gradually.
            if prev and not change and (prev.lateral or key in self.retreat):
                dt = now - prev.t
                prior = prev.p + prev.v * dt
                delta = point - prior
                if hypot(*delta) > 0.35 or abs(angle(yaw - prev.yaw)) > 2.45 * dt:
                    point = prior + bounded(delta, min(0.45, dt * 9.0))
                    yaw = angle(
                        prev.yaw + np.clip(angle(yaw - prev.yaw), -2.45 * dt, 2.45 * dt)
                    )
                    vel = prev.v + bounded(vel - prev.v, dt * 10)
                    retreat.add(key)
                    change = True
            if change:
                alt = encode(row, eye, display, ego, delay, point, yaw, vel)
                if crossing:
                    alt[13] = "moving"
                    for _ in range(4):
                        conflict = next(
                            (
                                (r, s)
                                for k, (r, _, s) in enumerate(output)
                                if k != j and collides(alt, size, r, s)
                            ),
                            None,
                        )
                        if not conflict:
                            break
                        r, s = conflict
                        step = rot(eye[2]) @ separation(alt, r, size, s)
                        point = point + step
                        vel = vel + bounded(1.45 * step, 1.0)
                        alt = encode(alt, eye, display, ego, delay, point, yaw, vel)

                def blocked(candidate):
                    return any(
                        collides(candidate, size, r, s)
                        and not collides(row, size, r, s)
                        for k, (r, _, s) in enumerate(output)
                        if k != j
                    )

                # Reject an unbounded separating-axis move. Falling back
                # straight to a distant raw proposal would teleport the car.
                if prev:
                    expected = prev.p + (now - prev.t) * prev.v
                    if hypot(*(point - expected)) > 0.78 or blocked(alt):
                        for w in (1.0, 0.75, 0.5, 0.25, 0.0):
                            safe = prev.p + w * (expected - prev.p)
                            trial = encode(
                                row,
                                eye,
                                display,
                                ego,
                                delay,
                                safe,
                                prev.yaw,
                                w * prev.v,
                            )
                            if not blocked(trial):
                                point, yaw, vel, alt = safe, prev.yaw, w * prev.v, trial
                                break
                        else:
                            # No feasible pose: do not show a synthetic
                            # displacement into another occupied footprint.
                            rejected.add(j)
                            continue
                if not blocked(alt):
                    output[j] = (alt, refs, size)
                else:
                    point, yaw = world_pose(row[5:8], eye)
                    vel = np.asarray(row[8:10])
                    crossing = None
                    self.seeds.discard(key)
            state = Kinematics(now, point, vel, yaw, bool(crossing), side, last)
            current[key] = state
        self.seeds.intersection_update(k for k, v in current.items() if not v.lateral)
        self.retreat = retreat
        self.states = current
        self.hist = {k: h for k, h in self.hist.items() if k in current}
        output = [v for i, v in enumerate(output) if i not in rejected]
        self._smooth(eye, display, delay, now, output, obs)
        return output

    @staticmethod
    def _apply(row, delta, eye, display):
        result = list(row)
        for off, cam in ((2, display), (5, eye)):
            result[off : off + 2] = [
                round(float(x), 6) for x in row[off : off + 2] + delta @ rot(cam[2])
            ]
        return result

    def _targets(self, eye, output, obs):
        # Project one box per usable observation, not a bank of poses.
        # The vertical silhouette and the contact cannot choose a free depth.
        targets = defaultdict(list)
        selected = [
            (i, obs[tuple(q)])
            for i, (r, views, size) in enumerate(output)
            for q in views
            if not r[12]
            and tuple(q) in obs
            and not obs[tuple(q)].clipped
            and obs[tuple(q)].width >= 16
            and r[13] != "stopped"
            and not self.states[tuple(r[:2])].lateral
        ]
        if not selected:
            return targets
        poses = []
        for i, o in selected:
            xy, yaw = world_pose(output[i][0][5:8], eye)
            poses.append([*xy, yaw])
        b, jac, z = self.rig.envelopes(
            [o.ref[0] for i, o in selected],
            eye,
            np.array(poses),
            np.array([output[i][2] for i, o in selected]),
        )
        for n, (i, o) in enumerate(selected):
            if z[n] < 0.3:
                continue
            diff = b[n] - o.rect
            delta = 0.5 * (diff[0] + diff[2])
            slope = 0.5 * (jac[n, 0] + jac[n, 2])
            residual = -slope * delta / (slope @ slope + 1.0)
            targets[i].append((bounded(residual, 0.50), slope))
        return targets

    def _smooth(self, eye, display, delay, now, output, obs):
        ts = now + delay
        targets = self._targets(eye, output, obs)
        next_states = {}
        shifts = []
        for j, (r, refs, size) in enumerate(output):
            key = tuple(r[:2])
            prev = self.display_state.get(key)
            q, yaw = world_pose(r[2:5], display)
            vel = np.asarray(r[8:10])
            shift = np.zeros(2)
            if prev:
                when, last, speed = prev
                dt = ts - when
                if 0.0 < dt < 0.075:
                    # Soft saturation frees a vehicle that actually turns.
                    axis = rot(display[2])[:, 0]
                    error = axis @ (last + dt * speed - q)
                    shift = axis * (0.90 * error / hypot(1.0, error / 0.47))
                    speed = speed + 0.025 * ((q + shift - last) / dt - speed)
                    vel = speed + 0.035 * (vel - speed)
                    if r[13] == "stopped":
                        vel *= 0.65
            next_states[key] = (ts, q + shift, vel)
            bias = self.bias.get(key, np.zeros(2))
            if j in targets:
                # Counter persistent lag on rapidly moving silhouettes. Only
                # adjust along an observable image axis, and limit how
                # much a single mask can contribute on this tick.
                proposals = []
                for residual, slope in targets[j]:
                    norm = slope @ slope + 1.0
                    trend = shift @ slope
                    extra = slope * (trend / norm)
                    proposals.append(bounded(residual - 0.75 * extra, 0.50))
                goal = sum(proposals) / len(proposals)
                gain = min(1.0, 20.0 / max(1.0, hypot(*r[5:7])))
                bias = bias + bounded((goal - bias) * 0.088, 0.009 + 0.011 * gain)
            elif r[13] != "stopped":
                bias = bias * 0.98
            self.bias[key] = bias
            shifts.append(shift + bias)
        self.bias = {k: v for k, v in self.bias.items() if k in next_states}
        self.display_state = next_states
        # Evaluate all proposals at once. A small overlap only requires
        # removing motion along a separating axis, not resetting a track.
        rows = [self._apply(r, d, eye, display) for d, (r, _, _) in zip(shifts, output)]
        neighbours = []
        for j, (a, _, sa) in enumerate(output):
            for k, (b, _, sb) in enumerate(output[:j]):
                reach = 0.5 * (hypot(*sa[:2]) + hypot(*sb[:2])) + 2.0
                if (
                    hypot(a[2] - b[2], a[3] - b[3]) < reach
                    or hypot(a[5] - b[5], a[6] - b[6]) < reach
                ) and not collides(a, sa, b, sb):
                    neighbours.append((j, k))
        for _ in range(4):
            changed = False
            for j, k in neighbours:
                a, _, sa = output[j]
                b, _, sb = output[k]
                if not collides(rows[j], sa, rows[k], sb):
                    continue
                step = rot(eye[2]) @ separation(rows[j], rows[k], sa, sb)
                # Give fixed, supported bodies priority.
                weight = (
                    0.0 if a[13] == "stopped" else 1.0 if b[13] == "stopped" else 0.5
                )
                for h, f in ((j, weight), (k, weight - 1)):
                    shifts[h] = bounded(shifts[h] + step * f, 0.96)
                    rows[h] = self._apply(output[h][0], shifts[h], eye, display)
                changed = True
            if not changed:
                break
        if changed:
            for _ in range(len(rows)):
                bad = {
                    h
                    for j, k in neighbours
                    if collides(rows[j], output[j][2], rows[k], output[k][2])
                    for h in (j, k)
                }
                if not bad:
                    break
                for h in bad:
                    rows[h] = output[h][0]
        output[:] = [(r, v, s) for r, (_, v, s) in zip(rows, output)]
