"""Estimate signed vehicle axes from calibrated instance masks and past observations."""

from hw4_profile_fit import candidate, extract, grid, parallax
from hw4_vehicle_motion import angle, local_pose, rot, world_pose
from hw4_body_projection import Rig
from hw4_track_visibility import collides
import numpy as np
from dataclasses import dataclass, field
from math import atan2, pi, sin, cos, hypot, exp, isfinite


def clamp(v, amount):
    return v * min(1.0, amount / max(0.00001, hypot(*v)))


@dataclass
class Body:
    stamp: float
    born: float
    origin: tuple
    ref: tuple
    point: np.ndarray
    yaw: float
    vel: np.ndarray
    evidence: object
    size: object
    count: int = 1
    observed: float = -1e8
    recent: list = field(default_factory=list)

    triangulated: bool = False

    def at(self, now):
        return self.point + (now - self.stamp) * self.vel

    def observe(self, now, new, ref, history):
        dt = now - self.stamp
        blended = 1.0 - exp(-dt / 0.13)
        # Keep the sign of the previously confirmed hood.
        yaw = new.yaw
        if abs(angle(yaw - self.yaw)) > pi / 2:
            return
        v = new.fit.velocity
        p = self.at(now)
        if not new.independent and hypot(*v) < 2.1:
            v = np.zeros(2)
        target = new.fit.position
        if not new.independent and hypot(*v) < 1.0:
            check = parallax(history, self.size, yaw)
            if check is not None:
                target = check
                self.triangulated = True
            elif self.triangulated:
                target = p
        if self.triangulated and not new.independent:
            bearing = history[-1].mid
            line = np.array([sin(bearing), cos(bearing)])
            delta = (target - p) * (1.0 - exp(-dt / 0.13))
            along = line * float(delta @ line)
            self.point = (
                p + clamp(along, min(1.35, dt * 13.0)) + clamp(delta - along, min(0.5, dt * 3.5))
            )
        else:
            self.point = p + clamp((target - p) * (1.0 - exp(-dt / 0.08)), dt * 3.5)
        self.vel += blended * (v - self.vel)
        self.yaw = angle(self.yaw + max(-1.0 * dt, min(1.0 * dt, blended * angle(yaw - self.yaw))))
        self.evidence = new
        self.ref = ref
        self.stamp = now
        self.count += 1


@dataclass
class Sensor:
    history: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    track: Body | None = None
    last: float = -1e8

    def push(self, p):
        if self.history:
            q = self.history[-1]
            dt = p.time - q.time
            if (
                dt > 0.95
                or abs(angle(p.mid - q.mid)) > 0.055 + 1.6 * dt
                or max(p.extent / q.extent, q.extent / p.extent) > 1.48
            ):
                self.history.clear()
        if not self.history and p.aspect < 2.11:
            return
        self.history = [q for q in self.history if p.time - q.time < 2.15]
        self.history.append(p)

    def stable(self):
        if len(self.edges) < 6:
            return False
        v = self.edges[-6:]
        return max(v) - min(v) < 3.5


@dataclass
class Output:
    time: float
    direction: float
    point: np.ndarray
    velocity: np.ndarray
    body: Body | None = None
    target: object = None
    last: float = -1e8
    matched: bool = False
    status: str = ""
    onset: float = -1e8
    verified: float = -1e8
    refs: list = field(default_factory=list)

    def use(self, now, ego, delay, row, track, observed):
        self.time = now
        eye = ego.pose()
        xy, yaw = world_pose(row[5:8], eye)
        if track is None:
            self.body = None
            self.point = xy
            self.direction = yaw
            self.velocity = np.asarray(row[8:10])
            self.target = None
            return row
        self.target = track.evidence
        self.last = track.stamp
        pos = track.at(now)
        if self.body is not track:
            self.onset = now
        self.body = track
        self.matched = observed
        self.status = "join" if track.origin != tuple(row[:2]) else "own"
        s = list(row)
        self.direction = track.yaw
        self.point = pos
        self.velocity = track.vel.copy()
        pose = local_pose(pos, track.yaw, eye)
        shown = local_pose(pos + track.vel * delay, track.yaw, ego.pose(delay))
        s[2:12] = [
            round(float(x), 6) for x in (*shown, *pose, *track.vel, *ego.relative(pos, track.vel)[2:])
        ]
        return s


def union_scores(boxes, pred, near, linked):
    l, t, r, b = boxes.T
    u, v, w, z = pred.T
    dh = b - t
    min_vis = (l < 3.0) | (640 - r < 3.0)
    du = np.where(l < 3.0, np.maximum(u - 3.0, 0.0), u - l)
    dw = np.where(640 - r < 3.0, np.minimum(w - 637.0, 0.0), w - r)
    dx = np.where(min_vis, np.where(l < 3.0, dw, du), 0.5 * (du + dw))
    width = np.where(min_vis, np.where(l < 3.0, du, dw), du - dw)
    dy = z - b
    h = z - v - dh
    sq = (
        (dx / (2.0 + 0.25 * dh)) ** 2
        + (width / (3.0 + 0.46 * dh)) ** 2
        + (dy / (3.0 + 0.46 * dh)) ** 2
        + (h / (3.0 + 0.26 * dh)) ** 2
    )
    sq = np.where((u >= 637) | (w <= 3) | (near <= 1.0) | ~np.isfinite(sq), 1e4, sq)
    return sq


class DirectionBank:
    def __init__(self, models):
        self.models = models
        self.rig = Rig(models)
        self.sensors = {}
        self.tracks = {}
        self.bodies = []
        self.review = {}
        self.next_id = 0
        self.clock = -1e10

    def decide(self, now, p, key, size, course, sensor, ego_speed, partial):
        sensor.last = now
        if not p:
            return
        # Keep cross-camera direction when the prior video track has a full
        # lateral face and the apparent aspect changes with our bearing.
        if sensor.track is None:
            for item in reversed(self.bodies):
                if (
                    item.origin == key
                    and item.ref[0] != p.view[0]
                    and item.count >= 6
                    and now - item.stamp < 1.0
                    and hypot(*item.vel) < 1.5
                    and abs(angle(p.mid - item.recent[-1].mid)) < 0.8
                ):
                    sensor.track = item
                    sensor.history = list(item.recent)
                    break
        sensor.push(p)
        if not sensor.history:
            return
        body = sensor.track
        if (
            body
            and body.count >= 6
            and body.origin == key
            and now - body.stamp < 1.45
            and hypot(*body.vel) < 1.5
        ):
            if (
                p.view != body.ref
                or body.ref != body.recent[0].view
                or abs(angle(p.mid - body.recent[0].mid)) > 0.28
            ):
                # Use the prior axis as a silhouette support in the new camera.
                delta = p.mid - body.yaw

                def supp(a):
                    a, b = abs(cos(a)), abs(sin(a))
                    return 0.5 * (size[0] * a + size[1] * b) - 0.38 * (a + b - 1.0)

                r0, r1 = supp(delta - p.half), supp(delta + p.half)
                z1 = (r0 + r1) / (2.0 * sin(p.half))
                z2 = size[2] / p.extent + 0.82 * supp(delta + 0.5 * pi)
                fwd = np.array([sin(p.mid), cos(p.mid)])
                norm = np.array([cos(p.mid), -sin(p.mid)])
                d1 = 0.52 * z1 + 0.48 * z2
                center = p.eye + d1 * fwd + 0.5 * (r0 - r1) / cos(p.half) * norm
                if (
                    abs(z1 - z2) < d1 * 0.25
                    and hypot(*(center - body.at(now))) < max(3.5, 0.23 * d1)
                    and abs(angle(p.mid - body.recent[-1].mid)) < 0.68
                ):
                    import copy

                    obs = copy.deepcopy(body.evidence)
                    obs.fit.position = center
                    obs.fit.velocity = np.zeros(2)
                    obs.yaw = body.yaw
                    recent = [q for q in sensor.history if q.view == p.view and p.time - q.time < 0.53]
                    if len(recent) > 7:
                        refit = grid(recent, size, course)
                        if refit and refit.margin > 0.13 and refit.rms < 0.29 and refit.loss < 1.8:
                            direction = refit.yaw
                            if abs(angle(direction - body.yaw)) > pi / 2:
                                direction = angle(direction + pi)
                            if abs(angle(direction - body.yaw)) < 0.42:
                                obs.yaw = direction
                                obs.fit.position = refit.position
                    body.observe(now, obs, p.view, sensor.history)
                    body.recent = list(sensor.history)
                    return
        if abs(sin(course - p.mid)) > 0.81 and sensor.track is None:
            return
        test = candidate(sensor.history, size, course)
        if not test:
            return
        fit = test.fit
        v = hypot(*fit.velocity)
        if fit.loss > 1.32 or test.delta < 0.16 or fit.side < 2.19:
            return
        if test.independent:
            if v < 2.4 or v > 25.0 or test.delta < 0.23 or fit.sweep < 0.03:
                return
        else:
            if test.delta < 0.27 or v > 2.45 or abs(test.evidence) < 0.115 or fit.loss > 1.14:
                return
        sensor.candidates = [(a, q) for a, q in sensor.candidates if now - a < 0.29]
        sensor.candidates.append((now, test))
        count = sum(1 for a, q in sensor.candidates if abs(angle(q.yaw - test.yaw)) < 0.46)
        if sensor.track is not None:
            old = sensor.track
            same_track = old.ref == p.view and old.origin == key and now - old.stamp < 0.26
            stationary = not test.independent and hypot(*old.vel) < 1.5
            consistent_motion = hypot(*(old.vel - fit.velocity)) < 7.0 or stationary
            trusted = (
                stationary
                and same_track
                and consistent_motion
                and abs(angle(old.yaw - test.yaw)) < 0.63
            )
            target = parallax(sensor.history, size, test.yaw) if stationary else None
            discrepancy = hypot(*(old.at(now) - (target if target is not None else fit.position)))
            if (
                now - old.stamp < 0.40
                and discrepancy < (max(6.0, 0.26 * hypot(*(fit.position - p.eye))) if trusted else 3.9)
                and abs(angle(old.yaw - test.yaw)) < 0.72
            ):
                old.observe(now, test, p.view, sensor.history)
                old.recent = list(sensor.history)
                return
        if count < 4 or p.pixels < 43.0 or abs(angle(test.yaw - course)) < 0.47:
            return
        vel = fit.velocity.copy() if test.independent else np.zeros(2)
        for body in reversed(self.bodies):
            if (
                now - body.stamp < 1.35
                and abs(angle(body.yaw - test.yaw)) < 0.69
                and hypot(*(body.at(now) - fit.position)) < 2.45
                and hypot(*(body.vel - vel)) < 4.0
            ):
                body.observe(now, test, p.view, sensor.history)
                body.recent = list(sensor.history)
                sensor.track = body
                return
        check = parallax(sensor.history, size, test.yaw) if not test.independent else None
        sensor.track = Body(
            now,
            now,
            key,
            p.view,
            fit.position.copy() if check is None else check,
            test.yaw,
            vel,
            test,
            size,
            triangulated=check is not None,
        )
        sensor.track.recent = list(sensor.history)
        sensor.track.number = self.next_id
        self.next_id += 1
        self.bodies.append(sensor.track)

    def match(self, now, eye, pairs, rows, sizes):
        if not self.bodies:
            return {}
        batch = []
        for i, ref, box, sensor in pairs:
            x, y, r, b = box
            for body in self.bodies:
                same = body.origin == tuple(rows[i][:2]) or body.ref == ref
                previous = self.tracks[tuple(rows[i][:2])].body is body
                stationary = hypot(*body.vel) < 1.5
                age = now - max(body.stamp, body.observed)
                if age > 1.52 and (not stationary or body.count < 14):
                    continue
                if abs(body.size[1] - sizes[i][1]) > 0.65:
                    continue
                if not same and body.count < 4:
                    continue
                if (
                    not previous
                    and (not same or (age > 0.65 and body.ref != ref))
                    and stationary
                    and not sensor.stable()
                ):
                    continue
                if (
                    not previous
                    and not same
                    and body.ref[0] == ref[0]
                    and body.origin != tuple(rows[i][:2])
                    and stationary
                    and age < 0.15
                ):
                    continue
                if age > 0.40 and not stationary and sensor.stable():
                    continue
                if age > 0.58 and not stationary and body.ref == ref and min(x, 640 - r) < 3.0:
                    continue
                if body.stamp >= now and body.ref != ref:
                    continue
                xy = body.at(now)
                batch.append((i, body, ref, box, [*xy, body.yaw], same or previous))
        if not batch:
            return {}
        idx, bods, refs, boxes, pose, same = zip(*batch)
        proj, _, near = self.rig.envelopes(
            [ref[0] for ref in refs], eye, np.asarray(pose), np.asarray([sizes[i] for i in idx])
        )
        errors = union_scores(np.asarray(boxes), proj, near, same)
        edges = []
        for i, body, ref, b, s, err in zip(idx, bods, refs, boxes, same, errors):
            same_live = body.ref == ref and now - body.stamp < 0.22
            if err < (16.0 if same_live else 8.0 if s else 5.2):
                age = now - body.stamp
                edges.append(
                    (
                        float(err)
                        + min(0.75, age)
                        - 1.1 * s
                        - 1.3
                        * (self.tracks[tuple(rows[i][:2])].body is body and hypot(*body.vel) < 1.5),
                        i,
                        body,
                    )
                )
        used = set()
        picked = {}
        for cost, i, body in sorted(edges, key=lambda q: q[0]):
            if id(body) not in used and i not in picked:
                picked[i] = body
                used.add(id(body))
        return picked

    def refine(self, now, picks, rows, refs, masks, eye, sizes):
        if not picks:
            return {}
        obs = []
        for j, track in picks.items():
            for c, n in refs[j]:
                m = masks[c, n]
                if m["score"] < 0.36:
                    continue
                l, t, r, b = m["box"]
                if b - t < 10.0:
                    continue
                obs.append((j, c, m["box"], [*track.at(now), track.yaw]))
        offsets = {}
        if not obs:
            return offsets
        idx, cam, boxes, poses = zip(*obs)
        proj, jac, near = self.rig.envelopes(
            cam, eye, np.asarray(poses), np.asarray([sizes[i] for i in idx])
        )
        for j, c, box, p, b, J, dep in zip(idx, cam, boxes, poses, proj, jac, near):
            if dep < 1.0:
                continue
            u, v, w, y = box
            model = self.models[c]
            point = p[:2] - eye[:2] - rot(eye[2]) @ model[6:8]
            side = np.array([point[1], -point[0]]) / hypot(*point)
            grad = 0.5 * (J[0] + J[2])
            residual = 0.5 * (u + w - b[0] - b[2])
            wt = 0.90
            if min(u, 640 - w) < 3.0:
                q = 0 if u >= 3.0 else 2
                grad = J[q]
                residual = box[q] - b[q]
                wt = 0.57
            if abs(grad @ side) < 0.5 or abs(residual) > max(5.0, 0.39 * (b[2] - b[0])):
                continue
            step = (residual / (grad @ side)) * side
            offsets[j] = clamp(wt * step, 0.8)
        return offsets

    def step(self, now, ego, delay, rows, assigned, masks, sizes):
        if not isfinite(now) or now <= self.clock:
            raise ValueError("invalid exposure")
        self.clock = now
        eye = ego.pose()
        self.sensors = {key: b for key, b in self.sensors.items() if now - b.last < 0.45}
        self.tracks = {key: b for key, b in self.tracks.items() if now - b.time < 0.50}
        self.bodies = [
            b
            for b in self.bodies
            if now - max(b.stamp, b.observed) < (5.0 if hypot(*b.vel) < 1.5 and b.count >= 14 else 1.5)
        ]
        pairs = []
        for i, (r, refs, size) in enumerate(zip(rows, assigned, sizes, strict=True)):
            course = angle(r[7] + eye[2])
            key = tuple(r[:2])
            if key not in self.tracks:
                xy, yaw = world_pose(r[5:8], eye)
                self.tracks[key] = Output(now, yaw, xy, np.array(r[8:10]))
            if size[1] < 3.5 or size[1] > 5.6:
                continue
            for c, n in refs:
                ref = c, n
                m = masks[ref]
                l, t, u, b = m["box"]
                if m["score"] < 0.34 or b - t < 11.0 or u - l < 12.0:
                    continue
                sensor = self.sensors.setdefault(ref, Sensor())
                sensor.edges = sensor.edges[-9:] + [u if l < 3.0 else l if u > 637.0 else 0.5 * (u + l)]
                p = extract(now, eye, self.models[c], ref, m)
                # A reused detection label with no silhouette can't bridge to a different 3-D vehicle.
                if (
                    p is None
                    and sensor.track is not None
                    and sensor.track.origin != key
                    and not m.get("poly")
                ):
                    continue
                self.decide(now, p, key, size, course, sensor, ego.speed, min(l, 640 - u) < 3.0)
                pairs.append((i, ref, m["box"], sensor))
        picks = self.match(now, eye, pairs, rows, sizes)
        offsets = self.refine(now, picks, rows, assigned, masks, eye, sizes)
        out = []
        self.review = {}
        for i, r in enumerate(rows):
            tr = self.tracks[tuple(r[:2])]
            hypothesis = picks.get(i)
            seen = hypothesis is not None
            if seen:
                tr.verified = now
            elif tr.body is not None and not any(tr.body is q for q in picks.values()):
                # Bridge partial exposures only for a persistent matched key.
                moving = hypot(*tr.body.vel) > 2.0
                duration = now - tr.verified
                previous = set(map(tuple, tr.refs))
                direct = set(map(tuple, assigned[i]))
                eligible = tr.body.origin == tuple(r[:2]) and tr.body.count >= 8
                plausible = False
                # Short prediction gap. Shrink the travel budget at high speed.
                vmag = hypot(*tr.body.vel)
                timeout = min(0.31, max(0.09, 1.55 / (vmag + 0.75))) if moving else 0.40
                if duration < timeout:
                    for c, n in direct:
                        box = masks[c, n]["box"]
                        l, t, rr, b = box
                        if min(t, 416 - b) < 3.0:
                            continue
                        v = tr.body.at(now) - eye[:2] - rot(eye[2]) @ self.models[c][6:8]
                        phi = atan2(*v)
                        from refit_hw4_public import rays

                        beam = rays(self.models[c], np.array([[0.5 * (l + rr), 0.5 * (t + b)]]))[0]
                        delta = abs(angle(atan2(*beam[:2]) + eye[2] - phi))
                        overlap = delta * hypot(*v)
                        if (c, n) in previous or eligible:
                            plausible |= overlap < (0.85 if moving else 0.80) * sizes[i][1]
                    if plausible or (r[12] and not direct and duration < min(timeout, 0.30)):
                        hypothesis = tr.body
            if assigned[i]:
                tr.refs = list(assigned[i])
            if seen and hypot(*hypothesis.vel) < 1.5 and hypothesis.count >= 14:
                hypothesis.observed = now
            result = tr.use(now, ego, delay, r, hypothesis, seen)
            if i in offsets:
                point = tr.point + offsets[i]
                tv = tr.velocity
                raw = local_pose(point, tr.direction, eye)
                pv = local_pose(point + delay * tv, tr.direction, ego.pose(delay))
                result[2:12] = [
                    round(float(x), 6) for x in (*pv, *raw, *tv, *ego.relative(point, tv)[2:])
                ]
            if hypothesis:
                self.review[i] = (
                    hypothesis.number,
                    hypothesis.origin,
                    hypothesis.ref,
                    hypothesis.count,
                    tr.status,
                    round(now - hypothesis.stamp, 4),
                    seen,
                )
            out.append(result)
        # A resolved steering hypothesis cannot introduce a new intersection
        # between occupied footprints at observation time or at display time.
        self.yaw_only = {}
        while self.review:
            rejected = set()
            for j in self.review:
                for k, row in enumerate(out):
                    if j == k:
                        continue
                    if collides(out[j], sizes[j], row, sizes[k]) and not collides(
                        rows[j], sizes[j], rows[k], sizes[k]
                    ):
                        rejected.add(j)
                        if k in self.review:
                            rejected.add(k)
            if not rejected:
                break
            for j in sorted(rejected):
                # Either body can be the source of a depth conflict. Retain the
                # measured axis separately and only if it is clear at the base pose.
                src = self.review.pop(j)
                obs = out[j]
                out[j] = rows[j]
                confirmed = src[6] and src[3] >= 3 and src[5] < 1.30 and len(assigned[j]) > 0
                if confirmed:
                    self.yaw_only[j] = (src, obs)
        for j, (src, obs) in list(self.yaw_only.items()):
            pose = list(rows[j])
            pose[4] = obs[4]
            pose[7] = obs[7]
            # Position and velocity stay the original estimator's. This is an
            # orientation observation, not permission to move an obstacle.
            if any(
                k != j
                and collides(pose, sizes[j], q, sizes[k])
                and not collides(rows[j], sizes[j], rows[k], sizes[k])
                for k, q in enumerate(out)
            ):
                self.yaw_only.pop(j)
                continue
            out[j] = pose
            self.review[j] = (*src[:4], "axis", *src[5:])
        return out
