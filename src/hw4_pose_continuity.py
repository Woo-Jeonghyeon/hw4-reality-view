"""Causal acceptance of heading and range proposals in a shared world frame."""

from dataclasses import dataclass
from math import atan2, exp, hypot, pi
import numpy as np
from hw4_vehicle_motion import angle, local_pose, rot, world_pose
from hw4_track_visibility import collides
from hw4_body_projection import Rig
from hw4_crossing import DirectionBank, clamp


@dataclass
class State:
    time: float
    delay: float
    centre: np.ndarray
    yaw: float
    v: np.ndarray
    last: float
    source: object
    pending: int | None = None


class HeadingFilter:
    """Consume one time-aligned packet. No changes to identity, body or visibility."""

    def __init__(self, models):
        self.bank = DirectionBank(models)
        self.transition = Transitions(models)

    def step(self, now, ego, delay, rows, refs, masks, sizes):
        candidate = self.bank.step(now, ego, delay, rows, refs, masks, sizes)
        return self.transition.apply(
            now, ego, delay, rows, sizes, candidate, self.bank.review, refs, masks
        )


class Transitions:
    def __init__(self, models):
        self.angular = {}
        self.hits = {}
        self.unoccluded = {}
        self.revived = {}
        self.models = models
        self.rig = Rig(models)
        self.live = {}
        self.time = None
        self.applied = {}
        self.saved = {}

    def apply(self, now, ego, delay, rows, sizes, alternatives, evidence, refs, masks):
        if self.time is not None and now <= self.time:
            raise ValueError("measurements must be chronological")
        self.time = now
        self.applied = {}
        eye = ego.pose()
        targets = list(rows)
        self.saved = {k: v for k, v in self.saved.items() if now - v[0] < 0.88}
        for j, src in evidence.items():
            base, alt = rows[j], alternatives[j]
            # A coast can retain local associations rejected by the 3-D tracker.
            # They cannot start a turn or move an already stopped vehicle.
            if base[12] and base[13] == "stopped":
                continue
            if src[4] == "axis":
                old = self.saved.get(src[0])
                if old is None or not src[6] or src[3] < 4 or not refs[j]:
                    continue
                t, yaw, speed = old
                if (
                    not 0.04 < now - t < 0.60
                    or speed < 2.4
                    or src[2][0] in {c for c, n in refs[j]}
                    or abs(angle(yaw - alt[7] - eye[2])) > 0.45
                    or src[1] == tuple(base[:2])
                ):
                    continue
            else:
                self.saved[src[0]] = now, angle(eye[2] + alt[7]), hypot(*alt[8:10])
                if (
                    src[4] == "own"
                    and base[13] == "stopped"
                    and hypot(*base[8:10]) < 0.35
                    and hypot(*alt[8:10]) < 0.55
                    and tuple(base[:2]) in self.live
                    and not self.live[tuple(base[:2])].source
                ):
                    continue
            targets[j] = alt
            self.applied[j] = src
        self.reacquire(now, eye, ego, rows, sizes, refs, masks, targets, evidence)
        return self.integrate(now, ego, delay, rows, sizes, targets, refs, masks)

    def reacquire(self, now, eye, ego, rows, sizes, refs, masks, current, evidence):
        # Only use a signed axis from an observed cross-camera handoff.
        # While the host is stopped, seek agreement with a *new* complete
        # silhouette in the same camera after a short overlap/occlusion.

        if abs(ego.speed) > 1.0:
            self.angular.clear()
            self.hits.clear()
            self.unoccluded.clear()
            self.revived.clear()
            return
        self.hits = {k: v for k, v in self.hits.items() if now - v[-1][0] < 0.14}
        self.revived = {k: v for k, v in self.revived.items() if now - v[0] < 0.16}
        alive = {r[1] for r in self.revived.values()}
        self.angular = {
            k: v
            for k, v in self.angular.items()
            if (now - v[-1][0] < 1.0 or k in alive) and now - v[-1][0] < 1.8
        }
        self.unoccluded = {k: v for k, v in self.unoccluded.items() if k in self.angular}
        from refit_hw4_public import rays

        observations = []
        for j, v in enumerate(refs):
            if len(v) != 1 or rows[j][12]:
                continue
            c, n = v[0]
            m = masks[c, n]
            l, t, r, b = m["box"]
            if (
                m["score"] < 0.4
                or min(l, t, 640 - r, 416 - b) < 3.0
                or b - t < 13.0
                or not 1.75 < (r - l) / (b - t) < 3.85
                or not 3.45 < sizes[j][1] < 5.7
            ):
                continue
            observations.append((j, c, n, l, t, r, b))
        if not observations:
            return
        active = {v[0] for v in evidence.values() if v[6]}
        candidates = []
        for j, c, n, l, t, r, b in observations:
            src = evidence.get(j)
            if not src and not self.angular:
                continue
            uv = rays(self.models[c], np.array([[(l + r) * 0.5, 0.5 * (t + b)], [l, b], [r, b]]))
            az = angle(atan2(*uv[0, :2]) + eye[2])
            span = abs(angle(atan2(*uv[2, :2]) - atan2(*uv[1, :2])))
            value = (now, az, span, b - t, b, eye[:2].copy())
            if src:
                if src[4] == "join" and src[6] and src[2][0] != c and hypot(*current[j][8:10]) > 2.4:
                    k = (src[0], c, n)
                    self.angular[k] = [p for p in self.angular.get(k, []) if now - p[0] < 0.4] + [value]
                    self.unoccluded[k] = (src, angle(current[j][7] + eye[2]))
                continue
            if j in self.applied:
                continue
            recent = [p for p in self.hits.get((c, n), []) if now - p[0] < 0.32] + [value]
            self.hits[c, n] = recent
            if len(recent) < 3 or now - recent[0][0] < 0.05:
                continue
            for key, seq in self.angular.items():
                if key[0] in active or key[1] != c or key[2] == n or len(seq) < 4:
                    continue
                age = now - seq[-1][0]
                last = self.revived.get((c, n, tuple(rows[j][:2])))
                confirmed = last is not None and last[1] == key
                if age < 0.09 or (age > 0.99 and not confirmed) or seq[-1][0] - seq[0][0] < 0.07:
                    continue
                if hypot(*(eye[:2] - seq[0][-1])) > 0.38:
                    continue
                old = self.unoccluded[key]

                def trend(q):
                    x = np.array([v[0] for v in q])
                    y = np.unwrap([v[1] for v in q])
                    u = x - x.mean()
                    return np.dot(y - y.mean(), u) / np.dot(u, u)

                v0 = trend(seq)
                v1 = trend(recent)
                if abs(v0) < 0.05 or not 0.38 < v1 / v0 < 2.2:
                    continue
                q = seq[-1]
                if not 0.60 < span / q[2] < 1.30 or not 0.65 < (b - t) / q[3] < 1.25:
                    continue
                if abs(b - q[4]) > 1.1 * q[3]:
                    continue
                residual = abs(angle(az - q[1] - age * v0))
                if confirmed:
                    residual = abs(angle(az - last[2] - v1 * (now - last[0])))
                    if residual > 0.25 * span:
                        continue
                if residual > 0.77 * span or np.sin(old[1] - az) * v1 < 0:
                    continue
                candidates.append((residual / span, j, key))
        # Ambiguous matches cannot change a heading.
        for _, j, key in candidates:
            if sum(int(a == j or b == key) for _, a, b in candidates) != 1:
                continue
            src, yaw = self.unoccluded[key]
            row = list(current[j])
            row[7] = angle(yaw - eye[2])
            row[4] = angle(row[4] + angle(row[7] - current[j][7]))
            if any(j != k and collides(row, sizes[j], u, sizes[k]) for k, u in enumerate(current)):
                continue
            current[j] = row
            self.applied[j] = (*src[:4], "recovered", round(now - self.angular[key][-1][0], 3), True)

            c, n = refs[j][0]
            self.revived[c, n, tuple(rows[j][:2])] = (now, key, self.hits[c, n][-1][1])

    def integrate(self, now, ego, delay, rows, sizes, targets, refs, masks):
        eye, view = ego.pose(), ego.pose(delay)
        states, history, active, anchors = {}, {}, set(), []
        output = list(rows)
        predicted, presentation = {}, {}
        parked = {}
        axes = rot(view[2])
        for j, (base, target) in enumerate(zip(rows, targets, strict=True)):
            key = tuple(base[:2])
            old = self.live.get(key)
            if old and not 0 < now - old.time <= 0.14:
                old = None
            history[j] = old
            src = self.applied.get(j)
            point, yaw = world_pose(target[5:8], eye)
            v = np.array(target[8:10])
            stamp = now if src else -1e8
            pending = None
            if src and len(refs[j]) <= 1:
                # An angular match across a road is much better evidence for
                # orientation than depth. Keep both range estimates in play.
                origin, _ = world_pose(base[5:8], eye)
                trust = max(sizes[j][0], min(2.2 * sizes[j][1], 0.32 * hypot(*target[5:7])))
                point = origin + clamp(point - origin, trust)
            if old:
                dt = now - old.time
                step = dt + delay - old.delay
                pred = old.centre + dt * old.v
                predicted[j] = pred
                # A different vehicle can take a local detection ID during an
                # overlap. Do not turn on a single incompatible assignment.
                if (
                    src
                    and old.source
                    and src[0] != old.source[0]
                    and abs(angle(yaw - old.yaw)) > 0.85
                    and old.pending != src[0]
                ):
                    pending = src[0]
                    src = None
                    point, yaw = world_pose(base[5:8], eye)
                    v = np.array(base[8:10])
                # At rest another track's broadside fit supports an axis.
                # It cannot establish a reversal of a confirmed front end.
                if (
                    src
                    and old.source
                    and src[4] == "join"
                    and hypot(*v) < 1.0
                    and abs(angle(yaw - old.yaw)) > 2.55
                ):
                    yaw = angle(yaw + pi)
                parallax = abs(ego.speed) > 1.0 and base[13] in ("stopped", "unknown")
                still_axis = parallax and old.source and old.source[4] == "own" and hypot(*old.v) < 0.55
                if not src and old.source and now - old.last <= (0.22 if still_axis else 0.105):
                    point, yaw, v = pred, old.yaw, old.v
                    src, stamp = old.source, old.last
                elif not src and not old.source and hypot(*(point - pred)) < 0.77:
                    states[key] = State(now, delay, point, yaw, v, stamp, None)
                    # The upstream renderer may extrapolate from a noisy
                    # finite difference instead of the filtered velocity.
                    if delay > 1e-6:
                        show = (pred + delay * old.v - view[:2]) @ axes
                        if hypot(base[2] - show[0], base[3] - show[1]) > 0.83:
                            display = (point + delay * v - view[:2]) @ axes
                            if hypot(*(display - show)) < 0.8:
                                presentation[j] = display
                    continue
                else:
                    if not src and old.source:
                        # Ease back to the ordinary model after losing support.
                        # Do not reset the range just because a camera changed.
                        stamp = old.last
                        src = old.source
                    turn = angle(yaw - old.yaw)
                    # This is an estimator correction rate, not a steering
                    # rate. A directly observed crossing can converge faster.
                    handoff = src and (src[4] != "own" or hypot(*v) > 2.4)
                    cap = min(0.115, (2.55 if handoff else 2.3) * step)
                    yaw = angle(old.yaw + np.clip((1 - exp(-step / 0.060)) * turn, -cap, cap))
                    if src and stamp != now and abs(turn) < 0.02 and hypot(*(point - pred)) < 0.13:
                        yaw = angle(base[7] + eye[2])
                        src = None
                    gain = 1 - exp(-step / 0.048) if src else 1.0
                    point = pred + clamp((point - pred) * gain, min(0.395, 11.8 * step))
                    v = old.v + clamp(v - old.v, min(6.0, step * 124.0))
            elif not src:
                states[key] = State(now, delay, point, yaw, v, stamp, None)
                continue
            # A side profile can constrain the axis of a parked vehicle much
            # better than its depth. A new angle must not pull the vehicle
            # along the camera ray. Keep the world anchor while the same
            # stationary hypothesis is supported, even during a short gap.
            if old and src and src[4] == "own" and len(refs[j]) <= 1 and parallax and hypot(*v) < 0.55:
                parked[j] = 0.0 if base[13] == "stopped" or not refs[j] else 1.35 * step
                point = old.centre.copy()
                v = np.zeros(2)
            elif src and len(refs[j]) <= 1:
                # With only one bearing, the silhouette primarily measures yaw.
                # Keep the IMM range and speed authoritative. Blend only a small
                # fraction of the bounded proposal, with no second pixel update.
                measured = world_pose(base[5:8], eye)[0]
                speed = np.array(base[8:10])
                if old:
                    point = pred + clamp(measured - pred + 0.10 * (point - measured), 0.61)
                    v = speed + 0.06 * (v - speed)
                else:
                    point, v = measured, speed
            states[key] = State(now, delay, point, yaw, v, stamp, src, pending)
            active.add(j)
            if (
                src
                and (j in parked or len(refs[j]) > 1)
                and stamp == now
                and src[4] not in ("axis", "recovered")
            ):
                for c, n in refs[j]:
                    m = masks[c, n]
                    l, t, r, b = m["box"]
                    if (
                        m["score"] > 0.44
                        and min(l, t, 640 - r, 416 - b) > 3
                        and r - l > 17
                        and b - t > 11
                    ):
                        anchors.append((j, c, [*point, yaw], 0.5 * (r + l), b - t))
                        break

        # Reprojection is a soft constraint, subject to the same per-ID
        # innovation budget as the pose that was used to compute it.
        if anchors:
            ids, cams, poses, centres, high = zip(*anchors)
            bounds, jac, near = self.rig.envelopes(
                cams, eye, np.asarray(poses), np.asarray([sizes[i] for i in ids])
            )
            for i, c, u, h, b, J, z in zip(ids, cams, centres, high, bounds, jac, near):
                if z < 1.0:
                    continue
                s = states[tuple(rows[i][:2])]
                ray = s.centre - eye[:2] - rot(eye[2]) @ self.models[c][6:8]
                if hypot(*ray) < 1.0:
                    continue
                side = np.array([ray[1], -ray[0]]) / hypot(*ray)
                diff = u - 0.5 * (b[0] + b[2])
                slope = 0.5 * (J[0] + J[2]) @ side
                if abs(slope) < 0.5 or abs(diff) > 1.5 * h:
                    continue
                adj = s.centre + clamp(0.85 * side * diff / slope, 1.30)
                if i in parked:
                    # Damp subpixel fluctuations. Follow persistent bearing
                    # residuals across the ray, without fitting depth again.
                    adj = s.centre + clamp((adj - s.centre) * 0.34, parked[i])
                elif history[i]:
                    pred = predicted[i]
                    adj = pred + clamp(adj - pred, 0.445)
                s.centre = adj

        def encode(j, p, yaw, v):
            obs = local_pose(p, yaw, eye)
            show = local_pose(p + v * delay, yaw, view)
            r = list(rows[j])
            r[2:12] = [round(float(x), 6) for x in (*show, *obs, *v, *ego.relative(p, v)[2:])]
            return r

        for j in active:
            s = states[tuple(rows[j][:2])]
            output[j] = encode(j, s.centre, s.yaw, s.v)

        # Avoid introducing new overlaps on either clock. Search from
        # the predicted centre before considering an uncorrected footprint.
        def conflict(j, row):
            return any(
                j != i
                and collides(row, sizes[j], r, sizes[i])
                and not collides(rows[j], sizes[j], rows[i], sizes[i])
                for i, r in enumerate(output)
            )

        def separate(j):
            # The four separating axes of two oriented footprints give
            # candidate corrections without moving the other measurement.
            key = tuple(rows[j][:2])
            s, old = states[key], history[j]
            pred = predicted.get(j, s.centre)
            choices = []
            for k, r in enumerate(output):
                if k == j or not collides(output[j], sizes[j], r, sizes[k]):
                    continue
                other = states[tuple(rows[k][:2])]
                for yaw in (s.yaw, old.yaw) if old else (s.yaw,):
                    A, B = rot(yaw), rot(other.yaw)
                    axes = np.column_stack((A, B))
                    radius = 0.41 * (sizes[j][:2] @ abs(A.T @ axes) + sizes[k][:2] @ abs(B.T @ axes))
                    offsets = (s.centre - other.centre) @ axes
                    speed = (s.v - other.v) @ axes
                    for sign in (1.0, -1.0):
                        amounts = (
                            radius + 0.012 - sign * offsets - np.minimum(0.0, delay * sign * speed)
                        )
                        for direction, amount in zip(axes.T, amounts):
                            if amount <= 0:
                                continue
                            q = s.centre + direction * (sign * amount)
                            if hypot(*(q - pred)) > 0.79:
                                continue
                            trial = encode(j, q, yaw, s.v)
                            if not conflict(j, trial):
                                choices.append((amount + abs(angle(yaw - s.yaw)), q, yaw, trial))
            if not choices:
                return False
            _, s.centre, s.yaw, output[j] = min(choices, key=lambda u: u[0])
            return True

        def split(j):
            # Two previously overlapping observations may separate in one
            # sample. Share the innovation only along a separating axis on
            # which both new measurements support that separation.
            if history[j] is None or rows[j][12]:
                return False
            for k, r in enumerate(output):
                if (
                    k == j
                    or history[k] is None
                    or r[12]
                    or not collides(output[j], sizes[j], r, sizes[k])
                ):
                    continue
                a, b = (states[tuple(rows[i][:2])] for i in (j, k))
                if a.source or b.source:
                    continue
                A, B = rot(a.yaw), rot(b.yaw)
                axes = np.column_stack((A, B))
                radii = 0.41 * (sizes[j][:2] @ abs(A.T @ axes) + sizes[k][:2] @ abs(B.T @ axes))
                p, q = predicted[j], predicted[k]
                u, v = (world_pose(rows[i][5:8], eye)[0] for i in (j, k))
                best = None
                for axis, width in zip(axes.T, radii):
                    if axis @ (u - v) < 0:
                        axis = -axis
                    if min(axis @ (u - p), axis @ (q - v)) <= 0:
                        continue
                    gap = width + 0.012 - axis @ (p - q) - min(0.0, delay * (axis @ (a.v - b.v)))
                    if not 0 < gap < min(sizes[j][0], sizes[k][0]):
                        continue

                    def fit(centre, pred, normal):
                        delta = centre - pred
                        return pred + delta + normal * (gap * 0.5 - normal @ delta)

                    x, y = fit(a.centre, p, axis), fit(b.centre, q, -axis)
                    cost = max(hypot(*(x - p)), hypot(*(y - q)))
                    if cost > 0.5 * min(sizes[j][0], sizes[k][0]) or (best and cost >= best[0]):
                        continue
                    if max(hypot(*(x - u)), hypot(*(y - v))) >= max(hypot(*(p - u)), hypot(*(q - v))):
                        continue
                    oldj, oldk = output[j], output[k]
                    output[j], output[k] = encode(j, x, a.yaw, a.v), encode(k, y, b.yaw, b.v)
                    if not conflict(j, output[j]) and not conflict(k, output[k]):
                        best = (cost, x, y, output[j], output[k])
                    output[j], output[k] = oldj, oldk
                if best:
                    _, a.centre, b.centre, output[j], output[k] = best
                    return True
            return False

        while active:
            bad = [j for j in active if conflict(j, output[j])]
            if not bad:
                break
            if any(separate(j) for j in sorted(bad)):
                continue
            if any(split(j) for j in sorted(bad)):
                continue
            for j in sorted(bad, key=lambda j: (history[j] is not None, j in self.applied, j)):
                if not conflict(j, output[j]):
                    continue
                key = tuple(rows[j][:2])
                s, old = states[key], history[j]
                if old:
                    pred = predicted[j]
                    diff = s.centre - pred
                    for gain in (0.65, 0.30, 0.0):
                        q = pred + gain * diff
                        a = angle(old.yaw + gain * angle(s.yaw - old.yaw))
                        v = old.v + gain * (s.v - old.v)
                        row = encode(j, q, a, v)
                        if not conflict(j, row):
                            s.centre, s.yaw, s.v = q, a, v
                            output[j] = row
                            break
                    if not conflict(j, output[j]):
                        continue
                base = rows[j]
                p, a = world_pose(base[5:8], eye)
                states[key] = State(now, delay, p, a, np.array(base[8:10]), -1e8, None)
                output[j] = base
                active.remove(j)
        for j, display in presentation.items():
            if output[j] is not rows[j]:
                continue
            trial = list(output[j])
            trial[2:4] = [round(float(x), 6) for x in display]
            if not conflict(j, trial):
                output[j] = trial
        self.applied = {j: states[tuple(rows[j][:2])].source for j in active}
        self.live = states
        return output
