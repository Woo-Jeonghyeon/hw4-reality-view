"""Causal vehicle identities on top of synchronized multiview track proposals.

Pixel evidence comes from each current exposure. Numeric IDs and appearance
are separate: a detector can silently pass its box number to an occluder.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import atan2, cos, hypot, sin

import cv2
import numpy as np

from hw4_shared_views import SharedViews
from hw4_track_visibility import collides
from hw4_vehicle_motion import angle, local_pose, rot, world_pose
from refit_hw4_public import rays


@dataclass(slots=True)
class Observation:
    ref: tuple
    rect: tuple
    signature: np.ndarray
    silhouette: np.ndarray
    bearing: float
    span: float
    score: float
    clipped: bool
    patch: np.ndarray

    @property
    def x(self):
        return (self.rect[0] + self.rect[2]) * 0.5

    @property
    def width(self):
        return self.rect[2] - self.rect[0]

    @property
    def height(self):
        return self.rect[3] - self.rect[1]


def describe(model, ref, item, bgr):
    """Compact masked colour/contrast profile of the roof, belt and body."""
    l, t, r, b = item["box"]
    w, h = r - l, b - t
    if min(w, h) < 6 or not item.get("poly") or bgr is None or item["score"] < 0.17:
        return None
    if bgr.shape[:2] != (h, w):
        raise ValueError("Unaligned RGB crop")
    scale = np.array([40.0 / w, 24.0 / h])
    poly = np.rint((np.asarray(item["poly"]) - [l, t]) * scale).astype("int32")
    shape = cv2.fillPoly(np.zeros((24, 40), np.uint8), [poly], 1)
    if cv2.countNonZero(shape) < 165:
        return None
    img = cv2.resize(bgr, (40, 24), interpolation=cv2.INTER_LINEAR)
    inner = cv2.erode(shape, np.ones((3, 3), np.uint8))

    def band(a, b):
        mask = inner[a:b]
        if cv2.countNonZero(mask) < 8:
            mask = shape
            a, b = 0, 24
        mu, sd = cv2.meanStdDev(img[a:b], mask=mask)
        blue, green, red = mu.flat
        return (green, 1.6 * (blue - red), 1.4 * (green - red), 0.55 * sd[1, 0])

    sig = np.asarray([*band(2, 10), *band(10, 18), *band(7, 21)])
    ray = rays(model, np.array([[l, (t + b) / 2], [r, (t + b) / 2]]))
    az = atan2(*ray[0, :2])
    width = angle(atan2(*ray[1, :2]) - az)
    return Observation(
        ref,
        (l, t, r, b),
        sig,
        shape,
        angle(az + width * 0.5),
        abs(width),
        float(item["score"]),
        min(l, t, 640 - r, 416 - b) < 3,
        img,
    )


def extract(models, masks, crops):
    return {
        q: o
        for q, m in masks.items()
        if (o := describe(models[q[0]], q, m, crops.get(q))) is not None
    }


def distance(a, b):
    # Downweight the roof, which is view dependent.
    diff = a - b
    return 0.19 * hypot(*diff[:4]) + 0.43 * hypot(*diff[4:8]) + 0.38 * hypot(*diff[8:])


def mask_iou(a, b, dx=0.0, dy=0.0):
    """Warp the older silhouette by the predicted image motion, then intersect."""
    l, t, r, d = a.rect
    x, y, u, v = b.rect
    if r + dx <= x or d + dy <= y or l + dx >= u or t + dy >= v:
        return 0.0
    warp = np.array(
        [
            [a.width / b.width, 0.0, (l + dx - x) * 40 / b.width],
            [0.0, a.height / b.height, (t + dy - y) * 24 / b.height],
        ]
    )
    warped = cv2.warpAffine(a.silhouette, warp, (40, 24), flags=cv2.INTER_NEAREST)
    hits = cv2.countNonZero(cv2.bitwise_and(warped, b.silhouette))
    total = cv2.countNonZero(b.silhouette) + cv2.countNonZero(
        a.silhouette
    ) * a.width * a.height / (b.width * b.height)
    return min(1.0, hits / max(1.0, total - hits))


def bounded(delta, cap):
    return delta * min(1.0, cap / max(1e-8, hypot(*delta)))


def encode(row, eye, display, ego, delay, point, yaw, vel):
    cap = local_pose(point, yaw, eye)
    show = local_pose(point + delay * vel, yaw, display)
    result = list(row)
    result[2:12] = [
        round(float(v), 6) for v in (*show, *cap, *vel, *ego.relative(point, vel)[2:])
    ]
    return result


@dataclass
class Record:
    row: list
    point: np.ndarray
    yaw: float
    vel: np.ndarray
    time: float
    views: dict
    last: float
    size: np.ndarray


@dataclass
class Anchor:
    key: tuple
    sample: Observation
    eye: np.ndarray
    time: float
    last: float
    hits: int = 1
    risk: bool = False
    saved: Record | None = None
    blocked: float = 0.0


@dataclass
class Crossing:
    key: tuple
    sample: Observation
    last: Observation
    time: float
    az: float
    rate: float
    start: float
    interrupted: bool = False
    lens_time: float = 0.0
    hits: int = 0


def shifted(a, b, speed, dt):
    return mask_iou(a, b, *(speed * dt))


def support(a, b):
    """Fraction of the template still visible at the original sensor pixels."""
    l, t, r, d = a.rect
    x, y, u, v = b.rect
    warp = np.array(
        [
            [b.width / a.width, 0.0, (x - l) * 40 / a.width],
            [0.0, b.height / a.height, (y - t) * 24 / a.height],
        ]
    )
    pixel = cv2.warpAffine(b.patch, warp, (40, 24))
    overlap = cv2.warpAffine(b.silhouette, warp, (40, 24), flags=cv2.INTER_NEAREST)
    visible = cv2.inRange(cv2.absdiff(pixel, a.patch), (0, 0, 0), (14, 14, 14))
    return cv2.countNonZero(a.silhouette & overlap & visible) / cv2.countNonZero(
        a.silhouette
    )


def motion(history):
    """Estimate angular velocity and local motion without fitting hidden pixels."""
    t0, a, _, _ = history[-1]
    pairs = [
        (t0 - t, angle(a - b), dx, dy)
        for t, b, dx, dy in history
        if 0.08 < t0 - t < 0.34
    ]
    if not pairs:
        return 0.0, np.zeros(2)
    _, delta, x, y = pairs[0]
    dt = pairs[0][0]
    return delta / dt, np.array([history[-1][2] - x, history[-1][3] - y]) / dt


class IdentityBank:
    """Confirm ownership before accepting a handoff. All memory is stream-local."""

    def __init__(self, models):
        self.models = models
        self.records = {}
        self.slots = {}
        self.walk = {}
        self.paths = defaultdict(lambda: deque(maxlen=14))
        self.displaced = {}
        self.retired = set()
        self.restored = {}
        self.clock = -1.0
        self.actions = {}
        self.history = {}
        self.aliases = {}
        self.measured = {}
        self.shared = SharedViews(models)
        self.visible = set()

    def _parked(self, now, eye, ego, by_ref, obs):
        # A fixed silhouette is only useful for re-identification when the
        # camera itself hasn't moved. A departing car must be able to leave.
        matches = {}
        claimed = set()
        protected = set()
        if abs(ego.speed) > 0.40:
            self.slots.clear()
            self.walk.clear()
            self.displaced.clear()
            return matches, claimed, protected
        for tag, a in list(self.slots.items()):
            key = a.key
            s = a.sample
            if (
                now - a.last > 1.02
                or hypot(*(a.eye[:2] - eye[:2])) > 0.24
                or abs(angle(eye[2] - a.eye[2])) > 0.012
                or key not in self.records
            ):
                del self.slots[tag]
                continue
            candidates = []
            rivals = []
            for o in obs.values():
                if o.ref[0] != s.ref[0] or o.ref in claimed:
                    continue
                if abs(o.x - s.x) > (s.width + o.width) * 0.65:
                    continue
                sim = mask_iou(s, o)
                diff = distance(s.signature, o.signature)
                stable = support(s, o) if sim > 0.05 else 0.0
                if sim > 0.05 and (diff > 26 or stable < 0.26):
                    rivals.append(o)
                if sim > 0.24 and diff < 32 and stable > 0.24:
                    candidates.append(
                        (stable + 0.2 * sim - 0.006 * diff, sim, diff, o, stable)
                    )
            best = max(candidates, key=lambda c: c[0], default=None)
            old = self.records[key]
            guarded = a.hits >= 10 and a.last - a.time >= 0.32
            if (
                guarded
                and not a.risk
                and (
                    rivals
                    or (
                        best
                        and best[1] > 0.68
                        and best[2] < 15
                        and by_ref.get(best[3].ref) not in (key, None)
                        and now - a.last > 0.06
                    )
                )
            ):
                a.risk = True
                a.saved = old
                a.blocked = now
            if a.risk:
                if rivals:
                    a.blocked = now
                if (
                    best
                    and (
                        best[4] > 0.65
                        or (
                            best[4] > 0.39 and best[4] > 0.78 * best[1] and best[2] < 15
                        )
                    )
                    and best[2] < 24
                    and best[3].score > 0.24
                ):
                    o = best[3]
                    self.restored[o.ref] = now
                    matches[key] = o
                    claimed.add(o.ref)
                    a.last = now
                    a.hits += 1
                    protected.add(key)
                elif now - a.last < (
                    0.98 if rivals or best or now - a.blocked < 0.22 else 0.47
                ):
                    protected.add(key)
                else:
                    del self.slots[tag]
                    continue
            elif (
                best
                and best[1] > 0.74
                and best[4] > 0.72
                and best[2] < 19
                and by_ref.get(best[3].ref) == key
            ):
                a.hits += 1
                a.last = now
                if a.hits <= 4:
                    a.sample = best[3]
            elif not guarded or now - a.last > 0.30:
                del self.slots[tag]
                continue
            for o in rivals if a.risk else ():
                owner = by_ref.get(o.ref)
                if (
                    owner is None
                    or owner == key
                    or owner in self.walk
                    or owner in protected
                    or owner in self.displaced
                ):
                    continue
                h = self.paths.get((owner, o.ref[0]))
                v = self.records.get(owner)
                if not h or len(h) < 4 or now - h[-1][0] > 0.12 or v is None:
                    continue
                rate, _ = motion(h)
                prev = v.views.get(o.ref[0])
                if (
                    prev is None
                    or abs(rate) < 0.12
                    or abs(rate) > 2.2
                    or prev.width < 25
                ):
                    continue
                if distance(prev.signature, o.signature) > 31:
                    continue
                self.walk[owner] = Crossing(
                    owner, prev, prev, h[-1][0], h[-1][1], rate, now
                )
            if a.risk:
                for o in obs.values():
                    if (
                        o.ref[0] == s.ref[0]
                        and o.ref not in claimed
                        and mask_iou(s, o) > 0.18
                        and support(s, o) > 0.19
                        and distance(s.signature, o.signature) < 25
                    ):
                        self.suspect.add(o.ref)
        for ref, key in by_ref.items():
            if (
                ref not in obs
                or key in protected
                or key in self.walk
                or key in self.displaced
                or (key, ref[0]) in self.slots
            ):
                continue
            o = obs[ref]
            if o.width >= 26 and o.height >= 15 and o.score > 0.42:
                self.slots[key, ref[0]] = Anchor(key, o, eye.copy(), now, now)
        return matches, claimed, protected

    def _cross(self, now, eye, by_ref, obs, matches, claimed, protected):
        # Only activate after overlapping a supported, stationary silhouette.
        # Across lenses use signed angular travel, not image-space overlap.
        bids = []
        for key, w in list(self.walk.items()):
            age = now - w.time
            hidden = any(
                a.risk
                and a.sample.ref[0] == w.last.ref[0]
                and abs(angle(a.sample.bearing + eye[2] - w.az)) < 0.95 * a.sample.span
                for a in self.slots.values()
            )
            limit = 0.82 if hidden and w.hits >= 6 else 0.42
            if age > limit or now - w.start > 3.6 or key not in self.records:
                self.displaced[key] = now
                self.retired.add(key)
                del self.walk[key]
                continue
            old = w.last
            forecast = w.az + age * w.rate
            h = self.paths.get((key, old.ref[0]))
            speed = motion(h)[1] if h else np.zeros(2)
            for ref, o in obs.items():
                if ref in claimed or o.score < 0.21 or ref in self.restored:
                    continue
                diff = distance(w.sample.signature, o.signature)
                if diff > 34 or o.height < 0.44 * w.sample.height:
                    continue
                same = ref[0] == old.ref[0]
                az = angle(o.bearing + eye[2])
                err = abs(angle(az - forecast))
                travel = angle(az - w.az) * np.sign(w.rate)
                if travel < -0.027 or err > max(0.095, 0.6 * old.span) + age * 0.32:
                    continue
                if ref in self.suspect and old.ref != ref:
                    continue
                continuity = 0.0
                if same:
                    if (
                        abs(o.x - old.x)
                        > max(o.width, old.width) * 0.9
                        + max(
                            abs(speed[0]), abs(w.rate) * old.width / max(0.01, old.span)
                        )
                        * age
                    ):
                        continue
                    continuity = shifted(old, o, speed, age)
                    if ref != old.ref and continuity < 0.13 and err > 0.046:
                        continue
                    if o.clipped and diff > 27:
                        continue
                else:
                    if not (old.clipped or o.clipped) or travel < 0.005 or diff > 26:
                        continue
                    if now - w.lens_time < 0.3:
                        continue
                # Prefer the moving contour over the background edge it uncovers.
                merit = (
                    1.0
                    - diff / 48.0
                    - err * 4.0
                    + 0.23 * continuity
                    + 0.14 * (ref == old.ref)
                    + 0.14 * (by_ref.get(ref) == key)
                )
                if merit > 0.24:
                    bids.append((merit, key, ref, az, same))
        winners = set()
        for merit, key, ref, az, same in sorted(bids, reverse=True):
            if key in winners or ref in claimed:
                continue
            w = self.walk[key]
            o = obs[ref]
            if not same:
                w.lens_time = now
                w.interrupted = True
            elif not o.clipped and now - w.lens_time > 0.14:
                rate = angle(az - w.az) / max(0.01, now - w.time)
                if 0.1 < abs(rate) < 1.6 and rate * w.rate > 0:
                    w.rate = 0.82 * w.rate + 0.18 * rate
            w.hits += 1
            w.az = az
            w.last = o
            w.time = now
            matches[key] = o
            claimed.add(ref)
            winners.add(key)
        for key, w in self.walk.items():
            if key not in winners:
                w.interrupted = True
                claimed.add(w.last.ref)
            protected.add(key)

    def _links(self, now, eye, proposed, obs):
        """Rejoin split camera tracks with aligned masks and a second appearance cue."""
        alive = {k for k in proposed}
        self.aliases = {
            k: v
            for k, v in self.aliases.items()
            if v not in alive
            and v in self.records
            and now - self.records[v].time < 0.48
        }
        reserved = {k[0] for k in alive} | {v[0] for v in self.aliases.values()}
        candidates = []
        for key, (r, views, size) in proposed.items():
            if key in self.aliases or key in self.records or r[12] or len(views) != 1:
                continue
            o = obs.get(views[0])
            if not o or o.width < 16 or o.height < 9 or o.score < 0.26:
                continue
            point, yaw = world_pose(r[5:8], eye)
            for old, tr in self.records.items():
                gap = now - tr.last
                if (
                    old[0] in reserved
                    or old in self.displaced
                    or old in self.walk
                    or not 0.01 < gap < 0.46
                    or not np.array_equal(size, tr.size)
                ):
                    continue
                hist = self.history.get(old)
                if not hist or hist[2] < 2:
                    continue
                source, origin, _ = hist
                if not source:
                    continue
                predicted = tr.point + (now - tr.time) * tr.vel
                miss = hypot(*(predicted - point))
                if miss > min(4.0, 1.0 + 0.046 * hypot(*(predicted - eye[:2]))):
                    continue
                if abs(angle(yaw - tr.yaw)) > min(0.68, 0.12 + gap * 1.2):
                    continue
                if now - tr.time < 0.08 and miss > 0.65:
                    continue
                model = self.models[o.ref[0]]
                delta = (predicted - eye[:2]) @ rot(eye[2]) - model[6:8]
                az = atan2(*delta)
                error = abs(angle(o.bearing - az))
                if error > o.span * 0.55 + 0.022:
                    continue
                for prev in source.values():
                    colour = distance(prev.signature, o.signature)
                    if colour > 25:
                        continue
                    same = prev.ref[0] == o.ref[0]
                    known = prev.ref == o.ref
                    if same:
                        v = (origin[0] - origin[1][:2]) @ rot(origin[1][2]) - model[6:8]
                        shift = (
                            angle(az - atan2(*v)) * prev.width / max(0.001, prev.span)
                        )
                        ratio = hypot(*v) / max(0.1, hypot(*delta))
                        dy = (prev.rect[3] - 207.5) * (ratio - 1.0)
                        overlap = mask_iou(prev, o, shift, dy)
                        if overlap < (0.19 if known else 0.55):
                            continue
                    else:
                        if (
                            not (prev.clipped or o.clipped)
                            or gap > 0.22
                            or colour > 17
                            or miss > 1.8
                        ):
                            continue
                        overlap = 0.0
                    benefit = (
                        0.31 * known
                        + 0.32 * overlap
                        + 0.31 * (1 - colour / 30)
                        + 0.18 * (1 - miss / 4)
                        - 1.7 * error
                    )
                    if benefit > (0.50 if same else 0.30):
                        candidates.append((benefit, key, old))
        # Refuse both alternatives when two nearly identical cars are plausible.
        for score, key, old in sorted(candidates, reverse=True):
            if old[0] in reserved or key in self.aliases:
                continue
            if any(
                (k == key or a == old) and (k, a) != (key, old) and score - b < 0.12
                for b, k, a in candidates
            ):
                continue
            self.aliases[key] = old
            reserved.add(old[0])
        mapped = {}
        for key, (r, views, s) in proposed.items():
            dst = self.aliases.get(key, key)
            if dst != key:
                r = [*dst, *r[2:]]
                self.actions[dst] = "reid"
            mapped[dst] = (r, views, s)
        return mapped

    def step(self, now, ego, delay, rows, refs, obs, sizes):
        if now <= self.clock:
            raise ValueError("Non-monotonic tracking time")
        self.clock = now
        self.actions = {}
        self.restored = {ref: t for ref, t in self.restored.items() if now - t < 0.16}
        self.suspect = set()
        eye = ego.pose()
        display = ego.pose(delay)
        proposed = {
            tuple(r[:2]): (r, [tuple(q) for q in v], s)
            for r, v, s in zip(rows, refs, sizes, strict=True)
        }
        self.history = {k: v for k, v in self.history.items() if k in self.records}
        self.measured = {k: v for k, v in self.measured.items() if k in self.records}
        proposed = self._links(now, eye, proposed, obs)
        by_ref = {
            q: key
            for key, (r, views, _) in proposed.items()
            if not r[12]
            for q in views
        }
        self.records = {k: r for k, r in self.records.items() if now - r.time < 1.0}
        self.paths = defaultdict(
            lambda: deque(maxlen=14),
            {k: v for k, v in self.paths.items() if now - v[-1][0] < 0.52},
        )
        matches, claimed, protected = self._parked(now, eye, ego, by_ref, obs)
        self._cross(now, eye, by_ref, obs, matches, claimed, protected)
        claimed.update(self.suspect)
        result = {}
        for key in sorted(protected):
            rec = self.records[key]
            o = matches.get(key)
            dt = now - rec.time
            w = self.walk.get(key)
            if w:
                if not o and now - w.time > 0.82:
                    continue
                if (
                    not w.interrupted
                    and o
                    and by_ref.get(o.ref) == key
                    and len(proposed[key][1]) == 1
                ):
                    result[key] = proposed[key]
                    continue
                point = rec.point + rec.vel * dt
                yaw = rec.yaw
                vel = rec.vel.copy()
                if o:
                    origin = eye[:2] + rot(eye[2]) @ self.models[o.ref[0]][6:8]
                    axis = np.array([cos(w.az), -sin(w.az)])
                    residual = axis @ (origin - point)
                    gain = 0.20 if o.clipped else 0.45
                    point += axis * np.clip(gain * residual, -0.43, 0.43)
                    desired = np.clip(w.rate * hypot(*(point - origin)), -28.0, 28.0)
                    vel += axis * np.clip(0.20 * (desired - vel @ axis), -1.4, 1.4)
                    yaw = angle(
                        yaw + np.clip(angle(atan2(*vel) - yaw), -2.0 * dt, 2.0 * dt)
                    )
                state = "moving"
            else:
                a = next(a for a in self.slots.values() if a.key == key and a.risk)
                point = a.saved.point
                yaw = a.saved.yaw
                vel = np.zeros(2)
                state = "stopped"
            row = encode(rec.row, eye, display, ego, delay, point, yaw, vel)
            if o:
                row[12:] = [0, state, "observe", ego.seq, o.score, "observed"]
            else:
                row[12:] = [1, state, "predict", rec.row[15], 0.0, "mask"]
            result[key] = (row, [o.ref] if o else [], rec.size)
            self.actions[key] = ("cross" if w else "anchor") if o else "coast"
        for key, (r, v, s) in proposed.items():
            if key in protected:
                continue
            if any(q in claimed for q in v):
                self.displaced[key] = now
                continue
            if (
                key in self.displaced
                and now - self.displaced[key] < 0.5
                and (r[12] or key in self.retired)
            ):
                continue
            result[key] = (r, v, s)
        self.displaced = {k: t for k, t in self.displaced.items() if now - t < 0.7}
        self.retired.intersection_update(self.displaced)
        self._bridge(now, eye, display, ego, delay, result, obs, claimed, protected)
        for key, (row, v, s) in list(result.items()):
            old = self.records.get(key)
            if row[12] and (old is None or key not in self.measured):
                result.pop(key)
                continue
            if row[12] and row[15] != self.measured[key]:
                row = list(row)
                row[15] = self.measured[key]
                result[key] = (row, v, s)
            elif not row[12]:
                self.measured[key] = ego.seq
            point, yaw = world_pose(row[5:8], eye)
            views = {ref[0]: obs[ref] for ref in v if ref in obs and not row[12]}
            if views:
                self.history[key] = (
                    views,
                    (point, eye.copy()),
                    self.history.get(key, (0, 0, 0))[2] + 1,
                )
            for c, o in views.items():
                self.paths[key, c].append(
                    (now, angle(o.bearing + eye[2]), o.x, (o.rect[1] + o.rect[3]) / 2)
                )
            self.records[key] = Record(
                row,
                point,
                yaw,
                np.asarray(row[8:10]),
                now,
                views,
                now if not row[12] else old.last,
                s,
            )
        merged = self.shared.step(now, eye, result, obs, distance)
        self.visible = set(merged)
        return list(merged.values())

    def _bridge(self, now, eye, display, ego, delay, result, obs, claimed, protected):
        """A missing depth may still have a unique, live 2-D silhouette."""
        taken = {q for r, v, s in result.values() for q in v} | claimed
        ids = {k[0] for k in result}
        for key, old in self.records.items():
            if (
                key[0] in ids
                or key in protected
                or key in self.displaced
                or now - old.time > 0.08
                or key not in self.visible
                or key not in self.history
            ):
                continue
            history, origin, count = self.history[key]
            gap = now - old.last
            still = old.row[13] == "stopped"
            if count < 3 or gap > (0.33 if still else 0.16):
                continue
            point = old.point + (now - old.time) * old.vel
            for a in history.values():
                o = obs.get(a.ref)
                if (
                    o is None
                    or o.ref in taken
                    or min(o.height, o.width) < 10
                    or o.score < 0.28
                ):
                    continue
                if distance(a.signature, o.signature) > 21:
                    continue
                model = self.models[o.ref[0]]
                ray = (origin[0] - origin[1][:2]) @ rot(origin[1][2]) - model[6:8]
                vec = (point - eye[:2]) @ rot(eye[2]) - model[6:8]
                travel = angle(atan2(*vec) - atan2(*ray))
                if abs(angle(o.bearing - atan2(*vec))) > 0.5 * o.span + 0.016:
                    continue
                dx = travel * a.width / max(0.001, a.span)
                dy = (a.rect[3] - 207.5) * (hypot(*ray) / max(0.1, hypot(*vec)) - 1.0)
                if mask_iou(a, o, dx, dy) < 0.51:
                    continue
                r = encode(old.row, eye, display, ego, delay, point, old.yaw, old.vel)
                r[12:] = [1, old.row[13], "predict", old.row[15], 0.0, "mask"]
                if any(collides(r, old.size, b, s) for b, v, s in result.values()):
                    continue
                result[key] = (r, [o.ref], old.size)
                self.actions[key] = "support"
                taken.add(o.ref)
                ids.add(key[0])
                break
            else:
                # Missing silhouette, no new depth. Require recent repeated
                # support and a clear predicted footprint. Do not revive a
                # previously hidden duplicate or extend another prediction.
                if count < 5 or key in self.shared.pairs or gap > 0.143:
                    continue
                if old.row[12] and old.row[17:] != ["short"]:
                    continue
                if any(a.ref in taken or a.ref in obs for a in history.values()):
                    continue
                samples = [
                    a
                    for a in history.values()
                    if not a.clipped
                    and a.score > 0.24
                    and a.width >= 16
                    and len(self.paths.get((key, a.ref[0]), ())) >= 4
                ]
                if not samples:
                    continue
                quality = max(
                    min(1.0, o.score) * min(1.0, o.height / 18.0) for o in samples
                )
                if gap > 0.044 + quality * 0.087 + 0.025 * still:
                    continue
                r = encode(old.row, eye, display, ego, delay, point, old.yaw, old.vel)
                if any(
                    collides(r, old.size, b, s) or hypot(r[5] - b[5], r[6] - b[6]) < 2.5
                    for b, _, s in result.values()
                ):
                    continue
                r[12:] = [1, old.row[13], "predict", old.row[15], 0.0, "short"]
                result[key] = (r, [], old.size)
                self.actions[key] = "short"
                ids.add(key[0])
