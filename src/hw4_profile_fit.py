"""Short, causal vehicle orientation hypotheses from calibrated silhouettes."""

from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin

import cv2
import numpy as np

from hw4_vehicle_motion import angle, rot
from refit_hw4_public import rays


@dataclass(slots=True)
class Profile:
    time: float
    view: tuple
    eye: np.ndarray
    mid: float
    half: float
    high: float
    low: float
    aspect: float
    face: float
    camera_height: float
    pixels: float
    quality: float

    @property
    def extent(self):
        return self.high - self.low


def extract(now, ego, model, ref, mask):
    """Normalize the mask about the horizon of its own ray, not the optical centre."""
    l, t, r, b = mask["box"]
    if (
        min(l, t, 640 - r, 416 - b) < 3.0
        or r - l < 25.0
        or b - t < 12.0
        or mask["score"] < 0.40
        or mask.get("cls", 2) not in (2, 7)
    ):
        return
    poly = mask.get("poly")
    if poly is None or len(poly) < 3:
        return
    uv = np.asarray(poly, dtype=float).reshape(-1, 2)
    if not np.isfinite(uv).all() or min(np.ptp(uv, axis=0)) < 7.0:
        return
    beam = rays(model, uv)
    x, y, z = beam.T
    mid = atan2(x.mean(), y.mean())
    s, c = sin(mid), cos(mid)
    length = x * s + y * c
    if length.min() <= 0.0:
        return
    u = (x * c - y * s) / length
    v = z / length
    low, high = v.min(), v.max()
    left, right = u.min(), u.max()
    if high - low < 0.003 or right - left < 0.01:
        return
    aspect = (right - left) / (high - low)
    if not 1.02 < aspect < 3.9:
        return
    # The hood is usually lower than the luggage compartment. This is a
    # signed, weak cue, used only in a consensus with other exposures.
    points = np.rint(np.c_[(u - left) * 79 / (right - left), (v - low) * 39 / (high - low)]).astype(
        np.int32
    )
    region = np.zeros((40, 80), np.uint8)
    cv2.fillPoly(region, [points], 1)
    area = float(region.mean())
    if not 0.51 <= area <= 0.94:
        return
    face = (float(region[:, 3:23].sum()) - float(region[:, -23:-3].sum())) / 800.0
    a, beta = atan2(left, 1.0), atan2(right, 1.0)
    center = angle(ego[2] + mid + 0.5 * (a + beta))
    quality = mask["score"] * min(1.0, (r - l) / 55.0)
    return Profile(
        now,
        ref,
        ego[:2] + rot(ego[2]) @ model[6:8],
        center,
        0.5 * (beta - a),
        high,
        low,
        aspect,
        face,
        model[4],
        r - l,
        quality,
    )


@dataclass
class Fit:
    position: np.ndarray
    velocity: np.ndarray
    yaw: float
    loss: float
    margin: float
    sigma: float
    side: float
    face: float
    sweep: float
    support: int
    rms: float
    dynamic: bool


def grid(profiles, size, ref):
    """Fit a fixed or translating oriented shape at the last observation.

    At a trial yaw both tangent supports are known. The remaining unknowns
    are the current centre and a signed speed along that axis. Eliminate
    the centre analytically. One Schur complement compares both directions
    of travel for every candidate. Never infer a sign from width alone.
    """
    if len(profiles) < 4 or profiles[-1].time - profiles[0].time < 0.094:
        return
    n = len(profiles)
    arr = np.array(
        [
            [
                p.time,
                *p.eye,
                p.mid,
                p.half,
                p.extent,
                p.low,
                p.camera_height,
                p.aspect,
                p.face,
                p.quality,
            ]
            for p in profiles
        ]
    )
    clock = arr[:, 0] - arr[-1, 0]
    eyes = arr[:, 1:3] - arr[-1, 1:3]
    mid, half, height, lower, alt, aspect, face, q = arr[:, 3:].T
    q = q * np.exp(clock / 1.3)
    axis = ref + np.arange(-30, 30) * pi / 60.0
    f = np.c_[np.sin(axis), np.cos(axis)]
    line = np.c_[np.sin(mid), np.cos(mid)]
    normal = np.c_[line[:, 1], -line[:, 0]]
    delta = mid[:, None] - axis

    def radius(t, w, l):
        a, b = np.abs(np.cos(t)), np.abs(np.sin(t))
        return 0.5 * (w * a + l * b) - 0.38 * (a + b - 1.0)

    left = radius(delta - half[:, None], *size[:2])
    right = radius(delta + half[:, None], *size[:2])
    near = radius(delta, size[1], size[0]) * 0.83
    center = 0.5 * (left - right) / np.cos(half[:, None])
    width = 2.0 * np.sin(half)
    depth = np.maximum(4.0, np.minimum(105.0, size[2] / height + 1.0))
    tx = np.sum(eyes * normal, axis=1)
    ty = np.sum(eyes * line, axis=1)
    a = np.stack([normal, line * width[:, None], line * height[:, None], line * lower[:, None]], axis=1)
    b = np.stack(
        [
            center + tx[:, None],
            left + right + (width * ty)[:, None],
            size[2] + height[:, None] * (near + ty[:, None]),
            lower[:, None] * (near + ty[:, None]) - alt[:, None],
        ],
        axis=1,
    )
    s = np.stack(
        [0.097 + 0.003 * depth, 0.32 + 0.004 * depth, 0.19 + 0.0015 * depth, 0.4 + 0.012 * depth],
        axis=1,
    )
    scale = np.sqrt(q[:, None]) / s
    design = (a * scale[:, :, None]).reshape(-1, 2)
    rhs = (b * scale[:, :, None]).reshape(-1, len(axis))
    velocity = np.repeat(clock, 4)[:, None] * (design @ f.T)
    norm = design.T @ design
    both = np.linalg.solve(norm, design.T @ np.hstack((rhs, velocity)))
    fixed, jac = np.split(both, 2, axis=1)
    residual = rhs - design @ fixed
    reduced = velocity - design @ jac
    var = 1.0 / (np.sum(reduced**2, axis=0) + 1.0 / 18.0**2)
    speed = np.sum(residual * reduced, axis=0) * var
    moving = residual - reduced * speed

    # A near-flat residual surface does not certify the sign of motion.
    def loss(r):
        e = np.square(r).reshape(n, 4, -1)
        return np.sum(np.minimum(e, 20.0), axis=(0, 1)) / (3.0 * q.sum())

    static_cost = loss(residual)
    move_cost = loss(moving) + 0.12 + 0.10 * np.square(speed / 16.0)
    move_cost[abs(speed) > 38.0] = 1e3
    if hypot(*eyes[0]) > 2.0:
        move_cost += 0.44 * np.exp(-0.5 * (speed / 1.65) ** 2)
    score = np.minimum(static_cost, move_cost)
    # With little baseline, two near-equal width solutions can flank the
    # clear side-on view. Prefer a broadside among them only as a soft prior.
    broad = np.clip((aspect - 1.95) / 0.70, 0.0, 1.0)
    score += 0.33 * np.average((np.cos(mid[:, None] - axis) * broad[:, None]) ** 2, weights=q, axis=0)
    j = int(np.argmin(score))
    run = move_cost[j] < static_cost[j]
    v = speed[j] if run else 0.0
    position = fixed[:, j] - jac[:, j] * v + arr[-1, 1:3]
    delta = position - eyes - arr[-1, 1:3] + clock[:, None] * v * f[j]
    if np.min((line * delta).sum(1)) < 2.0:
        return
    yaw = axis[j]
    error = np.sum(delta * normal, axis=1) - center[:, j]
    rms = float(np.sqrt(np.average(error**2, weights=q)))
    weight = q * np.clip((aspect - 1.8) / 0.65, 0.0, 1.0)
    signed = np.sin(yaw - mid)
    signed_weight = weight * abs(signed)
    sign_vote = np.sum(weight * signed * np.clip(face, -0.45, 0.45)) / max(0.1, signed_weight.sum())
    if v < 0 or (v == 0 and sign_vote < 0):
        yaw = angle(yaw + pi)
    margin = score[np.abs(np.sin(axis - axis[j])) > 0.55].min() - score[j]
    return Fit(
        position,
        v * f[j],
        angle(yaw),
        float(score[j]),
        float(margin),
        float(np.sqrt(var[j])),
        float(np.average(aspect, weights=q)),
        float(abs(sign_vote) if v == 0 else (sign_vote if v >= 0 else -sign_vote)),
        float(np.ptp(np.unwrap(mid))),
        n,
        rms,
        bool(run),
    )


def parallax(history, dims, yaw):
    """Independent static centre check from the changing silhouette midpoint."""
    if len(history) < 8:
        return
    eye = np.array([q.eye for q in history])
    if np.linalg.norm(eye[-1] - eye[0]) < 3.0:
        return
    mid = np.array([q.mid for q in history])
    if np.ptp(np.unwrap(mid)) < 0.055:
        return
    beta = np.array([q.half for q in history])
    quality = np.array([q.quality for q in history])
    u = np.c_[np.cos(mid), -np.sin(mid)]
    v = np.c_[np.sin(mid), np.cos(mid)]

    def radius(a):
        c, s = np.abs(np.cos(a)), np.abs(np.sin(a))
        return 0.5 * (dims[0] * c + dims[1] * s) - 0.38 * (c + s - 1.0)

    left = radius(mid - beta - yaw)
    right = radius(mid + beta - yaw)
    bias = 0.5 * (left - right) / np.cos(beta)
    T = (u * (eye - eye[-1])).sum(1) + bias
    W = quality * (0.4 + beta / beta.max())
    w = W
    for _ in range(3):
        xy = np.linalg.lstsq(u * w[:, None], T * w, rcond=None)[0]
        residual = np.abs(u @ xy - T)
        w = W / (1.0 + (residual / 0.12) ** 2)
    rho = ((xy - (eye - eye[-1])) * v).sum(1)
    ratio = rho * 2 * np.sin(beta) / (left + right)
    if (
        0.79 < np.median(ratio) < 1.29
        and np.std(ratio) < 0.16
        and np.median(residual) < 0.20
        and np.min(rho) > 1.0
    ):
        return xy + eye[-1]


def extent(yaw, aspect, size):
    a, b = abs(cos(yaw)), abs(sin(yaw))
    return (size[0] * a + size[1] * b - 0.76 * (a + b - 1.0)) / size[2]


def velocity_sign(points):
    start = points[0]
    end = points[-1]
    if hypot(*(start.eye - end.eye)) > 0.38 or start.view != end.view:
        return 0
    t = end.time - start.time
    sweep = angle(end.mid - start.mid)
    if abs(sweep) < 0.024 or abs(sweep) < 0.074 * t:
        return 0
    spread = abs(end.extent / start.extent - 1.0)
    if spread > 0.20 or abs(end.half / start.half - 1.0) > 0.36:
        return 0
    return 1 if sweep > 0 else -1


@dataclass
class Result:
    yaw: float
    fit: object
    sign: float
    independent: bool
    evidence: float
    delta: float


def candidate(history, size, prior):
    end = history[-1]
    recent = [p for p in history if p.time >= end.time - 0.57 and p.view == end.view]
    pts = recent if len(recent) > 4 and hypot(*(recent[0].eye - end.eye)) < 0.5 else history
    if len(pts) < 5 or end.time - pts[0].time < 0.122:
        return
    strong = [p for p in pts if p.aspect > 2.14 and p.pixels >= 33.0]
    if len(strong) < 4:
        return
    mass = sum(p.quality for p in strong)
    face = sum(p.quality * p.face for p in strong) / mass
    trend = velocity_sign(strong)
    if trend and trend * face < -0.064:
        return
    if not trend and abs(face) < 0.092:
        return
    sign = trend or (1 if face > 0 else -1)
    # The evidence may come from a previous, less oblique camera.
    avg = sum(p.quality * p.aspect for p in strong) / mass
    mismatch = (
        sum(p.quality * (p.aspect - extent(p.mid - prior, p.aspect, size)) for p in strong) / mass
    )
    phi = strong[0].mid + sum(p.quality * angle(p.mid - strong[0].mid) for p in strong) / mass
    if avg < 2.29 or (mismatch < 0.24 and not trend):
        return
    fit = grid(pts, size, prior)
    if not fit or fit.loss > 1.65 or fit.rms > 0.43:
        return
    yaw = fit.yaw
    if sign * sin(yaw - phi) < 0:
        yaw = angle(yaw + pi)
    if trend and (not fit.dynamic or hypot(*fit.velocity) < 1.6 or sign * sin(fit.yaw - phi) < 0):
        return
    # A nearly tied pair of axes is ambiguous even if the hood is clear.
    # Use the broadside direction in the uncertain component only.
    if not trend:
        gain = min(1.0, fit.margin / 0.28)
    else:
        gain = min(1.0, 0.50 + fit.margin)
    target = angle(phi + sign * 0.5 * pi)
    yaw = angle(target + gain * angle(yaw - target))
    return Result(yaw, fit, sign, bool(trend), face, mismatch)
