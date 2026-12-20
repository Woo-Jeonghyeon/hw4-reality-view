"""Current and past silhouette constraints for short constant-velocity tracks.

Compare a fixed car with arbitrary orientation and a translating body aligned
to an estimated heading. Yaw is clockwise from +y. Shape and terrain are
uncertain, so prefer edge bearings over apparent width and height.
"""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from hw4_vehicle_motion import rot


@dataclass
class Fit:
    xy: np.ndarray
    velocity: np.ndarray
    axis: float
    loss: float
    transverse: float
    width: float
    height: float
    z: float
    ratio: float
    sweep: float
    spread: float


def sightline(obs, yaw, size):
    """Ray and signed silhouette centre bias for an oriented rectangle."""
    left, right = obs[6:8]
    span = (right - left + np.pi) % (2.0 * np.pi) - np.pi
    mid = left + 0.5 * span
    beam = np.array([sin(mid), cos(mid)])

    def radius(a):
        return 0.469 * (size[0] * abs(cos(a - yaw)) + size[1] * abs(sin(a - yaw)))

    offset = 0.5 * (radius(left) - radius(right)) / max(0.2, cos(span / 2))
    return beam, np.array([beam[1], -beam[0]]), offset


def bearing_innovation(history, size, point, heading, velocity, now):
    """Fit transverse position and rate residuals using recent silhouettes.

    Work in metres at the estimated body range. Only the component along
    the latest image normal is observable here. A velocity prior and one
    robust reweighting pass limit the effect of noisy or merged masks.
    """
    if len(history) and history[-1][0] > now:
        raise ValueError('future silhouette')
    if len(history) < 4 or now - history[-1][0] > 0.11:
        return None
    data = np.asarray(history)
    data = data[data[:, 0] >= now - 0.40]
    if len(data) < 4 or data[-1, 0] - data[0, 0] < 0.102:
        return None
    dt = data[:, 0] - now
    left, right = data[:, 6:8].T
    half = 0.5 * ((right - left + np.pi) % (2 * np.pi) - np.pi)
    mid = left + half
    normals = np.column_stack((np.cos(mid), -np.sin(mid)))

    def radius(angle):
        return 0.469 * (
            size[0] * abs(np.cos(angle - heading)) + size[1] * abs(np.sin(angle - heading))
        )

    bias = 0.5 * (radius(left) - radius(right)) / np.maximum(0.2, np.cos(half))
    delta = point + dt[:, None] * velocity - data[:, 4:6]
    errors = bias - np.sum(normals * delta, axis=1)
    sigma = 0.12 + 0.003 * np.sqrt(np.sum(delta * delta, axis=1))
    precision = 1 / np.square(sigma)
    axis = normals[-1]
    c = normals @ axis
    c2 = c * c
    for iteration in range(2):
        # Weighted fit of e_i = c_i * (offset + t_i * rate).
        mass = precision @ c2 + 1.0
        cross = precision @ (c2 * dt)
        moment = precision @ (c2 * dt**2) + 0.13
        b0 = precision @ (c * errors)
        b1 = precision @ (c * dt * errors)
        det = mass * moment - cross * cross
        offset = (b0 * moment - b1 * cross) / det
        rate = (b1 * mass - b0 * cross) / det
        residual = abs(errors - c * (offset + dt * rate))
        if iteration == 0:
            precision *= np.minimum(1.0, 1.6 * sigma / np.maximum(0.03, residual))
    rate_sigma = float(np.sqrt(mass / det))
    scatter = float(np.mean(residual))
    trust = 1.0 / (1.0 + (rate_sigma / 1.5) ** 2 + (scatter / 0.32) ** 2)
    return axis, offset, rate, trust


def hypotheses(data, size, yaw, speed):
    """Fit two short histories, using the most recent exposure as the epoch.

    For each silhouette, the sum of the two tangent equations constrains the
    centre bearing. Their difference, elevation span and lower edge constrain
    range. A soft velocity prior allows changes in speed and non-zero slip.
    The static hypothesis is free to face across the road. All priors and
    normal equations are in metres. An invalid narrow baseline is inconclusive.
    """
    if len(data) < 5:
        return None
    dt = data[:, 0] - data[-1, 0]
    if -dt[0] < 0.14:
        return None
    eye = data[:, 4:6]
    ref = data[-1, 1:3]
    ang = np.unwrap(data[:, 6:8], axis=1)
    mid = ang.mean(1)
    sweep = np.degrees(np.ptp(np.unwrap(mid)))
    beam = np.column_stack((np.sin(mid), np.cos(mid)))
    side = np.column_stack((beam[:, 1], -beam[:, 0]))
    # Static headings are tested modulo pi. Keep a separate final column
    # for the translating fit. Use the same observation weights for both.
    axis = yaw + np.r_[np.arange(-9, 9) * np.pi / 18, 0.0]
    a = ang[..., None] - axis
    support = 0.469 * (size[0] * abs(np.cos(a)) + size[1] * abs(np.sin(a)))
    far = 0.5 * (
        size[0] * abs(np.sin(mid[:, None] - axis)) + size[1] * abs(np.cos(mid[:, None] - axis))
    )
    span = 0.5 * (ang[:, 1] - ang[:, 0])
    ref_d = np.sum(beam * (ref - eye), 1)
    ref_s = np.sum(side * (ref - eye), 1)
    raw_d = np.linalg.norm(data[:, 1:3] - eye, axis=1)
    height, lower = data[:, 8] - data[:, 9], data[:, 9]
    angle_width = 2.0 * np.sin(span)
    transverse = 0.5 * (support[:, 0] - support[:, 1]) / np.maximum(0.2, np.cos(span[:, None]))
    rx = transverse - ref_s[:, None]
    # Angular support is reliable even where the road plane approximation
    # and a class-size prior give conflicting depths. Never treat these
    # cues as independent, precise range measurements.
    radial = np.stack((angle_width, height, lower, np.ones_like(dt)), axis=1)
    target = np.stack(
        (
            support.sum(1),
            size[2] + height[:, None] * far,
            lower[:, None] * far - data[:, 10, None],
            np.broadcast_to(raw_d[:, None], far.shape),
        ),
        axis=1,
    )
    rr = target - radial[..., None] * ref_d[:, None, None]
    sigma = np.column_stack(
        (0.36 + 0.005 * raw_d, 0.23 + 0.003 * raw_d, 0.28 + 0.006 * raw_d, 0.55 + 0.14 * raw_d)
    )
    sigma_x = 0.086 + 0.004 * raw_d
    wx = 1.0 / sigma_x**2
    wr = 1.0 / sigma**2
    ry = np.sum(rr * (wr * radial)[..., None], axis=1)
    normal = np.sum(wr * radial**2, axis=1)
    # Position normal equations for all static orientations share a Hessian.
    lhs = side.T @ (wx[:, None] * side) + beam.T @ (normal[:, None] * beam)
    rhs = side.T @ (wx[:, None] * rx) + beam.T @ ry
    fixed = np.linalg.solve(lhs + np.eye(2) * 1.0e-8, rhs)
    # Add velocity columns. With no parallax the speed estimate is mostly
    # the prior. Carry that uncertainty through to model selection.
    ax = np.column_stack((side, dt[:, None] * side))
    ar = np.column_stack((beam, dt[:, None] * beam))
    system = ax.T @ (wx[:, None] * ax) + ar.T @ (normal[:, None] * ar)
    obs = ax.T @ (wx * rx[:, -1]) + ar.T @ ry[:, -1]
    basis = rot(yaw)
    prior = basis @ np.diag([1.0 / 1.5**2, 1.0 / 5.0**2]) @ basis.T
    system[2:, 2:] += prior
    obs[2:] += prior @ speed
    cov = np.linalg.inv(system)
    moving = cov @ obs
    fixed[:, -1] = moving[:2]
    delta = np.broadcast_to(fixed, (len(data), *fixed.shape)).copy()
    delta[:, :, -1] += dt[:, None] * moving[2:]
    hx = np.einsum('nb,nbh->nh', side, delta)
    hy = np.einsum('nb,nbh->nh', beam, delta)
    err = rr - radial[..., None] * hy[:, None, :]
    dist = hy + ref_d[:, None]
    cross = abs(rx - hx)
    loss = np.mean(
        np.minimum(12.0, cross / sigma_x[:, None])
        + np.sum(np.minimum(8.0, abs(err) / sigma[..., None]), axis=1) * 0.32,
        axis=0,
    )
    loss[np.min(dist, axis=0) < 1.0] = 1.0e3
    idx = int(loss[:-1].argmin())
    spread = float(np.sqrt(np.trace(cov[2:, 2:])))

    def describe(i):
        near = dist[:, i] - far[:, i]
        return Fit(
            ref + fixed[:, i],
            moving[2:] if i == -1 else np.zeros(2),
            float(axis[i]),
            float(loss[i]),
            float(np.median(cross[:, i])),
            float(np.median(abs(err[:, 0, i]))),
            float(np.median(height * near) / size[2]),
            float(np.median(data[:, 10] + lower * near)),
            float(np.median(dist[:, i] / np.maximum(1.0, raw_d))),
            float(sweep),
            spread,
        )

    return describe(idx), describe(-1)
