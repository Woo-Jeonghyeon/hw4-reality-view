"""Causal interacting multiple model filter for calibrated HW4 vehicle tracks.

Each branch lives in [world x, world y, vx, vy, clockwise turn rate].
The static, constant velocity and coordinated turn hypotheses use the same
metric coordinates. Probabilities here concern motion, not existence.
"""
from math import isfinite

import numpy as np


STILL, CV, CTRV = range(3)
_EYE = np.eye(5)


def tr(array):
    return array.swapaxes(-1, -2)


def outer(a):
    return a[..., :, None] * a[..., None, :]


def arc(state, dt):
    """Exact signed constant-turn arc and its EKF Jacobian, including w=0."""
    rate = state[:, 4]
    h = dt*rate
    c, s = np.cos(h), np.sin(h)
    small = abs(h) < 1.e-4
    safe = np.where(small, 1., h)
    a = np.where(small, 1.-h*h/6., s/safe)
    b = np.where(small, h*(.5-h*h/24.), (1.-c)/safe)
    da = np.where(small, -h/3., (c-a)/safe)
    db = np.where(small, .5-h*h/8., (s-b)/safe)
    y = state.copy()
    vx, vy = state[:, 2], state[:, 3]
    y[:, 0] += dt*(a*vx+b*vy)
    y[:, 1] += dt*(a*vy-b*vx)
    y[:, 2] = c*vx+s*vy
    y[:, 3] = c*vy-s*vx
    j = np.broadcast_to(_EYE, (len(dt), 5, 5)).copy()
    j[:, 0, 2] = j[:, 1, 3] = a*dt
    j[:, 0, 3], j[:, 1, 2] = b*dt, -b*dt
    j[:, 2, 2] = j[:, 3, 3] = c
    j[:, 2, 3], j[:, 3, 2] = s, -s
    j[:, 0, 4] = dt**2*(da*vx+db*vy)
    j[:, 1, 4] = dt**2*(da*vy-db*vx)
    j[:, 2, 4] = dt*y[:, 3]
    j[:, 3, 4] = -dt*y[:, 2]
    return y, j


def interact(x, cov, prob, transition):
    """Condition the source mixture on each destination model."""
    flow = prob[:, :, None]*transition
    prior = flow.sum(axis=1)
    mixing = flow/np.maximum(1.e-16, prior[:, None, :])
    mean = tr(mixing) @ x
    delta = x[:, :, None, :] - mean[:, None, :, :]
    # Law of total covariance. Omitting the second term makes hand-offs
    # overconfident precisely when hypotheses disagree.
    p = cov[:, :, None] + outer(delta)
    return mean, (mixing[..., None, None]*p).sum(axis=1), prior


def transition(dt):
    leave = 1.-np.exp(-dt[:, None]*np.array([.075, .22, .40]))
    switches = np.array([[0., .88, .12], [.3, 0., .7], [.1, .9, 0.]])
    return np.eye(3)[None] + leave[:, :, None]*(switches-np.eye(3))


def predict(x, cov, dt):
    """One propagation per actual exposure interval, in seconds."""
    out = x.copy()
    n = len(x)
    j = np.broadcast_to(_EYE, (n, 3, 5, 5)).copy()
    j[:, STILL, 2:, :] = 0.
    out[:, STILL, 2:] = 0.
    j[:, CV, 0, 2] = j[:, CV, 1, 3] = dt
    j[:, CV, 4, 4] = 0.
    out[:, CV, :2] += dt[:, None]*x[:, CV, 2:4]
    out[:, CV, 4] = 0.
    out[:, CTRV], j[:, CTRV] = arc(x[:, CTRV], dt)
    p = j @ cov @ tr(j)
    # Integrated white acceleration. CT explains sustained lateral
    # acceleration through turn rate instead of independent velocity noise.
    psd = np.array([0., 3.6, 1.4])
    q = dt[:, None]*psd
    for a in (0, 1):
        p[:, :, a, a] += q*dt[:, None]**2/3.
        p[:, :, a+2, a+2] += q
        p[:, :, a, a+2] += q*dt[:, None]*.5
        p[:, :, a+2, a] += q*dt[:, None]*.5
    p[:, STILL] += np.diag([.00012, .00012, .03, .03, .035])
    p[:, CV, 4, 4] = .035
    p[:, CTRV, 4, 4] += .10*dt
    return out, p


def correct(x, cov, prior, measured, noise, hints):
    r = noise[:, None]
    s = cov[:, :, :4, :4] + r
    # One correlated observation per ID, not one velocity per camera.
    residual = (measured[:, None] - x[:, :, :4])[..., None]
    solve = np.linalg.solve(s, np.concatenate([cov[:, :, :4, :], residual], axis=-1))
    gain = tr(solve[..., :5])
    d2 = (tr(residual) @ solve[..., 5:])[..., 0, 0]
    # Limit a single gross outlier without making the filter certain of
    # the clipped observation. Use the same gain in the Joseph update.
    robust = np.minimum(1., 5./np.sqrt(np.maximum(1.e-12, d2)))
    gain *= robust[..., None, None]
    out = x + (gain @ residual)[..., 0]
    a = np.broadcast_to(_EYE, cov.shape).copy()
    a[..., :4] -= gain
    p = a @ cov @ tr(a) + gain @ r @ tr(gain)
    p = .5*(p+tr(p)) + 1.e-10*_EYE

    likelihood = -.5*(np.linalg.slogdet(s)[1]+np.minimum(100., d2))
    logits = np.log(np.maximum(prior, 1.e-12)) + likelihood + hints
    post = np.exp(np.maximum(-35., logits-logits.max(1, keepdims=True)))
    post /= post.sum(1, keepdims=True)
    return out, p, post


class Interaction:
    """Variable-sized batch. Drop an old state when its segment expires."""

    def __init__(self):
        self.bank = {}
        self.clock = -float('inf')

    def step(self, now, keys, z, r, labels, observed):
        if not isfinite(now) or now <= self.clock:
            raise ValueError('out of order motion update')
        n = len(keys)
        if (len(set(keys)) != n or z.shape != (n, 4) or r.shape != (n, 4, 4)
                or len(labels) != n or len(observed) != n):
            raise ValueError('invalid motion batch')
        self.clock = now
        self.bank = {k: v for k, v in self.bank.items() if now-v[0] <= .5}
        if not n:
            return np.empty((0, 5)), np.empty((0, 5, 5)), np.empty((0, 3))
        x = np.zeros((n, 3, 5))
        p = np.empty((n, 3, 5, 5))
        prob = np.empty((n, 3))
        dt = np.zeros(n)
        hints = np.zeros((n, 3))
        for i, (key, state) in enumerate(zip(keys, labels, strict=True)):
            if key in self.bank:
                last, x[i], p[i], prob[i] = self.bank[key]
                dt[i] = now-last
            else:
                x[i, :, :4] = z[i]
                x[i, STILL, 2:4] = 0.
                p[i] = np.diag([.25, .25, 4., 4., .16])
                prob[i] = ((.85, .13, .02) if state == 'stopped' else
                           (.01, .80, .19) if state == 'moving' else (.4, .48, .12))
            if state == 'moving':
                hints[i] = (-1.5, .025, 0.)
            elif state == 'stopped':
                hints[i, 0] = 1.
        x, p, prob = interact(x, p, prob, transition(dt))
        x, p = predict(x, p, dt)
        valid = np.asarray(observed, dtype=bool)
        if valid.any():
            x[valid], p[valid], prob[valid] = correct(
                x[valid], p[valid], prob[valid], z[valid], r[valid], hints[valid])
        x[:, CTRV, 4] = np.clip(x[:, CTRV, 4], -1.25, 1.25)
        for i, key in enumerate(keys):
            self.bank[key] = (now, x[i].copy(), p[i].copy(), prob[i].copy())
        mean = np.sum(prob[:, :, None]*x, axis=1)
        cov = np.sum(prob[:, :, None, None]*(p+outer(x-mean[:, None])), axis=1)
        return mean, cov, prob
