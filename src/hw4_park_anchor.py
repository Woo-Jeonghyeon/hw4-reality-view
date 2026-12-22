"""Causal position check for stationary vehicle hypotheses.

The tracker supplies a possible world position. Use only image evidence
to revise an accepted stop. Time in this module is exposure time in seconds.
"""
from collections import deque
from dataclasses import dataclass, field
from math import exp, hypot, log

import numpy as np


@dataclass
class Anchor:
    xy: np.ndarray
    history: deque = field(default_factory=deque)
    expansion: deque = field(default_factory=deque)
    last: float = -1.e9
    seen: float = -1.e9
    open: bool = False
    speed: np.ndarray = field(default_factory=lambda: np.zeros(2))
    fit: np.ndarray | None = None
    spread: float = 0.

    trust: float = 0.
    correction_clock: float | None = None
    prior_innovation: np.ndarray | None = None
    score: float = 0.

    def observe(self, now, views):
        """Bundle signed image offsets in a common world tangent plane."""
        if now <= self.last:
            raise ValueError('expected increasing exposure times')
        self.last = now
        while self.history and self.history[0][0] < now - 1.65:
            self.history.popleft()
            self.expansion.popleft()
        if not views:
            return
        for v in views:
            if v.partial:
                continue
            a = v.jac[0] / v.sigma[0]
            self.history.append((now, *a, a @ v.point + v.error[0] / v.sigma[0]))

            h, measured = v.projected[3]-v.projected[1], v.box[3]-v.box[1]
            j = (v.edges[3]-v.edges[1])/h
            self.expansion.append((v.camera, float(measured), *j, j @ v.point+log(measured/h),
                                   *(a / hypot(*a))))

    def axial(self, reference):
        """Stack relative expansion constraints within individual lenses.

        Keep observations in the old lens through a hand-off. Each lens
        has its own mean log-height, so changing focal length is not
        mistaken for range change. Require measurable expansion and
        nearly parallel bearings before using a projected size cue.
        """
        if len(self.history) < 9:
            return None
        groups = {}
        for record in self.expansion:
            groups.setdefault(record[0], []).append(record[1:])
        constraints = []
        for group in groups.values():
            if len(group) < 9:
                continue
            samples = np.asarray(group)
            h = samples[:, 0]
            if h.min() < 16. or np.ptp(h) < .16*np.mean(h):
                continue
            normals = samples[:, 4:]
            if np.max(abs(normals-normals[-1])) > .15:
                continue
            j = samples[:, 1:3]
            b = samples[:, 3] - j @ reference
            centre = b-b.mean()
            a = j-j.mean(axis=0)
            axis = np.array([-normals[-1, 1], normals[-1, 0]])
            scale = a @ axis
            rate = (scale @ centre)/max(1.e-8, scale @ scale)
            scatter = np.mean(np.abs(centre-scale*rate))
            sigma = .014 + 2.8*scatter
            if sigma < .105:
                constraints.append((a/sigma, centre/sigma))
        if not constraints:
            return None
        return (np.vstack([x for x, y in constraints]),
                np.concatenate([y for x, y in constraints]))

    def solve(self, now, reference):
        """Robustly recover position from recent views. One angle alone
        cannot authorize a range change. A weak depth prior regularizes
        parallel bearings and lets parallax supersede the first estimate.
        """
        buf = np.asarray(self.history)
        a = buf[:, 1:3]
        b = buf[:, 3] - a @ reference
        age = np.exp((buf[:, 0]-now)/.65)
        axial = self.axial(reference)
        if axial is not None:
            # A change in measured height is a fallback for an
            # axial approach. Give triangulation priority once possible.
            angular = np.linalg.eigvalsh((a.T * age) @ a)[0]
            factor = 1. / hypot(1., angular / .20)
            rows, dif = (term * factor for term in axial)
            axial = rows, dif
            a = np.vstack((a, rows))
            b = np.concatenate((b, dif))
            age = np.concatenate((age, np.ones(len(rows))))
        delta = np.zeros(2)
        for _ in range(3):
            residual = b-a@delta
            w = age / np.hypot(1., residual/2.1)
            cross = a.T * w
            info = cross @ a
            delta = np.linalg.solve(info + np.eye(2)*.20, cross @ b)
        self.spread = float(np.linalg.eigvalsh(info)[0])
        self.fit = reference + delta
        return delta, axial

    def agreement(self, now, prior, views):
        """Trust a new depth only if it explains several bearings well."""
        if len(self.history) < 5:
            return 0., 0.
        delta, axial = self.solve(now, prior)
        h = np.asarray(self.history)
        residual = h[:, 3] - h[:, 1:3] @ self.fit
        rms = np.sqrt(np.mean(np.minimum(9., residual**2)))
        gain, after = 0., 0.
        for v in views:
            x = v.error[0] + v.jac[0] @ (v.point - prior)
            err = abs(x - v.jac[0] @ delta)
            gain += (abs(x) - err) / v.sigma[0]
            after += err / v.sigma[0]
        n = len(views)
        trust = min(1., len(h)/15.) * self.spread / (self.spread + .65)
        trust /= (1. + (rms/.4)**6) * (1. + (after / (3.*n))**2)
        gain /= n
        if axial is not None:
            rows, dif = axial
            gain = max(gain, abs(dif[-1])-abs(dif[-1]-rows[-1]@delta))
        return trust, gain

    def step(self, now, measured, views, direct, eye=None, *, clock=None, stationary=.5):
        """Confirm a stationary position or re-anchor it, with hysteresis.

        The centre is a static estimate. Its gradual corrections are never
        interpreted as road velocity. The cadence of the correction is
        tied to the display clock, while the rays retain their true times.
        A clipped observation may prolong a correction but cannot establish
        a new anchor. With no image the position is held exactly.
        """
        at = now if clock is None else clock
        dt = min(.067, max(.001, at-self.correction_clock)) if self.correction_clock is not None else 1./30.
        self.correction_clock = at
        self.observe(now, views)
        complete = [v for v in views if not v.partial]
        partial = not complete
        if complete:
            views = complete
        if (not views or not self.history or (partial and self.trust < .2)):
            self.speed *= .55
            if now-self.seen > .16:
                self.open = False
                self.speed.fill(0.)
                self.prior_innovation = None
                self.trust = self.score = 0.
            return self.xy
        self.seen = now
        prior = np.asarray(measured) if direct else views[0].point
        trust, lift = self.agreement(now, prior, views)
        self.trust += (1. - exp(-dt/(.12 if trust > self.trust else .16)))*(trust-self.trust)
        reliable = max(0., self.trust - .28)
        joint = min(1., 3.*reliable) * min(1., 4.*reliable)
        joint *= min(1., max(0., (lift+.15)/1.5))
        if not direct:
            joint *= .4

        # Local image update with a range prior. A 2-D observation after
        # depth dropout has a wider tolerance and a smaller correction.
        d = prior-self.xy
        info = np.eye(2)*4.
        b = np.zeros(2)
        error, gain = 0., 0.
        for v in views:
            x = v.error + v.jac @ (v.point - prior)
            residual = x + v.jac @ d
            tol = 4.1 + 2.4*stationary - 3.35*min(1., max(0., (abs(residual[1])-5.)/8.))
            if not direct:
                tol += 7.
            error += abs(residual[0])
            gain += max(0., 1.-tol/max(.01, abs(residual[0])))
            w = 1./(v.sigma*v.sigma)
            m = v.jac.T * w
            info += m @ v.jac
            x[0] -= max(-1., min(x[0], 1.))
            b += m @ x
        error /= len(views)
        gain /= len(views)
        joint *= 1.-.60*stationary*max(0., 1.-2.*gain)*max(0., 1.-2.*lift)
        # Limit range changes when the prior already explains the
        # measured ground contact and only the bearing suggests a move.
        error2 = np.array([v.error for v in views])
        floor = float(np.median(abs(error2[:, 1])))
        confidence = 1./(1.+(floor/6.)**4)
        joint *= .1+.9*confidence
        feedback = d + np.linalg.solve(info, b)
        if eye is not None:
            axis = prior - eye
            axis /= max(.1, hypot(*axis))
            feedback -= .60*axis*(axis@feedback)
        target = gain*feedback
        if joint > 0.:
            target = (1.-joint)*target + joint*(self.fit-self.xy)*max(.8, gain)
        # With inconsistent vertical alignment preserve the existing
        # range along the viewing direction of this lens.
        if eye is not None:
            target += (1.-confidence)*axis*(axis@(gain*d-target))
        # Do not break a lock for one isolated detector jump.
        previously = self.prior_innovation
        self.prior_innovation = target
        if (not self.open and len(views) == 1 and joint < .1
                and (previously is None or previously @ target <= 0.)):
            target = np.zeros(2)
        self.score = max(gain, joint)
        level = min(1., max(0., (error-6.)/11.))
        scale = 1. if direct else .07 + .36*level*level + .6*joint
        cap = scale*(2.0*(1.+.5*joint)+3.*min(1., max(0., (error-5.)/8.)))
        cap = min(cap, 4.5 + 1.5*joint)
        if len(views) > 1:
            # Conflicting image motions during an overlap. Discount a
            # correction that moves a second observed silhouette away.
            for v in views:
                h = v.jac[0]
                u = v.error[0] + h @ (v.point-self.xy)
                if abs(u-h@target) > max(abs(u), v.sigma[0]) + 1.:
                    cap *= .38
                    break
        drive = target/.085
        drive *= cap/max(cap, hypot(*drive))
        response = .152/(1.+.84*level+2.45*joint)
        self.speed += (1. - exp(-dt/response))*(drive-self.speed)
        if hypot(*self.speed) <= .025:
            self.speed.fill(0.)
            self.open = False
        else:
            self.open = True
        self.xy = self.xy + dt*self.speed
        return self.xy
