"""Causal display confidence for a measured vehicle in a world coordinate frame.

The probabilities use a Bernoulli recursion with assumed, correlated-image
likelihoods. They are model estimates, not calibrated detection frequencies.
A mask or patch cannot reset the depth, velocity, covariance or 3D timestamp.
"""
from dataclasses import dataclass
from math import exp, hypot, sqrt

import numpy as np

from hw4_trajectory import acceleration_noise


HZ = 36.
MIN_SUPPORT = .58


def posterior(prior, likelihood):
    """Bayes odds update, bounded to avoid certainty on repeated video."""
    return min(.998, prior*likelihood/(1.-prior+prior*likelihood))


@dataclass
class Belief:
    stamp: int
    probability: float
    covariance: np.ndarray
    lateral: float = 0.
    depth: float = 0.
    support: float = 0.
    variation: float = 0.

    def record(self, track, reason):
        return [*track.row[:2], track.row[15], round(self.probability, 6),
                round(self.lateral, 5), round(self.depth, 5), round(self.support, 6), reason]


def location(track, ego, delay, bearing=0.):
    """Project F P F' + Q into the current line of sight at display time.

    Retain position/velocity cross-covariance. Propagate from the measured
    state exactly once. An extra error term covers the difference between
    the smoothed display velocity and the internal CV estimate.
    """
    state = track.belief
    dt = (ego.seq-track.row[15])/HZ + delay
    p = state.covariance
    displacement = dt**2*p[2:,2:] + acceleration_noise(track.yaw)*(dt**3/3.)
    xy = p[:2,:2]+dt*(p[:2,2:]+p[2:,:2])+displacement
    delta = track.center+dt*track.speed-ego.pose(delay)[:2]
    distance = hypot(*delta)
    ray = delta/distance if distance > .05 else np.array([0.,1.])
    side = np.array([ray[1],-ray[0]])
    # Unmodelled changes in motion compound with the age of the 3D anchor.
    drift = (dt*(.8+4.*dt if track.row[13]=='stopped' else 1.6+9.*dt))**2
    drift += (.90*state.variation*dt**2)**2
    x = max(0.,side@xy@side) + drift
    y = max(0.,ray@xy@ray) + drift
    state.lateral, state.depth = sqrt(x), sqrt(y)
    # Separate the precision of the original fix from the risk of holding
    # that fix. In the displacement relative to the last camera anchor,
    # the common initial position cancels. A distant uncertain depth can
    # still have a tightly constrained frame-to-frame displacement.
    w = .24*track.size[0] + min(.75,.013*distance)
    d = .22*track.size[1] + min(2.5,.036*distance)
    # A matched silhouette constrains bearing, not depth or motion drift.
    angular = 1.+2.6*bearing
    dx = ((side@displacement@side)/angular + drift)/w**2
    dy = (ray@displacement@ray + drift)/d**2
    # Discount the projected absolute uncertainty at the scale of the image.
    dx += x/((3.*w)**2*angular)
    dy += y/(d+.40*distance)**2
    state.support = state.probability/sqrt((1.+dx)*(1.+dy))


def measure(track, previous, ego, delay, covariance):
    p = np.asarray(covariance, dtype=float)
    if (p.shape != (4,4) or not np.isfinite(p).all() or np.max(abs(p-p.T))>1.e-7
            or np.linalg.eigvalsh(p)[0] < -1.e-7):
        raise ValueError('expected finite positive semidefinite XY/velocity covariance')
    prior = .30
    if previous is not None:
        state = previous.belief
        prior = max(prior, state.probability*exp(-.20*(ego.seq-state.stamp)/HZ))
    # Avoid multiplying correlated detections in overlapping cameras.
    score = max((v.score for v in track.views), default=.5)
    ratio = (7.+13.*score)*(1.+.25*(len(track.views)>1))
    if track.views and not any(v.whole for v in track.views):
        ratio *= .7
    track.belief = Belief(ego.seq,posterior(prior,ratio),p.copy())
    if previous is not None:
        dt = (ego.seq-previous.row[15])/HZ
        # Disagreement of two measured velocities can reflect a manoeuvre,
        # a camera change, or measurement noise. All weaken extrapolation.
        variation = min(40., hypot(*(track.speed-previous.speed))/dt)
        weight = 1.-exp(-dt/.10)
        track.belief.variation = state.variation + weight*(variation-state.variation)
    location(track,ego,delay)


def predict(track, ego, delay, proof, seam):
    """Return the current evidence and a reason for suppressing a prediction."""
    state = track.belief
    ticks = ego.seq-state.stamp
    prior = state.probability*exp(-.20*ticks/HZ)
    state.stamp = ego.seq
    if proof.conflict:
        state.probability = 0.
        location(track,ego,delay)
        return None, 'conflict'

    bearing = 0.
    if proof.mask is not None and (proof.same or proof.appearance >= .74):
        label = 'mask'
        overlap = proof.quality-.25*proof.same
        bearing = min(1.,max(0.,overlap, (proof.appearance-.72)/.22))
        ratio = .52+1.45*bearing if proof.same else .66+.55*bearing
    elif proof.appearance >= .78:
        label = 'patch'
        bearing = min(1.,(proof.appearance-.74)/.22)
        ratio = .70+.49*bearing
    elif seam:
        label, ratio = 'seam', .62
    else:
        # A miss where a whole car was expected counts more than an edge miss.
        label = 'motion'
        # Absence in a clearly visible image is strong negative evidence.
        ratio = .085 + .27*max(0., proof.appearance-.32)/.46
        if not proof.full:
            ratio = max(.21,ratio)
        if track.count < 3:
            ratio *= .6
    # Only one image arrived even if two input ticks elapsed.
    state.probability = posterior(prior, ratio)
    location(track,ego,delay,bearing)
    # Without a fresh bearing the motion extrapolation must stand on its
    # own. A weak image match warrants a stricter error budget.
    if label in ('motion','patch'):
        state.support /= max(1., state.lateral / (.75*track.size[0]))
    if track.count < 2 and label == 'motion':
        return None, 'unconfirmed'
    if state.probability < MIN_SUPPORT:
        return None, 'existence'
    if state.support < MIN_SUPPORT:
        return None, 'uncertain'
    return label, label
