"""Causal refinement of a locked body against one synchronized exposure at a time.

State and velocity are metric and world-fixed. All observations use the native
source clock. A separate small phase correction compensates for sampling 36 Hz
images on the 30 Hz display clock. Predictions never become fit observations.
"""
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from hw4_frame_tracking import basis, project, box_points
from hw4_near_vehicles import tyre_bases
from hw4_tyre_contact import resolve
from hw4_vehicle_motion import local_pose, rot, wheels, world_pose


def smoothstep(x):
    x = min(1., max(0., x))
    return x*x*(3. - 2.*x)


def limit(vector, distance):
    return vector * min(1., distance/max(1e-8, math.hypot(*vector)))


@dataclass
class Fit:
    center: np.ndarray
    cov: np.ndarray
    whole: bool
    axle: object = None
    evidence: float = 0.


def contact(model, body, row, item, polygon, gray=None):
    """Check two distinct lower-contour peaks against the visible axle pair."""
    l, t, r, b = item['box']
    w, h = r-l, b-t
    if (polygon is None or min(l,640-r,t,416-b) < 3 or w < 78
            or w < 1.55*h or item['score'] < .4):
        return None
    p = np.asarray(row[5:7])
    pts = wheels(p, rot(row[7]).T, body['size'], model, body['shape'])
    if pts is None:
        return None
    peaks = tyre_bases(polygon, item['box'])
    if peaks is None or len(peaks) < 2:
        return None
    feet = np.pad(pts, ((0,0), (0,1)))
    delta = np.array([[0.,0.,0.], [.02,0.,0.], [0.,.02,0.]])
    projected = project(model, feet[None] + delta[:,None])[0]
    uv = projected.mean(1)
    # The box centre can be displaced by a visible bumper. Predict the
    # midpoint of the near-side tyres instead. Prefer lower, resolved peaks.
    best = .25
    observed = None
    for a, d in combinations(peaks, 2):
        span = (d[0]-a[0])/w
        if not (.32 < span < .83 and abs(d[1]-a[1]) < .2*h and min(a[1],d[1]) > b-.2*h):
            continue
        middle = .5*(a+d)
        loss = abs(middle[0]-uv[0,0])/w + .2*abs(span-.60) + 1.2*(b-middle[1])/h
        if loss < best:
            best, observed = loss, middle
    # Additional contacts can appear when two masks merge in a side view.
    # Never update heading or body size from a guessed contour.
    evidence = 0.
    if gray is not None and len(peaks) >= 3 and row[13] != 'stopped':
        pair = resolve(gray, peaks, polygon, item['box'], projected[0])
        if pair is not None:
            best, observed, evidence = pair
    if observed is None:
        return None
    jac = (uv[1:] - uv[0]).T/.02
    shift = np.linalg.solve(jac.T@jac + 9.*np.eye(2), jac.T@(observed-uv[0]))
    return best, p+shift, evidence


class MaskFit:
    """Vectorized robust local XY fit across all visible cameras at this tick."""

    step = np.array([[0.,0.,0.], [.025,0.,0.], [0.,.025,0.]])

    def __init__(self, models):
        self.models = models
        self.axes = {c: basis(*m[1:4]).T for c, m in models.items()}

    def __call__(self, rows, bodies, views, gray=None):
        if not rows:
            return []
        indices, cameras, target, scores, corners = [], [], [], [], []
        axles, evidence = [], []
        for n, row in enumerate(rows):
            body = bodies[f'{row[0]}/{row[1]}']
            points = box_points(np.zeros(2), rot(row[7]).T, *body['size'])
            axle = None
            for c, item, poly in views.get(row[0], ()):
                indices.append(n)
                cameras.append(c)
                corners.append(points)
                target.append(item['box'])
                scores.append(item['score'])
                pair = contact(self.models[c], body, row, item, poly,
                               gray.get(c) if gray is not None else None)
                if pair and (axle is None or pair[0] < axle[0]):
                    axle = pair
            axles.append(axle[1] if axle else None)
            evidence.append(axle[2] if axle else 0.)
        if not indices:
            raise ValueError('measured bodies have no corresponding masks')
        idx = np.asarray(indices)
        mod = np.array([self.models[c] for c in cameras])
        axes = np.array([self.axes[c] for c in cameras])
        corners = np.array(corners)
        l, t, r, b = np.asarray(target, float).T
        w, h = np.maximum(2., r-l), np.maximum(2., b-t)
        left, right = l < 3, r > 637
        clip = left | right
        u = (l+r)*.5
        u[left] = r[left]
        u[right] = l[right]
        desired = np.column_stack((u,b,w,h))
        std = np.column_stack((1.+.022*w, 2.+.06*h, 2.+.12*w, 2.+.15*h))
        weight = np.array(scores)[:,None]/std**2
        weight[(b>413)|(t<3), 1::2] = 0.
        weight[clip, 0] *= .24
        weight[clip, 2] = 0.
        weight[clip, 1:] *= .6
        initial = np.array([row[5:7] for row in rows], float)
        p = initial.copy()
        prior = np.eye(2)/(.55+.16*np.linalg.norm(p,axis=1))[:,None,None]**2
        whole = np.bincount(idx, (~clip).astype(float), minlength=len(p)) > 0
        for _ in range(4):
            points = corners.copy()
            points[:,:,:2] += p[idx,None]
            # Three evaluations per mask give the residual and both derivatives.
            xyz = (points[:,None]+self.step[None,:,None]).reshape(len(idx), 24, 3)
            v = (xyz - mod[:,None,[6,7,4]]) @ axes
            z = v[:,:,2]
            d = z*z + 4.*mod[:,5:6]*np.sum(v[:,:,:2]**2,axis=-1)
            scale = 2.*mod[:,0:1]/np.maximum(.01,z+np.sqrt(np.maximum(.0001,d)))
            uv = ([319.5,207.5]+v[:,:,:2]*scale[:,:,None]).reshape(-1,3,8,2)
            low, high = uv.min(2), uv.max(2)
            size = high-low
            # A rectangular prism includes space outside a curved silhouette.
            expected = np.stack((.5*(low[:,:,0]+high[:,:,0]), high[:,:,1],
                                 .94*size[:,:,0], size[:,:,1]), axis=-1)
            expected[left,:,0] = high[left,:,0]
            expected[right,:,0] = low[right,:,0]
            err = desired-expected[:,0]
            jac = (expected[:,1:]-expected[:,0:1])/.025
            safe = np.max(abs(uv[:,0]-[319.5,207.5]), axis=(1,2)) < 425
            wt = weight*safe[:,None]/np.maximum(1., abs(err)/(2.5*std))
            lhs = prior.copy()
            rhs = np.einsum('nij,nj->ni', prior, initial-p)
            np.add.at(lhs, idx, (jac*wt[:,None])@jac.transpose(0,2,1))
            np.add.at(rhs, idx, np.einsum('nij,nj->ni', jac, wt*err))
            cov = np.linalg.inv(lhs)
            dp = np.einsum('nij,nj->ni', cov, rhs)
            p += dp/np.maximum(1., np.linalg.norm(dp, axis=1)[:,None]/4.)
        return [Fit(*info) for info in zip(p,cov,whole,axles,evidence)]

@dataclass
class State:
    stamp: int
    x: np.ndarray
    cov: np.ndarray
    raw: np.ndarray
    center: np.ndarray
    speed: np.ndarray
    conflict: float
    offset: np.ndarray
    rate: np.ndarray
    phase: np.ndarray
    shown: np.ndarray


def acceleration_noise(heading):
    """World-frame spectral density used in measurement and gap prediction."""
    axes = rot(heading)
    return axes @ np.diag([1.2**2, 4.**2]) @ axes.T


def update_motion(last, dt, point, heading, noise, speed):
    """World CV model with anisotropic process noise and a soft side-slip prior."""
    axes = rot(heading)
    if last is None:
        cov = np.zeros((4,4))
        cov[:2,:2] = noise*2.
        cov[2:,2:] = axes @ np.diag([1.3**2, 13.**2]) @ axes.T
        return np.concatenate((point,speed)), cov
    f = np.eye(4)
    f[0,2] = f[1,3] = dt
    x = f@last.x
    cov = f@last.cov@f.T
    q = acceleration_noise(heading)
    cov[:2,:2] += q*(dt**3/3)
    cov[2:,2:] += q*dt
    cov[:2,2:] += q*(dt**2/2)
    cov[2:,:2] += q*(dt**2/2)
    error = point-x[:2]
    d2 = error @ np.linalg.solve(cov[:2,:2]+noise, error)
    scale = max(1., math.sqrt(max(0., d2))/4.5)
    gain = cov[:,:2]@np.linalg.inv(cov[:2,:2]+scale*noise)
    x += gain@error
    cov -= gain@cov[:2,:]
    # A lane change is possible. Do not force the velocity onto a lane.
    right = axes[:,0]
    column = cov[:,2:]@right
    g = column/(1.8**2 + right@column[2:])
    x -= g*(right@x[2:])
    cov -= np.outer(g,column)
    return x, .5*(cov + cov.T)


def refine(last, row, fit, ego, delay):
    frame = ego.pose()
    dt = 0. if last is None else (ego.seq-last.stamp)/36.
    orientation = rot(frame[2])
    raw, heading = world_pose(row[5:8], frame)
    point = frame[:2] + orientation@fit.center
    speed = np.array(row[8:10], float)
    radius = np.linalg.norm(raw-frame[:2])
    ray = (raw-frame[:2])/max(.01, radius)
    axis = (point-frame[:2])/max(.01, np.linalg.norm(point-frame[:2]))
    # Bearing remains useful at ranges where monocular depth is weak.
    noise = orientation@fit.cov@orientation.T
    noise += (.045+.004*radius)**2*np.eye(2) + (.035*radius)**2*np.outer(axis,axis)
    x, cov = update_motion(last, dt, point, heading, noise, speed)
    blend = smoothstep((radius-6.)/5.)
    depth = (.85-.25*smoothstep((radius-14.)/24.))*blend
    delta = x[:2]-raw
    along = ray*(delta@ray)
    desired = raw + depth*along + blend*(delta-along)
    # Retain a share of the near tracker's measured velocity through a pass.
    # A sudden change of silhouette can make the apparent depth accelerate.
    nearby = 1.-smoothstep((radius-20.)/10.)
    speed += (.96-.21*nearby)*smoothstep((radius-3.)/5.)*(x[2:]-speed)
    stopped = row[13]=='stopped'
    if stopped:
        speed[:] = 0.
        desired = raw
    if last is None:
        center = raw+.3*(desired-raw)
        conflict = 0.
    else:
        speed = last.speed + limit(speed-last.speed, 130.*dt)
        predicted = last.center+.5*dt*(speed+last.speed)
        anchor = last.center + raw-last.raw
        center = anchor+.73*(predicted-anchor)
        error = desired-center
        depth_error = error@ray
        normal = error-ray*depth_error
        # Suppress single bad depth jumps. Release the rate bound when new
        # complete silhouettes repeatedly disagree in the same direction.
        tol = .3+.035*radius
        d = (point-center)@ray/tol if fit.whole else 0.
        conflict = last.conflict + min(1.,9.*dt)*(min(2.,max(-2.,d))-last.conflict)
        trust = min(1.,max(0.,(abs(conflict)-.45)*1.5)) if conflict*depth_error>0. else 0.
        radial = dt*(1.+3.*trust*max(0.,abs(depth_error)-tol))
        advance = min(1., .08*36.*dt)*depth_error
        center += ray*min(radial,max(-radial,advance))
        center += limit(normal*min(.38*36.*dt,1.), dt*(4.+3.*np.linalg.norm(normal)))
    # Preserve the calibrated near tracker where it has direct wheel evidence.
    weight = .94*(1.-smoothstep((radius-12.)/8.))
    base = center+weight*(raw-center)
    offset = np.zeros(2)
    resolved = False
    if fit.axle is not None and not stopped:
        d = frame[:2]+orientation@fit.axle-base
        radial = d@ray
        across = d-ray*radial
        if np.linalg.norm(across) <= 1.6+.7*fit.evidence:
            offset = limit((.84+.12*fit.evidence)*across,.65+.8*fit.evidence)
            offset += .68*min(.48,max(-.48,radial))*ray
            resolved = True
    if not stopped and fit.whole and not resolved and nearby > 0.:
        # With no visible axle, use only a well-constrained bearing. Do not
        # replace the depth estimate with a bounding-box range.
        tangent = np.array([-ray[1],ray[0]])
        sigma2 = tangent@noise@tangent
        trust = nearby*smoothstep((radius-9.)/7.) / (1.+(sigma2/.09)**2)
        across = tangent*((point-base)@tangent)
        offset = .75*trust*limit(across,.56)
    rate = phase = np.zeros(2)
    if last is not None:
        gain = 1.-math.exp(-dt/(.024 if resolved else .085))
        offset = last.offset + limit(gain*(offset-last.offset), (9.+(fit.evidence if resolved else 0.))*dt)
        # Keep the short-lived measurement correction separate from true
        # world velocity. Use it only for resampling onto the viewer clock.
        drift = (base+offset-last.shown)/dt - .5*(speed+last.speed)
        drift = limit(drift,12.)
        rate = last.rate+(1.-math.exp(-dt/.11))*(drift-last.rate)
        phase = .59*(last.phase+dt*(last.rate-drift))
    position = base+offset
    if stopped:
        speed[:] = 0.
    state = State(ego.seq,x,cov,raw,center,speed,conflict,offset,rate,phase,position)
    captured = position+phase
    shown = captured + delay*(speed+.8*rate)
    pose = local_pose(captured,heading,frame)
    visual = local_pose(shown,heading,ego.pose(delay))
    relative = ego.relative(captured,speed)[2:]
    return state, [*row[:2], *visual, *pose, *speed, *relative, *row[12:]]


class Trajectory:
    """Input and output rows follow the stable vehicle viewer schema."""
    def __init__(self, models):
        self.fit = MaskFit(models)
        self.tracks = {}
        self.stamp = None

    def step(self, ego, delay, rows, bodies, views, gray=None):
        if self.stamp is not None and self.stamp >= ego.seq:
            raise ValueError('motion clock must advance')
        self.stamp = ego.seq
        self.tracks = {key: v for key, v in self.tracks.items() if ego.seq-v.stamp <= 9}
        measured = [r for r in rows if not r[12]]
        if len({r[0] for r in measured}) != len(measured):
            raise ValueError('duplicate measured track')
        result = []
        for row, fit in zip(measured, self.fit(measured,bodies,views,gray), strict=True):
            if row[15] != ego.seq:
                raise ValueError('observation clock mismatch')
            key = tuple(row[:2])
            self.tracks[key], value = refine(self.tracks.get(key), row, fit, ego, delay)
            result.append(value)
        return result
