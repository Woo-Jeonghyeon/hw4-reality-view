"""Vehicle motion in a supplied world frame. All lengths are metres, angles radians.

The forward pass takes exactly one exposure with its causal identities. It has
no access to offline handoff links, future detections or manually marked wheels.
The fixed-interval smoother consumes the logged states in a separate pass.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import atan2, cos, exp, pi, sin, sqrt

import numpy as np


def rot(yaw):
    c, s = cos(yaw), sin(yaw)
    return np.array(((c, s), (-s, c)))


def angle(value):
    return atan2(sin(value), cos(value))


def local_pose(xy, yaw, ego):
    return [*((xy - ego[:2]) @ rot(ego[2])), angle(yaw - ego[2])]


def world_pose(p, ego):
    return np.asarray(p[:2]) @ rot(ego[2]).T + ego[:2], angle(p[2] + ego[2])


def bundle_images(image_tracks, detections=None):
    """Keep 2D-only observations in the original stream, never invent a depth."""
    views = defaultdict(list)
    for cam, rows in image_tracks.items():
        if detections is not None and len(detections[cam]) != len(rows):
            raise ValueError("mismatched detection count")
        for i, obs in enumerate(rows):
            if obs["track_id"] is None:
                continue
            polygon = None
            if detections is not None:
                det = detections[cam][i]
                if np.max(np.abs(np.asarray(det["box"]) - obs["box"])) > 1.1:
                    raise ValueError("mismatched detection order")
                polygon = det.get("poly")
            views[obs["track_id"]].append((cam, obs, polygon))
    return views


def visible_edges(box):
    l, t, r, b = box
    return np.array([l > 2, t > 2, r < 637, b < 413])


def wheel_peaks(poly, box):
    """Local maxima of the lower mask contour. Only resolved side views qualify."""
    if poly is None:
        return None
    l, t, r, b = map(int, box)
    if b >= 413 or b - t < 26 or r - l < 60:
        return None
    import cv2
    from scipy.signal import find_peaks
    mask = np.zeros((b - t, r - l), np.uint8)
    cv2.fillPoly(mask, [(np.asarray(poly) - [l, t]).astype(np.int32)], 1)
    bottom = b - t - 1 - np.argmax(mask[::-1], axis=0)
    bottom[~mask.any(axis=0)] = 0
    peaks = find_peaks(bottom, prominence=max(3, .035*(b-t)),
                       distance=max(4, int(.11*(r-l))))[0]
    peaks = peaks[(peaks > 4) & (peaks < r-l-5) & (bottom[peaks] > .57*(b-t))]
    if not len(peaks):
        return None
    return np.column_stack((peaks + l, bottom[peaks] + t))


def wheels(xy, orient, size, model, shape=None):
    width, length, _ = size
    side, longitudinal = (model[6:8] - xy) @ orient.T
    if abs(side) < .48 * abs(longitudinal):
        return None
    # Actual mesh axle locations from export_hw4_observed_meshes, pickup_mesh
    # and hw4_export_viewer_traffic. No tuning to annotated wheel coordinates.
    if shape == 'pickup':
        half, front, rear = .889/2.04, 1.845/5.75, -1.845/5.75
    elif shape == 'cargo':
        half, front, rear = 1.12/2.48, 2.60/7.4, -2.42/7.4
    else:
        half, front, rear = .45, .30, -.30
    x = np.sign(side)*half*width
    return xy + np.array([[x, front*length], [x, rear*length]]) @ orient


def contact_pose(current, heading, items, size, shape):
    """Refine the visible tyre footprint, including the heading if resolved."""
    from hw4_frame_tracking import project
    # Wheel contact is much less sensitive to truck height than box fitting.
    initial = np.array([*current, heading])
    prior = np.diag([1/.48**2, 1/.48**2, 1/.22**2])
    p = initial.copy()
    for iteration in range(4):
        info = prior.copy()
        rhs = prior @ (initial-p)
        used = set()
        axles = set()
        for cam, (model, box, good, sigma, peaks) in enumerate(items):
            if peaks is None:
                continue
            feet = wheels(p[:2], rot(p[2]).T, size, model, shape)
            if feet is None:
                continue
            a = feet-p[:2]
            tangent = np.column_stack((a[:,1], -a[:,0]))
            pts = np.column_stack((feet, np.zeros(2)))
            h = np.vstack((pts[None, :, :]+_DIFF,
                           (pts+np.column_stack((.005*tangent, np.zeros(2))))[None]))
            uv, z = project(model, h)
            if z.min() < .4:
                continue
            tol = np.array([min(10., 3.+.019*(box[2]-box[0])),
                            min(10., 3.+.026*(box[3]-box[1]))])
            for j in (0,1):
                v = (peaks-uv[0,j])/tol
                score = (v*v).sum(axis=1)
                # A side camera may see both tyres of the same axle. When
                # their projected neighbourhoods overlap, the nearer contact
                # is the lower peak, even if the far tyre is closer to our seed.
                i = np.argmin(score)
                separation = abs(uv[0, 0, 0]-uv[0, 1, 0])
                nearby = (score < 65) & (np.abs(peaks[:,0]-peaks[i,0]) <
                                         min(.36*separation, .26*(box[2]-box[0])))
                if nearby.any():
                    i = np.argmax(np.where(nearby, peaks[:,1], -1))
                if score[i] > 65 or (cam, i) in used:
                    continue
                used.add((cam, i))
                axles.add(j)
                jac = ((uv[1:, j] - uv[0, j]) /
                       (np.array([.04,.04,.005])[:,None]*tol)).T
                wt = 1./max(1., sqrt(score[i])/2.)
                info += wt*jac.T @ jac
                rhs += wt*jac.T @ v[i]
        if not used:
            return initial, None
        change = np.linalg.solve(info,rhs)
        p += change
        if np.linalg.norm(change) < .002:
            break
    if len(axles) < 2:
        # A single visible tyre cannot identify heading.
        return initial, None
    return p, np.linalg.inv(info)


@dataclass
class Observation:
    seq: int
    tid: int
    xy: np.ndarray
    cov: np.ndarray
    yaw: float
    cameras: tuple
    clipped: bool
    quality: float
    radius: float
    size: tuple
    contact: bool = False
    border: bool = False


_DIFF = np.array([[0., 0., 0.], [.04, 0., 0.], [0., .04, 0.]])[:, None, :]


def measure(seq, obj, views, models, ego):
    """Robustly fit one centre to visible boxes and tyre contacts in all views.

    Use the current tracker estimate as the starting point. A range-dependent
    damping prior keeps underspecified partial silhouettes well conditioned.
    The inverse normal matrix carries viewing direction into the filter.
    """
    from hw4_frame_tracking import box_points, project
    pos = obj["pose"]
    orient = rot(pos[2]).T
    size = tuple(obj["body"]["size"])
    centre = np.asarray(pos[:2], float)
    radius = np.linalg.norm(centre)
    corners = box_points(np.zeros(2), orient, *size)
    yaw = angle(pos[2]+ego[2])
    cameras, items = [], []
    clipped = True
    border = False
    quality = 0.
    for cam, det, poly in views:
        model = models[cam]
        box = np.asarray(det["box"], float)
        l, t, r, b = box
        w, h = r-l, b-t
        good = visible_edges(box)
        if not good.any():
            continue
        clipped &= not good.all()
        border |= min(l,640-r) <= max(12,min(32,.2*w))
        cameras.append(cam)
        confidence = np.clip(det["score"], .1, 1.)
        quality = max(quality, confidence)
        sigma = (1.45 + np.array([.054*w, .078*h, .054*w, .037*h])) / sqrt(confidence)
        peaks = wheel_peaks(poly, box) if w >= 60 else None
        items.append((model, box, good, sigma, peaks))
    current = centre.copy()
    damping = np.eye(2) / (.65 + .0018*radius**2)**2
    info = damping.copy()
    for _ in range(3):
        info = damping.copy()
        rhs = damping @ (centre-current)
        for model, box, good, sigma, peaks in items:
            points = corners + [*current, 0.]
            uv, depth = project(model, points[None, :, :] + _DIFF)
            if depth.min() <= .3:
                continue
            edges = np.column_stack((uv[:, :8].min(1), uv[:, :8].max(1)))
            residual = (box[good] - edges[0, good]) / sigma[good]
            jac = ((edges[1:, good] - edges[0, good]) / (.04*sigma[good])).T
            robust = np.minimum(1., 1.8 / np.maximum(.01, np.abs(residual)))
            info += (jac.T*robust) @ jac
            rhs += jac.T @ (robust*residual)
        dx = np.linalg.solve(info, rhs)
        current += dx/max(1., np.linalg.norm(dx)/1.5)
        if np.linalg.norm(dx) < .015:
            break
    r = rot(ego[2])
    local_cov = np.linalg.inv(info)
    contact = False
    if any(item[-1] is not None for item in items):
        fit, uncertainty = contact_pose(current, pos[2], items, size, obj['body']['shape'])
        if uncertainty is not None:
            current = fit[:2]
            contact = True
            local_cov = uncertainty[:2,:2]
            yaw = angle(fit[2] + ego[2])
    cov = r @ local_cov @ r.T
    # Allow for correlated calibration and silhouette errors even for large boxes.
    floor = (.04 if contact else .075) + radius*.0045
    cov = cov + np.eye(2)*floor**2
    if clipped and len(cameras) < 2:
        cov *= 3.5
    return Observation(seq, obj["id"], current @ r.T + ego[:2], cov, yaw,
                       tuple(cameras), clipped, quality, float(radius), size, contact, bool(border))

@dataclass
class Estimate:
    seq: int
    tid: int
    x: np.ndarray
    p: np.ndarray
    yaw: float
    observed_seq: int
    count: int
    predicted: np.ndarray
    pred_cov: np.ndarray
    F: np.ndarray
    observation: object
    show: bool = True

    @property
    def coast(self):
        return self.observed_seq != self.seq

    def at_time(self, offset=0.):
        """Transport to the display clock. offset is in seconds from exposure."""
        return self.x[:2]+offset*self.x[2:], self.yaw


def predict(track, dt, noise):
    """Constant velocity, continuous white acceleration in the body frame."""
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    r = rot(track.yaw)
    a = (r * np.square(noise)) @ r.T
    q = np.kron(np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]]), a)
    return f @ track.x, f @ track.p @ f.T + q, f


def _motion_yaw(prior, velocity, vel_cov, count):
    speed = np.linalg.norm(velocity)
    if speed < 1.6 or count < 4:
        return prior
    orientation = atan2(velocity[0], velocity[1])
    delta = angle(orientation - prior)
    # For a poorly constrained longitudinal velocity don't commit to an
    # instantaneous reversal of the front and rear axles.
    if abs(delta) > pi*.5:
        delta = angle(delta+pi)
    left = rot(prior)[:, 0]
    confidence = speed**2 / (speed**2 + 12 + 9*(left @ vel_cov @ left))
    return angle(prior + confidence*np.clip(delta, -.55, .55))


def _heading(last, z, x, p, dt):
    if z is None:
        return last.yaw
    target = z.yaw if z.contact else _motion_yaw(z.yaw, x[2:], p[2:, 2:], last.count+1)
    rate = min(.85, 5.5/max(1., np.linalg.norm(x[2:])))
    step = (1-exp(-dt*(10. if z.contact else 4.)))*angle(target-last.yaw)
    return angle(last.yaw+np.clip(step, -dt*rate, dt*rate))


class BodySizes:
    """Use the same causal dimensions as stabilizeVehicleBodies in the GPU viewer.

    A partially visible vehicle changing detector classes does not change its
    dimensions. Only a consistent new template can revise the prior, gradually.
    """
    def __init__(self):
        self.sizes = {}
        self.tick = 0

    def align(self, objects):
        self.tick += 1
        result = []
        for obj in objects:
            i, body = obj['id'], obj['body']
            shape = body.get("shape")
            dims = np.array(body["size"], dtype=float)
            if i not in self.sizes:
                self.sizes[i] = dict(shape=shape,target=dims,current=dims,
                                     candidate=None,count=0,last=self.tick)
            state = self.sizes[i]
            if shape and shape != state["shape"]:
                repeat = state["candidate"] == shape and self.tick == state["last"]+1
                state["count"] = state["count"]+1 if repeat else 1
                state["candidate"] = shape
                if state["count"] >= 3:
                    state["target"], state["shape"] = dims, shape
            else:
                state["candidate"], state["count"] = None, 0
            state["last"] = self.tick
            old = state["current"]
            size = state["current"] = np.clip(state["target"], old/1.01, old*1.01)
            result.append({**obj, "body":{**body, "size":size, "shape":state["shape"]}})
        self.sizes = {i:s for i,s in self.sizes.items() if self.tick-s["last"] < 30}
        return result


class VehicleFilter:
    """One causal step per exposure. No interpolation using an endpoint.

    Use the supplied video tick rate, not the browser refresh rate. Track
    IDs belong to the upstream online association and are never reassigned.
    """
    def __init__(self, rate=36., noise=(3., 6.), max_gap=.25, coast=.21,
                 spread=1.5, correction=.35):
        self.rate = rate
        self.noise = noise
        self.max_gap = max_gap
        self.coast = coast
        self.spread = spread
        self.correction = correction
        self.active = {}
        self.sizes = BodySizes()
        self.last = None

    def update(self, seq, observations):
        if self.last is not None and seq <= self.last:
            raise ValueError("non-increasing exposure time")
        if any(o.tid != tid or o.seq != seq for tid, o in observations.items()):
            raise ValueError("inconsistent motion observation")
        self.last = seq
        current = {}
        for tid, last in self.active.items():
            dt = (seq-last.seq)/self.rate
            gap = (seq-last.observed_seq)/self.rate
            if gap > self.max_gap:
                continue
            prior, cov, F = predict(last, dt, self.noise)
            z = observations.get(tid)
            if z is None:
                prev = last.observation
                # Only bridge a recent well-established vehicle near a camera
                # edge. Occlusions elsewhere do not justify extra ghost cars.
                show = (gap <= self.coast and last.count >= 5
                        and prev.border and prev.quality >= .25
                        and np.trace(cov[:2,:2]) < self.spread**2)
                current[tid] = Estimate(seq,tid,prior,cov,last.yaw,last.observed_seq,
                                        last.count,prior,cov,F,prev,show)
                continue
            residual = z.xy - prior[:2]
            S = cov[:2, :2] + z.cov
            distance = sqrt(max(0., residual @ np.linalg.solve(S, residual)))
            R = z.cov * max(1., distance/2.8)**2
            if z.contact and last.observation.contact and abs(angle(z.yaw-last.yaw)) > .17:
                R = R * 5.
            K = np.linalg.solve(cov[:2,:2]+R, cov[:2]).T
            # Bound the update at a source change without freezing motion.
            update = K @ residual
            if self.correction is not None:
                # Scale by elapsed physical time, not the display frame count.
                # During acquisition motion is poorly observed, so allow part
                # of the first few innovations to identify initial velocity.
                warm = (1., .55, .25)[last.count-1] if last.count <= 3 else 0.
                limit = ((self.correction + .0025*z.radius) * (1 + min(1., gap*3))
                         + warm*(.18 + 13*gap))
                K *= min(1., limit/max(1e-8, np.linalg.norm(update[:2])))
            x = prior + K @ residual
            A = np.eye(4)
            A[:, :2] -= K
            P = A @ cov @ A.T + K @ R @ K.T
            yaw = _heading(last, z, x, P, dt)
            current[tid] = Estimate(seq,tid,x,P,yaw,seq,last.count+1,prior,cov,F,z)
        for tid, z in observations.items():
            if tid in current:
                continue
            r = rot(z.yaw)
            X = np.array([*z.xy, 0., 0.])
            P = np.zeros((4,4))
            P[:2,:2] = z.cov
            P[2:,2:] = (r * np.square([3.,15.])) @ r.T
            current[tid] = Estimate(seq,tid,X,P,z.yaw,seq,1,X,P,np.eye(4),z)
        # Do not duplicate a track when the upstream tracker has assigned a
        # new ID close to the predicted footprint.
        for tid, state in current.items():
            if not (state.show and state.coast):
                continue
            for other in current.values():
                if other.tid == tid or other.coast:
                    continue
                dx, dy = (state.x[:2] - other.x[:2]) @ rot(state.yaw)
                if abs(dx) < state.observation.size[0] and abs(dy) < .7*state.observation.size[1]:
                    state.show = False
                    break
        self.active = current
        return current

    def step(self, packet, ego, models, detections=None):
        seq = packet["seq"]
        if self.last is not None and seq <= self.last:
            raise ValueError("non-increasing exposure time")
        bundle = bundle_images(packet['image_tracks'], detections)
        observations = {o['id']: measure(seq, o, bundle[o['id']], models, ego)
                        for o in self.sizes.align(packet['objects'])}
        return self.update(seq, observations)


def smooth_history(history, rate=36.):
    """Fixed-interval RTS estimate, split at every initialization.

    No backward extrapolation before first confirmation or beyond last sighting.
    This estimate is a model-based offline reference, not independent truth.
    """
    from dataclasses import replace
    history = list(history)
    following = {}
    output = [{} for _ in history]
    for k in range(len(history)-1, -1, -1):
        for tid, item in history[k].items():
            nxt = following.get(tid)
            if nxt is None or (nxt.count == 1 and not nxt.coast):
                if not item.coast:
                    output[k][tid] = item
                continue
            B = np.linalg.solve(nxt.pred_cov, nxt.F @ item.p).T
            x = item.x + B @ (nxt.x - nxt.predicted)
            p = item.p + B @ (nxt.p - nxt.pred_cov) @ B.T
            target = (item.observation.yaw if item.observation.contact else
                      _motion_yaw(item.observation.yaw, x[2:], p[2:,2:], item.count))
            dt = (nxt.seq-item.seq)/rate
            dy = angle(target - nxt.yaw)*(1-exp(-dt*(10. if item.observation.contact else 5.)))
            yaw = angle(nxt.yaw+np.clip(dy, -.8*dt, .8*dt))
            output[k][tid] = replace(item, x=x, p=p, yaw=yaw)
        following = output[k]
    return output
