"""Use projected silhouettes to arbitrate camera handoffs.

The 3D assignment is provisional. A strongly clipped mask may validate that a
vehicle is still present without providing a useful new range measurement.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from hw4_frame_tracking import basis, box_points
from hw4_vehicle_motion import rot
from refit_hw4_public import ground, rays


class CameraTracks:
    """Short image tracks with optional unmatched rows in dense traffic."""

    def __init__(self):
        self.active = {}
        self.serial = 0
        self.paint = {}

    def step(self, seq, det):
        self.active = {i: path for i, path in self.active.items() if seq-path[-1][0] <= 8}
        ids = list(self.active)
        boxes = np.array([d['box'] for d in det], float).reshape(-1, 4)
        matches = {}
        if ids and len(det):
            predicted, elapsed = [], []
            for i in ids:
                path = self.active[i]
                s, box = path[-1]
                if len(path) > 1:
                    prev, older = path[0]
                    move = (box - older)/(s - prev)
                    box = box + move*min(5, seq-s)
                predicted.append(box)
                elapsed.append(seq-s)
            a = np.array(predicted)[:, None, :]
            widths = np.maximum(4, a[..., 2:] - a[..., :2])
            gap = a[..., :2] + a[..., 2:] - (boxes[:, :2]+boxes[:, 2:])
            center_dist = np.linalg.norm(gap/(2*widths), axis=2)
            area = np.maximum(1., (boxes[:, 2:]-boxes[:, :2]).prod(1))
            area_change = abs(np.log(area / widths.prod(2)))
            cost = center_dist + .36*area_change
            cost += .058*np.maximum(0, np.asarray(elapsed)[:, None]-1.)
            blank = np.full(3, np.nan)
            paint = np.array([self.paint.get(i, blank) for i in ids])
            observed = np.array([row['paint'] if row.get('paint') is not None else blank for row in det])
            colour = np.linalg.norm(paint[:, None, :]-observed, axis=-1)
            cost += .18*np.minimum(1.5, np.nan_to_num(colour, nan=0.)/80)
            # A new vehicle and an old one leaving the field of view should
            # not force unrelated cars between them to change IDs.
            optional = np.full((len(ids), len(ids)), 1.04)
            for j, k in zip(*linear_sum_assignment(np.column_stack((cost, optional)))):
                if k < len(det) and cost[j, k] < 1.04:
                    matches[k] = ids[j]
        result = []
        self.paint = {i: v for i, v in self.paint.items() if i in self.active}
        for k, box in enumerate(boxes):
            if k not in matches:
                self.serial += 1
            i = matches.get(k, self.serial)
            self.active[i] = [*self.active.get(i, [])[-3:], (seq, box)]
            value = det[k].get('paint')
            if value is not None:
                value = np.asarray(value, dtype=float)
                self.paint[i] = self.paint.get(i, value)*.6 + .4*value
            result.append(i)
        return result


class Lens:
    """Division projection with fixed intrinsics and a vectorized Jacobian."""
    delta = np.array([[0., 0., 0.], [.08, 0., 0.], [0., .08, 0.]])[:, None, :]

    def __init__(self, model):
        self.model = model
        self.eye = model[[6, 7, 4]]
        self.axes = basis(*model[1:4]).T
        self.solutions = {}

    def bounds(self, corners):
        q = (corners - self.eye) @ self.axes
        z = q[..., 2]
        d = z*z + 4.*self.model[5]*(q[..., 0]**2 + q[..., 1]**2)
        scale = (2.*self.model[0])/np.maximum(.01, z+np.sqrt(np.maximum(.0001, d)))
        uv = q[..., :2] * scale[..., None] + [319.5, 207.5]
        return np.concatenate((uv.min(-2), uv.max(-2)), axis=-1)

    def fit(self, bb, orientation, size):
        key = (*bb, *orientation.ravel(), *size)
        if key not in self.solutions:
            self.solutions[key] = self._fit(bb, orientation, size)
        return self.solutions[key]

    def _fit(self, bb, orientation, size):
        # The same geometric fit as fitted_center, evaluating three offsets
        # together so that the search uses only four calls to the lens.
        l, t, r, b = bb
        xy = ground(self.model, np.array([.5*(l+r), b-.5]))
        if not np.isfinite(xy).all():
            return None
        corners = box_points(np.zeros(2), orientation, *size)[None] + self.delta
        weights = np.array([l > 2, t > 2, r < 637, b < 413]) * [.85, .55, .85, 1.5]
        for _ in range(4):
            edges = self.bounds(corners + [*xy, 0.])
            jac = (edges[1:] - edges[0]).T / .08
            step = np.linalg.lstsq(jac*weights[:, None], (bb-edges[0])*weights, rcond=None)[0]
            xy += step/max(1., np.linalg.norm(step)/4)
        if np.mean(abs((self.bounds(corners[0]+[*xy, 0.])-bb)*weights)) > max(8, .18*(r-l)):
            return None
        return xy


def overlap_matrix(rects, observed):
    """Visible IoU and fraction of each observed rectangle covered."""
    clipped = np.clip(rects, [0., 0., 0., 0.], [640., 416., 640., 416.])
    a = clipped[:, None]
    b = observed[None]
    lo = np.maximum(a[..., :2], b[..., :2])
    hi = np.minimum(a[..., 2:], b[..., 2:])
    common = np.maximum(0., hi-lo).prod(-1)
    area_a = np.maximum(0., a[..., 2:]-a[..., :2]).prod(-1)
    area_b = np.maximum(0., b[..., 2:]-b[..., :2]).prod(-1)
    return common/np.maximum(1., area_a+area_b-common), common/np.maximum(1., area_b)


class Links:
    def __init__(self, models):
        self.lenses = {name: Lens(m) for name, m in models.items()}
        self.reset()

    def reset(self):
        self.lamps = {}
        self.history = {}

    def remember(self, cam, stamp, identities):
        history = self.history.setdefault(cam, {})
        for t in list(history):
            if stamp-t > 9:
                del history[t]
        history[stamp] = frozenset(identities)

    def distinct(self, track, key, stamp):
        """Two co-visible masks cannot be a handoff within one camera."""
        cam, local = key
        for tick, visible in self.history.get(cam, {}).items():
            if local in visible and any(c == cam and j != local and j in visible
                    and stamp-last <= 9 for (c,j), last in track['seen'].items()):
                return True
        return False

    def observe_lights(self, cam, stamp, keys, items, image):
        """A high central lamp plus a lower outer one is a rear-facing cue.

        Only accumulate on an end-on view before a body is acquired. A single
        red patch, or the paint on a red car, should not set the heading.
        """
        if cam not in ('front', 'back'):
            return
        for identity, det in zip(keys, items):
            l, t, r, b = map(int, det['box'])
            if (det['cls'] != 2 or min(l, t, 640-r, 416-b) < 3 or b-t < 16
                    or not .75 < (r-l)/(b-t) < 1.8):
                continue
            crop = image[t:b, l:r].astype(np.int16)
            red = crop[..., 2] - np.maximum(crop[..., 1], crop[..., 0]) > 35
            v, u = np.nonzero(red)
            x, y = np.abs((u+.5)/(r-l)-.5), (v+.5)/(b-t)
            if (red.mean() < .12 and np.count_nonzero((x < .16) & (y < .26)) >= 2
                    and np.count_nonzero((x > .26) & (y > .29) & (y < .73)) >= 2):
                key = cam, identity
                when, count = self.lamps.get(key, (-100, 0))
                self.lamps[key] = stamp, (count+1 if stamp-when <= 3 else 1)
        self.lamps = {key: v for key, v in self.lamps.items() if stamp-v[0] <= 3}

    def initial_heading(self, candidate, local, keys, yaw):
        """Resolve the ambiguous axis only at acquisition, never mid-track."""
        for key in keys:
            if self.lamps.get(key, (0, 0))[1] >= 2:
                away = local[1] > 0
                return candidate if (np.cos(candidate-yaw) > 0) == away else candidate+np.pi
        if local[1] < -2.*abs(local[0]) and np.cos(candidate-yaw) < 0:
            # A truck directly behind us in a bend usually follows the
            # current tangent. The far-side lane prior can point backwards.
            return yaw
        return candidate

    def low_truck(self, track, bundle):
        """Veto a tall profile only with repeated, complete height cues."""
        if track['cls'] != 7:
            track.pop('heights', None)
            return False
        history = track.setdefault('heights', [])
        if len(history) < 4:
            heights = []
            for o in bundle:
                l, t, r, b = o['det']['box']
                if (o['clipped'] or t < 3 or b > 413 or min(r-l, b-t) < 40
                        or o['det']['score'] < .4):
                    continue
                model = self.lenses[o['key'][0]].model
                u = .5*(l+r)
                top, foot = rays(model, np.array([[u,t], [u,b]]))
                if foot[2] < -.01:
                    ratio = (top[2]/foot[2]) * np.linalg.norm(foot[:2])/np.linalg.norm(top[:2])
                    heights.append(float(model[4]*(1.-ratio)))
            if heights:
                history.append(max(heights))
        return len(history) >= 3 and .9 < np.median(history) < 1.75

    def predict(self, tracks, stamp, origin, rotation, dims, templates):
        for lens in self.lenses.values():
            lens.solutions.clear()
        self.ids = list(tracks)
        self.index = {tid:j for j,tid in enumerate(self.ids)}
        predicted = []
        self.centers = {}
        for i in self.ids:
            tr = tracks[i]
            d = tr.get('display')
            delay = (stamp-tr['seq'])/36.
            if d is not None:
                pos = d.xy + delay*d.velocity
                yaw = d.heading
            else:
                pos = tr['xy'] + delay*tr['velocity']
                yaw = tr['yaw']
            size = templates.get(tr.get('shape'), dims[tr['cls']])[:3]
            p = (pos - origin) @ rotation
            self.centers[i] = pos
            predicted.append(box_points(p, rot(yaw).T @ rotation, *size))
        self.corners = np.asarray(predicted).reshape(-1, 8, 3)

    def assign(self, cam, tracks, predicted, owners, stamp, detections, image_ids=()):
        """Return 3D matches and masks to keep only in the image tracker."""
        self.remember(cam, stamp, image_ids)
        if not detections:
            return [], set()
        boxes = np.array([v['det']['box'] for v in detections])
        defer = {j for j, (o, (l,t,r,b)) in enumerate(zip(detections, boxes))
                 if o['clipped'] and r-l < .66*(b-t) and b-t >= 18
                 and o['key'] not in owners}
        if not self.ids:
            return [], defer
        # A mask without a reliable ground contact is still evidence of
        # identity. Do not let its neighbour steal that vehicle's 3D ID.
        present = {owners[cam,i] for i in image_ids if (cam,i) in owners}
        lens = self.lenses[cam]
        rects = lens.bounds(self.corners)
        visible = np.isfinite(rects).all(1)
        visible &= np.linalg.norm(rects[:, 2:]-rects[:, :2], axis=1) < 1050.
        ious, cover = overlap_matrix(rects, boxes)
        ious[~visible] = 0.
        cover[~visible] = 0.
        count = len(self.ids)
        cost = np.full((count, len(detections)+count), 4.8)
        cost[:, :len(detections)] = 1e4
        for j, obs in enumerate(detections):
            owner = owners.get(obs['key'])
            clipped = obs['clipped']
            bw = boxes[j, 2] - boxes[j, 0]
            bh = boxes[j, 3] - boxes[j, 1]
            # Keep the image track with a recent, compatible projection even
            # when a nearby body's ground estimate happens to be closer.
            reserved = (owner is not None and stamp-tracks[owner]['seen'][obs['key']] <= 5
                        and ious[self.index[owner], j] > .21)
            for a, tid in enumerate(self.ids):
                tr = tracks[tid]
                same = owner == tid
                if not same and (reserved or tid in present or self.distinct(tr, obs['key'], stamp)):
                    continue
                iou = ious[a, j]
                color = (0. if obs['paint'] is None or tr['paint'] is None
                         else np.linalg.norm(tr['paint']-obs['paint'])/60.)
                dt = (stamp-tr['seq'])/36.
                distance = np.linalg.norm(predicted[tid]-obs['center'])
                gate = 3.+min(2., 10*dt)+1.5*clipped+2.*same
                if iou > .40 and dt <= .14 and color < 1.35 and tr['count'] >= 4:
                    # Contact-only depth from a narrow silhouette can distort
                    # the raw velocity. Check against the fitted body as well.
                    distance = min(distance, np.linalg.norm(self.centers[tid]-obs['center']))
                    if not clipped and (same or tr['cls'] == obs['label']):
                        gate += 2.*iou
                # A small piece at the sensor boundary can imply an arbitrary
                # depth. Do not spawn a second body inside an existing one.
                if (clipped and (cover[a, j] > .8 or iou > .4) and iou > .13 and tr['count'] >= 4
                        and dt <= .09 and bh > 16):
                    defer.add(j)
                    if iou < .42 and not same:
                        continue
                if color > 1.9 and not same:
                    continue
                if distance > gate and not (same and iou > .21) and not (
                        iou > .53 and not clipped and color < 1.3 and distance < gate*2.):
                    continue
                mismatch = obs['label'] != tr['cls']
                score = (min(distance, 1.75 + .6*gate) + min(color, 1.7)
                         + .45*mismatch - 3.3*same - 2.*iou)
                if clipped and iou < .14 and not same and bw < 1.2*bh:
                    score += 1.4
                cost[a, j] = score
        matches = []
        for a, j in zip(*linear_sum_assignment(cost)):
            if j < len(detections) and cost[a, j] < 4.8:
                matches.append((self.ids[a], j))
                defer.discard(j)
        return matches, defer
