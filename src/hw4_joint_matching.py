"""Causal six-camera assignment for already initialized 3D vehicles.

The existing estimator supplies locked body dimensions and provisional poses.
All lenses vote against ONE predicted world state per vehicle. A camera may give
that state one observation, and each detection has at most one owner. A current
mask can maintain an existing identity but cannot initialize a car by itself.
"""
from collections import defaultdict
from dataclasses import dataclass, field, replace
from math import cos, exp, hypot, sin, tanh

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from hw4_frame_tracking import box_points, project
from hw4_track_links import overlap_matrix
from hw4_track_visibility import collides, iou
from hw4_joint_footprints import protect, separation, translated
from hw4_vehicle_motion import angle, local_pose, rot, world_pose
from refit_hw4_public import rays


def body_id(key):
    return '%d/%d' % tuple(key)


def limit(vec, length):
    return vec * min(1., length / max(.00001, hypot(*vec)))


@dataclass
class State:
    key: tuple
    body: dict
    xy: np.ndarray
    heading: float
    vel: np.ndarray
    time: float
    update: float
    measured: int
    status: str
    count: int = 0
    views: dict = field(default_factory=dict)
    anchors: dict = field(default_factory=dict)
    edge: bool = False
    source: tuple = ()
    arrival: float = -100.
    last_mask: float = -100.
    front_exit: bool = False
    recent: int = 0
    strength: float = 0.
    lateral_bias: float = 0.
    forward_bias: float = 0.
    range_rate: float = 0.

    def forecast(self, now):
        return self.xy + self.vel * (now - self.time)

    def seen(self, obs, now):
        return now - self.views.get(obs, (-1.e9, 0))[0] < .29


@dataclass
class Fit:
    score: float
    overlap: float
    dx: float
    dy: float
    coverage: float
    known: bool
    corroborated: bool = False


def separate_masks(a, b):
    """A second small box almost contained in the first can be a body part."""
    x, y, u, v = a
    l, t, r, d = b
    ar, br = (u-x)*(v-y), (r-l)*(d-t)
    common = max(0, min(r,u)-max(l,x))*max(0, min(d,v)-max(t,y))
    return min(ar,br) > .44*max(ar,br) or common < .80*min(ar,br)


def mask_coverage(contour, rectangle):
    """Fraction of the convex mask inside the predicted 3D silhouette."""
    if contour is None:
        return .5
    hull, area = contour
    common, _ = cv2.intersectConvexConvex(hull, cv2.convexHull(rectangle.astype('f')))
    return max(0., min(1., common / area))


def image_evidence(images, masks):
    boxes, contours = {}, {}
    for cam, seen in images.items():
        if len(seen) != len(masks[cam]):
            raise ValueError('detection count mismatch')
        for det, mask in zip(seen, masks[cam]):
            key = cam, det['id']
            if key in boxes or det['box'] != mask['box'] or mask['cls'] != det['cls']:
                raise ValueError('inconsistent camera observation')
            boxes[key] = det
            poly = mask.get('poly')
            if poly and len(poly) > 2:
                hull = cv2.convexHull(np.asarray(poly, dtype='f'))
                area = cv2.contourArea(hull)
                if area > 1.:
                    contours[key] = hull, area
    return boxes, contours


def project_all(models, tracks, capture, now, boxes, contours):
    """Compute costs independently of image order using a shared pose prior."""
    keys = sorted(tracks)
    if not keys:
        return {}
    shapes = []
    for key in keys:
        tr = tracks[key]
        p = local_pose(tr.forecast(now), tr.heading, capture)
        shapes.append(box_points(np.asarray(p[:2]), rot(p[2]).T, *tr.body['size']))
    shapes = np.asarray(shapes)
    pairs = {}
    for cam, model in models.items():
        refs = sorted(key for key in boxes if key[0] == cam)
        if not refs:
            continue
        pixels, z = project(model, shapes)
        rects = np.concatenate((pixels.min(1), pixels.max(1)), axis=1)
        visible = np.isfinite(rects).all(axis=1) & (z.mean(1) > .25)
        visible &= np.max(rects[:, 2:] - rects[:, :2], axis=1) < 1150.
        rects = rects.clip(0, [640, 416, 640, 416])
        measured = np.array([boxes[x]['box'] for x in refs], dtype=float)
        iou, frac = overlap_matrix(rects, measured)
        wh = np.maximum(4., rects[:, 2:] - rects[:, :2])
        base = np.maximum(4., measured[:, 2:] - measured[:, :2])
        delta = (rects[:, None, :2] + rects[:, None, 2:] - measured[None, :, :2]
                 - measured[None, :, 2:]) / (wh[:, None] + base[None])
        for i, j in zip(*np.where(visible[:, None] & (iou > .045))):
            key, ref = keys[i], refs[j]
            tr = tracks[key]
            known = tr.seen(ref, now)
            dx, dy = abs(delta[i, j])
            mask = mask_coverage(contours.get(ref), pixels[i])
            # Calibrated horizontal bearing is more stable than vertical
            # position near a curb or where part of a vehicle is occluded.
            score = (.39 * iou[i, j] + .21 * mask + .13 * frac[i, j] +
                     .27 * exp(-4. * dx*dx - 1.7 * dy*dy))
            pairs[key, ref] = Fit(score, iou[i, j], dx, dy, mask, known)
    return pairs


def overlap_rays(models, boxes):
    """Reciprocal cross-camera candidates for small, overlapping silhouettes.

    Lift the center of a mask along its calibrated bearing. Approximate range
    uses apparent height and is only a test for association, never a new
    position. The fit tolerates moderate truncation at the image boundary.
    """
    rows = []
    for cam, model in models.items():
        refs = [q for q, det in sorted(boxes.items()) if q[0] == cam and
                det['score'] >= .25 and det['cls'] in (2, 7)]
        if not refs:
            continue
        pixels = np.array([boxes[q]['box'] for q in refs], dtype=float)
        x, y, u, v = pixels.T
        width, height = u-x, v-y
        center = .5*(x+u)
        width = np.where((x<3)|(u>637), np.maximum(width,1.3*height),width)
        center = np.where(x<3,u-width*.5,np.where(u>637,x+width*.5,center))
        mid = (y+v)*.5
        rr = rays(model, np.stack((center,mid),axis=1))
        for i,(q,r) in enumerate(zip(refs,rr)):
            if (min(height[i], u[i]-x[i]) < 12 or not .63 < width[i]/height[i] < 2.45
                    or height[i] > .12*model[0] or min(x[i],640-u[i]) > 166):
                continue
            dist = 1.6*model[0]/height[i]
            radius = model[6:8] + dist*r[:2]/hypot(*r[:2])
            rows.append((q, radius, width[i]/model[0], dist))
    candidates = defaultdict(list)
    for i,(a,u,width,d) in enumerate(rows):
        for b,v,wide,e in rows[:i]:
            if a[0] == b[0] or not .66 < width/wide < 1.52 or not .72 < d/e < 1.39:
                continue
            offset = abs(u[0]*v[1]-u[1]*v[0])/max(1.,hypot(*u)*hypot(*v))
            if offset > min(.066,.37*(width+wide)) or u@v <= 0.:
                continue
            score = 2.*offset/(width+wide) + .4*abs(width-wide)/(width+wide) + abs(d-e)/(d+e)
            candidates[a].append((score,b))
            candidates[b].append((score,a))
    best = {}
    for q, links in candidates.items():
        links.sort()
        if len(links) == 1 or links[1][0] > links[0][0]+.10:
            best[q] = links[0][1]
    return {a:b for a,b in best.items() if best.get(b) == a}


def assign_lenses(tracks, models, boxes, pairs, sources, now):
    """Solve the camera slots of a common 3D assignment.

    With a fixed prediction the bipartite cost factorizes by camera. The
    subsequent body assignment couples all six sets of matched silhouettes.
    Dummy columns leave unmatched tracks and ambiguous masks alone.
    """
    votes = {}
    cand = defaultdict(list)
    for (key, ref), fit in pairs.items():
        owner = sources.get(boxes[ref]['track_id'])
        if owner is not None and owner != key:
            continue
        if not fit.known and not fit.corroborated and (fit.score < .29 or fit.dx > .50):
            continue
        score = .72*fit.corroborated + fit.score + .34 * fit.known + .23 * (owner == key)
        score += .06 * boxes[ref]['score']
        floor = .43 if fit.known or owner == key else .55
        if tracks[key].count >= 9 and tracks[key].seen(ref, now):
            score += .14
        if fit.score > .30 and fit.dx < .37 and fit.dy < .58 and fit.overlap > .17:
            score += .19
        if score > floor:
            cand[ref[0]].append((key, ref, score - floor))
    for cam in models:
        options = cand[cam]
        if not options:
            continue
        keys = sorted({k for k, _, _ in options})
        refs = sorted({o for _, o, _ in options})
        by_track = {k: i for i, k in enumerate(keys)}
        by_image = {o: j for j, o in enumerate(refs)}
        cost = np.zeros((len(keys), len(refs)+len(keys)))
        for key, ref, gain in options:
            cost[by_track[key], by_image[ref]] = gain
        for i, j in zip(*linear_sum_assignment(cost, maximize=True)):
            if cost[i, j] > 0:
                votes[refs[j]] = keys[i]
    return votes


def transition(tr, row, incoming, other, pairs, votes, capture, now, body):
    """Rate a new local 3D proposal against an existing physical identity."""
    if tr.count < 3 or not incoming or tr.key[0] == row[0]:
        return 0.
    # An active detection of another vehicle in the same lens rules out a join.
    cams = {c for c, _ in incoming}
    if any(c in cams for c, _ in other):
        return 0.
    shared = [ref for ref in incoming if votes.get(ref) == tr.key]
    if not shared:
        return 0.
    p, yaw = world_pose(row[5:8], capture)
    error = p - tr.forecast(now)
    r = max(2., hypot(*row[5:7]))
    direction = rot(capture[2]) @ (np.array(row[5:7]) / r)
    radial = abs(error @ direction)
    side = abs(error[0]*direction[1] - error[1]*direction[0])
    age = now - tr.update
    strong = any(tr.seen(q, now) for q in shared)
    cross = any(c not in cams and now - tm < .47 for (c, _), (tm, _) in tr.views.items())
    if not cross and not (strong and age < .45 and tr.recent >= 2):
        return 0.
    # When a lens supplied a different direct tracklet a few frames ago,
    # joining again on a single new partial mask can absorb a passing neighbour.
    if (not strong and any(q[0] in cams and q not in incoming and now-t < .13
                           for q,t in tr.anchors.items())):
        return 0.
    entering = tr.edge and tr.count > 5 and age < .45 and not other
    # A range jump perpendicular to the optical baseline is common when a
    # partially visible car moves into another lens. If this local tracklet
    # already belonged to the same body, include its previous ray history.
    linked = (cross and strong and any(tr.views.get(q,(0,0))[1] >= 2 for q in shared)
              and side < .65+.06*r and radial < min(11.,.42*r) and tr.count >= 5)
    # Angular extent and the identity in the second lens can be reliable
    # while the depth of a small/partially clipped proposal is not.
    range_scale = max(r, hypot(*(tr.forecast(now)-capture[:2])))
    peer = any(pairs[tr.key,q].corroborated and pairs[tr.key,q].dx < .44 for q in shared)
    confirmed = (cross and peer and side < .9 + .054*r and
                 radial < min(11.,.39*range_scale) and tr.count >= 3)
    if other and not strong and not confirmed and (hypot(*error) > 3.8 or side > 2.65):
        return 0.
    reentry = (not other and cross and tr.count >= 5 and any(
               pairs[tr.key,q].score > .73 and pairs[tr.key,q].dx < .22 for q in shared)
               and (tr.status == 'stopped' or age < .48) and side < 1.50 and
               (tr.time > now-.105 or any(tr.views.get(q,(0,0))[1]>6 for q in shared)))
    if not linked and not confirmed and (radial > min(12. if entering else 7., 1.35 + r*.24 + 4.*age) or side > .72 + .040*r + 2.*age + .45*strong + 1.0*bool(other)):
        return 0.
    colour = np.linalg.norm(np.subtract(tr.body['paint'], body['paint']))
    length = abs(tr.body['size'][1] - body['size'][1])
    if length > 2. or (colour > .42 and not (strong or confirmed)):
        return 0.
    fit = max((pairs[tr.key, q] for q in shared), key=lambda f: f.score)
    if fit.dx > .40 and not (strong or confirmed):
        return 0.
    angular = abs(sin(yaw - tr.heading))
    score = (fit.score + .26*strong + .08*cross + .04*(len(shared)-1)
             - .09*side - .04*radial - .23*colour - .16*angular - .18*age)
    if confirmed:
        score += 1.10
    if reentry:
        score += .76
    if linked and fit.overlap > .14:
        score += .46
    if entering and fit.score > .53 and fit.dx < .34:
        score += .20
    if other and fit.overlap > .17 and side < 2.55 and radial < 2.7 and tr.count > 7:
        score += .34
    if other and side < 2.65 and radial < 2.7 and fit.dx < .40 and fit.overlap > .17:
        score += .13
    if not strong and not reentry and age > .25 and not entering and tr.time < now-.08:
        return 0.
    return max(0., score - .32)


def choose_bodies(tracks, rows, aliases, groups, pairs, votes, capture, now, bodies):
    """Globally assign fresh 3D proposals, preserving established identities."""
    bindings = {}
    fresh = []
    occupied = defaultdict(list)
    for r in rows:
        label = tuple(r[:2])
        if label in aliases:
            key = aliases[label]
            bindings[label] = key
            if not r[12]:
                occupied[key].extend(groups[r[0]])
        elif not r[12]:
            fresh.append(r)
    if not fresh:
        return bindings
    keys = sorted(tracks)
    ids = {key: i for i, key in enumerate(keys)}
    cost = np.zeros((len(fresh), len(keys)+len(fresh)))
    for i, row in enumerate(fresh):
        incoming = groups[row[0]]
        for key in {votes.get(ref) for ref in incoming} - {None}:
            confidence = transition(tracks[key], row, incoming, occupied[key], pairs,
                                    votes, capture, now, bodies[body_id(row[:2])])
            cost[i, ids[key]] = confidence
    for i, j in zip(*linear_sum_assignment(cost, maximize=True)):
        label = tuple(fresh[i][:2])
        bindings[label] = keys[j] if cost[i, j] > 0 else label
    return bindings


def bearing_fit(proposal, heading, body, matched, models, boxes, capture):
    """Fit one translation to the visible left and right silhouette bearings.

    The range prior prevents a nearly parallel pair of sightlines from
    triangulating an arbitrary depth. Clipped masks carry identity only.
    """
    a, b, d, e, f = 1., 0., 1., 0., 0.
    for ref in matched:
        x, y, u, v = boxes[ref]['box']
        if min(x, y, 640-u, 416-v) < 3 or u-x < 14 or v-y < 9:
            continue
        model = models[ref[0]]
        edges = rays(model, np.array([[x,(y+v)*.5], [u,(y+v)*.5]]))
        alpha, beta = np.arctan2(edges[:, 0], edges[:, 1]) + capture[2]
        mid = alpha + .5 * angle(beta-alpha)
        nx, ny = cos(mid), -sin(mid)
        z = proposal - capture[:2] - rot(capture[2]) @ model[6:8]
        distance = hypot(*z)

        def support(theta):
            return .47*(body[0]*abs(cos(theta-heading)) + body[1]*abs(sin(theta-heading)))

        bias = .5*(support(alpha) - support(beta)) / max(.25, cos(.5*angle(beta-alpha)))
        residual = bias - nx*z[0] - ny*z[1]
        scale = .20 + .015*distance
        weight = 1.7 * boxes[ref]['score'] / (1. + (residual / (scale*2.))**2)
        a += weight*nx*nx
        b += weight*nx*ny
        d += weight*ny*ny
        e += weight*nx*residual
        f += weight*ny*residual
    return np.array([d*e-b*f, a*f-b*e]) / (a*d - b*b)


def correct(tr, row, matches, boxes, models, capture, now):
    """Predict once in the world, then condition one state on all current rays."""
    dt = now - tr.time
    prior = tr.forecast(now)
    shape = tr.body['size']
    if row is None:
        point, heading, velocity, status = prior, tr.heading, tr.vel.copy(), tr.status
        gain = .42
    else:
        raw, yaw = world_pose(row[5:8], capture)
        speed = np.asarray(row[8:10])
        status = row[13]
        if dt > .32:
            tr.range_rate = 0.
            return raw, yaw, speed, status
        r = hypot(*row[5:7])
        near = max(0., min(1., (18.-r)/10.))
        heading = angle(tr.heading + .77 * angle(yaw-tr.heading))
        error = raw-prior
        # A detector may restart range and velocity at camera entry. Do not
        # zero a moving car on the first partial observation through a new lens.
        switched = tuple(row[:2]) != tr.source
        if switched and not row[12]:
            tr.arrival = now
        transition_age = now-tr.arrival
        changing = transition_age < .48
        if changing and abs(angle(yaw-tr.heading)) > 2.4:
            heading = tr.heading
        if changing and tr.status == 'stopped' and hypot(*error) > 1.8:
            speed, status = tr.vel, tr.status
        if changing and transition_age < .18 and hypot(*tr.vel) > 4.:
            if status == 'unknown' or hypot(*speed) < .48*hypot(*tr.vel):
                speed, status = tr.vel, tr.status
        v_gain = 1.-exp(-dt/(.088 if changing else .034))
        velocity = tr.vel + v_gain * (speed-tr.vel)
        if status == 'stopped':
            velocity = np.zeros(2)
        # Smooth acceleration perpendicular to the road while retaining the
        # better-constrained advance along the direction of motion.
        basis = rot(capture[2])
        # Reject unconfirmed transverse speed changes. The reference frame
        # moves with the ego heading, while velocity itself stays world-relative.
        if tr.count > 2 and status != 'stopped':
            dv = (velocity - tr.vel) @ basis[:,0]
            max_dv = dt * (5. + near*6.)
            velocity += basis[:,0] * (max_dv*tanh(dv/max_dv) - dv)
        side, forward = error @ basis
        decay = (1. - .65*near)
        lateral = 1. - exp(-dt/(.085*decay))
        longitudinal = 1. - exp(-dt/(.037*decay))
        if row[12]:
            lateral *= .5
            longitudinal *= .7
        if tr.status == 'stopped' and status == 'stopped':
            lateral *= .28
            longitudinal *= .38
        side_max = (1.08 + 2.5*near + min(.75, hypot(*velocity)*.07)) * dt
        forward_max = (10. + 3.*near) * dt
        if changing:
            side_max *= min(1., .30 + 1.9*transition_age)
            forward_max *= min(1., .30 + 1.9*transition_age)
        move = np.array([side_max * tanh(lateral*side/side_max),
                         forward_max * tanh(longitudinal*forward/forward_max)])
        point = prior + basis @ move
        gain = .105*(1. - .55*near)
        if status == 'stopped':
            gain *= .22
    if matches:
        offset = bearing_fit(point, heading, shape, matches, models, boxes, capture)
        point += limit(gain*offset, .035 + dt)
        if row is not None and not row[12]:
            # Lateral smoothing changes a side camera's bearing. Solve the
            # forward coordinate on the observed ray at the new lateral range.
            # Front/back rays are ill-conditioned for this constraint.
            p = (point - capture[:2]) @ basis
            weighted = mass = 0.
            for ref in matches:
                if boxes[ref]['track_id'] != row[0]:
                    continue
                origin = models[ref[0]][6:8]
                u, v = np.asarray(row[5:7]) - origin
                if abs(u) <= .42*hypot(u,v):
                    continue
                target = origin[1] + (p[0]-origin[0])*v/u
                l,t,r,b = boxes[ref]['box']
                if min(l,640-r)>3 and (r-l)>16 and (b-t)>9:
                    # Pull along the longitudinal axis towards the current
                    # image bearing, including the prism's perspective bias.
                    ray = rays(models[ref[0]], np.array([[l,(b+t)*.5],[r,(b+t)*.5]]))
                    a,beta = np.arctan2(ray[:,0],ray[:,1])
                    mid = a + .5*angle(beta-a)
                    if abs(sin(mid)) > .6:
                        def radius(x):
                            return .47*(shape[0]*abs(cos(x))+shape[1]*abs(sin(x)))
                        local = heading-capture[2]
                        bias = .5*(radius(a-local)-radius(beta-local))/max(.25,cos(mid-a))
                        measured = origin[1] + ((p[0]-origin[0])*cos(mid)-bias)/sin(mid)
                        target += .51*tanh((measured-target)/.76)
                weight = boxes[ref]['score']
                weighted += weight*(target-p[1])
                mass += weight
            if mass > 0.:
                step = dt * (12. if changing else 11.)
                weight = 1.-exp(-dt/.032)
                point += basis[:,1]*step*tanh(weight*weighted/(mass*step))
    # Reconcile the image correction with forward motion, including partial
    # masks. Avoid changing lane range abruptly when a box is clipped.
    axis = rot(capture[2])[:,1]
    if 0. < dt <= .11:
        extra = (point-prior) @ axis
        # Filter the correction velocity in metres per second so that an
        # exposure covering two sensor intervals can advance twice as far.
        blend = 1. - exp(-dt/.033)
        rate = extra/dt
        tr.range_rate += blend*(rate-tr.range_rate)
        point += axis * (dt*.54*tr.range_rate-extra)
    else:
        tr.range_rate = 0.
    return point, heading, velocity, status


def format_row(tr, source, state, capture, display, delay, now):
    point, heading, vel, status = state
    # Remove sub-frame jitter from variable sensor-to-display delays. The
    # corrected presentation velocity is never fed back as a measurement.
    dt = now - tr.time
    right = rot(capture[2])[:,0]
    if 0. < dt <= .06 and hypot(*vel) > 4. and status == 'moving':
        bias = ((point - tr.xy) / dt - vel) @ right
        tr.lateral_bias = .6*tr.lateral_bias + .4*bias if abs(bias) < 3.5 else 0.
    else:
        tr.lateral_bias = 0.
    forward = rot(capture[2])[:,1]
    if 0. < dt <= .06:
        speed_error = ((point-tr.xy)/dt-vel) @ forward
        tr.forward_bias = .5*tr.forward_bias+.5*speed_error if abs(speed_error)<10. else 0.
    else:
        tr.forward_bias = 0.
    shown = local_pose(point + delay*(vel+.8*tr.lateral_bias*right+.85*tr.forward_bias*forward),
                       heading, display)
    observed = local_pose(point, heading, capture)
    # Relative velocity depends on the final, collision-checked position.
    data = [round(float(v), 6) for v in (*shown, *observed, *vel)] + [0., 0.]
    if source is None:
        tail = [1, status, 'predict', tr.measured, 0., 'mask']
    else:
        tail = list(source[12:])
        tail[1] = status
        if source[12]:
            tail[3] = tr.measured
    return [*tr.key, *data, *tail]


class JointTracker:
    """One independent session. Inputs to step are a single exposure only."""

    def __init__(self, models, hz=36.):
        self.models = dict(sorted(models.items()))
        self.hz = hz
        self.states = {}
        self.last_input = {}
        self.alias = {}
        self.clock = -1
        self.previous = set()
        self.separate = {}
        self.correspondence = {}
        self.votes = {}

    @property
    def bodies(self):
        return {body_id(k): tr.body for k, tr in self.states.items()}

    def _expire(self, now, rows):
        """Keep warm identities past the bridge horizon. The exporter owns the archive."""
        cutoff = now - 1.5
        self.states = {k: tr for k, tr in self.states.items() if tr.time >= cutoff}
        self.last_input = {k: t for k, t in self.last_input.items() if t >= cutoff}
        self.alias = {src: key for src, key in self.alias.items()
                      if src in self.last_input and key in self.states}
        self.last_input.update((tuple(r[:2]), now) for r in rows)

    def step(self, ego, delay, rows, images, masks, bodies, decisions):
        stamp = ego.seq
        if stamp <= self.clock or not 0 <= delay < 1/self.hz+1.e-6:
            raise ValueError('invalid exposure clock')
        if set(self.models) != set(images) or set(images) != set(masks):
            raise ValueError('incomplete rig packet')
        if len({r[0] for r in rows}) != len(rows):
            raise ValueError('duplicate input body')
        now = stamp / self.hz
        capture, display = ego.pose(), ego.pose(delay)
        boxes, contours = image_evidence(images, masks)
        groups = defaultdict(list)
        for ref, obs in boxes.items():
            groups[obs['track_id']].append(ref)
        for r in rows:
            if r[15] > stamp or (not r[12] and r[15] != stamp):
                raise ValueError('invalid last observation')
            if bodies[body_id(r[:2])]['lock'] > stamp:
                raise ValueError('body not available at this exposure')
        self.clock = stamp
        self._expire(now, rows)
        direct = {r[0]:tuple(r[:2]) for r in rows if not r[12]}
        live = {k:v for k,v in self.states.items() if now-v.time < .44}
        established = {i:self.alias[k] for i,k in direct.items()
                       if k in self.alias and self.alias[k] in live}
        pairs = project_all(self.models, live, capture, now, boxes, contours)
        self.separate = {k:v for k,v in self.separate.items() if now-v[0] < .63}
        for cam, objs in images.items():
            for j, x in enumerate(objs):
                for y in objs[:j]:
                    if iou(x['box'],y['box']) < .32:
                        a,b = (cam, x['id']), (cam, y['id'])
                        hits = self.separate.get((a,b), (0,0))[1] + 1
                        self.separate[a,b] = self.separate[b,a] = now, hits
        def independent(a,b):
            return a[0] == b[0] and self.separate.get((a,b),(0,0))[1] >= 2

        # A split can become apparent several exposures after a join.
        # Keep the primary source. Release an alias if both become independently
        # visible in the same lens, without changing any past output.
        for origin,key in sorted(established.items()):
            if direct[origin] == key:
                continue
            peers = [m for m,v in established.items() if v == key and m != origin
                     and (direct[m] == key or m < origin)]
            if any(a[0] == b[0] and separate_masks(boxes[a]['box'], boxes[b]['box'])
                   for peer in peers for a in groups[peer] for b in groups[origin]):
                self.alias[direct[origin]] = direct[origin]
                established[origin] = direct[origin]
        pairs = {(key,ref): f for (key,ref), f in pairs.items()
                 if not any(independent(q,ref) for q in live[key].anchors if q != ref)}
        # Mutual angular support from a second camera can validate a new
        # observation even when its independently estimated range is biased.
        observed = overlap_rays(self.models, boxes)
        shared = {a:(b,t) for a,(b,t) in self.correspondence.items()
                  if now-t < .16 and a in boxes and b in boxes}
        for a,b in observed.items():
            if a not in shared and b not in shared:
                shared[a],shared[b] = (b,now),(a,now)
            if a in shared and shared[a][0] == b:
                shared[a] = b,now
        self.correspondence = shared
        for (key,ref),fit in pairs.items():
            if ref in shared:
                other = shared[ref][0]
                alternative = pairs.get((key,other))
                if (alternative and alternative.known and alternative.score > .32 and
                        live[key].views[other][1] >= 3):
                    fit.corroborated = True
        # Prefer an established paired bearing to a more recent, single-lens
        # guess when both candidates have been seen as distinct neighbours.
        known_pairs = {r for (k, r), f in pairs.items() if f.corroborated and f.dx < .47}
        for (k, ref), fit in list(pairs.items()):
            if ref in known_pairs and not fit.corroborated and ref not in live[k].anchors:
                peer = shared[ref][0]
                if any(independent(q,peer) and n >= 3 and now-t<.14
                       for q,(t,n) in live[k].views.items()):
                    del pairs[k,ref]
        votes = assign_lenses(live, self.models, boxes, pairs, established, now)
        mapping = choose_bodies(live, rows, self.alias, groups, pairs, votes,
                                capture, now, bodies)
        self.alias.update(mapping)
        combined = defaultdict(list)
        for r in rows:
            source = tuple(r[:2])
            if source not in mapping:
                raise ValueError('prediction without source')
            combined[mapping[source]].append(r)
        # Preserve the camera texture of the continuing source whenever possible.
        chosen = {k:min(items, key=lambda r:(r[12], tuple(r[:2]) != k, r[0]))
                  for k, items in combined.items()}
        matched = defaultdict(dict)
        def area(item):
            ref, obj = item
            l,t,r,b = obj['box']
            return -(r-l)*(b-t), ref

        for ref, obs in sorted(boxes.items(), key=area):
            label = direct.get(obs['track_id'])
            if label is not None:
                key = mapping[label]
                matched[key].setdefault(ref[0], ref)
        for ref, key in votes.items():
            if boxes[ref]['track_id'] in direct or ref[0] in matched[key]:
                continue
            tr = live[key]
            fit = pairs[key, ref]
            if tr.count < 3 or boxes[ref]['score'] < .26:
                continue
            previous = fit.known and fit.score >= .27 and fit.dx < .70
            fresh = fit.score >= .56 and fit.dx <= .28 and fit.coverage > .53
            peer = shared.get(ref, (None,))[0]
            mutual = (peer is not None and votes.get(peer) == key and fit.score > .32
                      and fit.dx < .48 and fit.overlap > .16)
            if any(independent(q,ref) for q in tr.views):
                continue
            # Do not claim an incidental box while the predicted car's
            # previous local ID is still present and distinct in that lens.
            if any(q != ref and q[0] == ref[0] and q in boxes
                   and iou(boxes[q]['box'], boxes[ref]['box']) < .48 for q in tr.views):
                continue
            if not previous and not mutual and any(q[0]==ref[0] for q in tr.anchors):
                continue
            if not previous and not mutual and any(
                    q[0] == ref[0] and now-t < .14 for q,(t,_) in tr.views.items()):
                continue
            if previous or mutual or (fresh and (fit.score > .73 or self.votes.get(ref) == key)):
                matched[key][ref[0]] = ref
        self.votes = votes
        veto = {tuple(d[:2]):d for d in decisions}
        # A new mask may carry a previously observed body across a camera seam.
        for key, tr in live.items():
            if key in chosen or key not in self.previous or now-tr.time > .060:
                continue
            support = [ref for ref in matched[key].values()
                       if boxes[ref]['score'] >= .30 and pairs[key,ref].score > .31]
            fresh = any(tr.seen(q, now) or pairs[key,q].score > .65 for q in support)
            # Allow a short passage across a blind wedge after a car actually
            # exits at the image edge. Only reliable motion has this privilege.
            seam = (tr.front_exit and tr.count >= 7 and
                    now-tr.update < min(.435, .25 + tr.count*.022))
            decision = veto.get(tr.source)
            occluded = (decision is not None and decision[-1] in ('conflict','occupied')
                         and decision[2] == tr.measured)
            # A short partial occlusion is credible when the other 3D body
            # does not occupy the same physical footprint at either instant.
            age = now-tr.update
            coast = (age < .125 and tr.count >= 2 and occluded)
            recovery = (tr.count >= 1 and stamp-tr.measured < self.hz*.235 and
                        (fresh or (decision and decision[-1]=='uncertain'
                                   and tr.recent > 0 and now-tr.last_mask < .17)))
            can_bridge = (decision is not None and decision[-1] in ('uncertain', 'existence')
                          and age <= .226 and now-tr.last_mask <= .16 and tr.count >= 2)
            warm = min(1., tr.count/8 + .24*tr.strength)
            can_bridge |= (age <= .082 + .18*warm and (tr.count > 1 or tr.strength >= .3)
                           and (now-tr.last_mask < .16 or decision is not None or tr.front_exit))
            tracking = (tr.count >= 3 and age < 1.23 and
                        any(tr.seen(q,now) and boxes[q]['score'] > .29 for q in support))
            if not support and not tr.front_exit and not occluded and not decision:
                can_bridge &= not tr.edge or age < .12
            if can_bridge or recovery or coast or tracking or seam:
                chosen[key] = None
        proposals = []
        for key, row in chosen.items():
            tr = self.states.get(key)
            if tr is None:
                if row is None or row[12]:
                    raise ValueError('new identity without measurement')
                xy, yaw = world_pose(row[5:8], capture)
                body = bodies[body_id(key)]
                self.bodies[body_id(key)] = body
                tr = self.states[key] = State(key, body, xy, yaw, np.array(row[8:10]),
                                              now, now, stamp, row[13])
            elif row is None or row[12]:
                # A rejected continuation must not update the rate filters.
                tr = replace(tr)
            refs = sorted(matched[key].values())
            if tr.time == now:
                state = tr.xy, tr.heading, tr.vel, tr.status
            else:
                state = correct(tr, row, refs, boxes, self.models, capture, now)
            output = format_row(tr, row, state, capture, display, delay, now)
            if row is None and not refs:
                output[-1] = 'motion'
            proposals.append((tr, row, refs, state, output, np.asarray(tr.body['size'])))
        fixed = [item for item in proposals if item[1] is not None]
        baseline = [[*tr.key, *row[2:12], *out[12:]] for tr,row,refs,state,out,dims in fixed]
        adjusted = protect(baseline, [q[4] for q in fixed], [q[5] for q in fixed])
        safe = []
        for (tr,row,refs,state,out,dims), new in zip(fixed, adjusted):
            if out != new:
                point, yaw = world_pose(new[5:8], capture)
                state = point, yaw, np.asarray(new[8:10]), new[13]
            safe.append((tr,row,refs,state,new,dims))
        safe.extend(item for item in proposals if item[1] is None)
        return self.publish(safe, now, stamp, boxes, capture, ego)

    def publish(self, proposals, now, stamp, boxes, capture, ego):
        frames, links, assigned, seen = [], [], [], set()
        occupied = []
        # A direct observation has priority over a continuation under ambiguity.
        for tr, row, refs, state, output, size in sorted(
                proposals, key=lambda x:(x[1] is None, x[4][12], x[0].key)):
            if tr.key[0] in seen:
                continue
            if output[12]:
                contacts = [(p, s) for p, s in occupied if collides(output, size, p, s)]
                if contacts:
                    # A small conflict can reflect quantization of a projected
                    # footprint. Only repair one with a continuing image track
                    # and an independently identified neighbour.
                    prior, dims = contacts[0]
                    other = self.states[tuple(prior[:2])]
                    distinct = any(tr.seen(a, now) and self.separate.get((a,b),(0,0))[1] >= 2
                                   for a in refs for b in other.anchors)
                    seam = (tr.front_exit and tr.count >= 7 and now-tr.update <= .34)
                    distinct = distinct or any(
                        self.separate.get((a,b),(0,0))[1] >= 2
                        for a in tr.anchors for b in other.anchors)
                    if not (distinct or seam) or len(contacts) > 1:
                        continue
                    delta = separation(output, prior, size, dims)
                    if abs(delta[0]) > .12 or hypot(*delta) > min(.56, .017*hypot(*output[5:7])):
                        continue
                    output = translated(output, delta)
                    if any(collides(output, size, p, s) for p, s in occupied):
                        continue
                    state = (state[0] + rot(capture[2]) @ delta, *state[1:])
            if not output[12]:
                tr.edge = any(min(boxes[x]['box'][0],640-boxes[x]['box'][2]) < 8
                              for x in refs if boxes[x]['track_id'] == row[0])
                tr.front_exit = any(x[0] == 'front' and min(boxes[x]['box'][0],640-boxes[x]['box'][2]) < 8
                                    for x in refs if boxes[x]['track_id'] == row[0])
                for ref in refs:
                    if boxes[ref]['track_id'] == row[0]:
                        tr.anchors[ref] = now
                tr.source = tuple(row[:2])
                tr.strength = max((boxes[q]['score'] for q in refs),default=0.)
                tr.count += 1
                tr.measured = stamp
                tr.update = now
            tr.recent = tr.recent+1 if refs else 0
            if refs:
                tr.last_mask = now
            tr.xy, tr.heading, tr.vel, tr.status = state
            tr.time = now
            for ref in refs:
                _, count = tr.views.get(ref, (now, 0))
                tr.views[ref] = now, count+1
            tr.views = {q:v for q,v in tr.views.items() if now-v[0] < .52}
            tr.anchors = {q:t for q,t in tr.anchors.items() if now-t < .63}
            # The yaw-rate term in relative velocity must use the corrected
            # capture position, including displacement by neighbouring vehicles.
            position, _ = world_pose(output[5:8], capture)
            relative = ego.relative(position, output[8:10])
            output[10:12] = [round(float(v), 6) for v in relative[2:]]
            self.states[tr.key] = tr
            occupied.append((output, size))
            seen.add(tr.key[0])
            frames.append(output)
            links.append(row[:2] if row is not None else None)
            assigned.append(refs)
        self.previous = {tuple(r[:2]) for r in frames}
        return frames, links, assigned
