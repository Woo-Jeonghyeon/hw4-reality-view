"""Independent multi-view stationary-body hypothesis, for offline review.

Each mask edge defines a tangent ray to a horizontal oriented rectangle. For a
fixed yaw the support of the rectangle in the ray-normal direction is known.
Solve just the world XY translation, then compare the competing axes. Clock
and camera calibration, road surface and locked body dimensions stay fixed.
A fit never claims legal parking or resolves the 180 degree heading ambiguity.
"""
from dataclasses import dataclass

import numpy as np

from hw4_vehicle_motion import rot, world_pose
from refit_hw4_public import rays


@dataclass(frozen=True)
class Solution:
    point: np.ndarray
    axis: float
    loss: float
    sweep: float
    z: float
    height: float
    ratio: float
    transverse: float
    width: float
    confidence: float


def batch_samples(model, requests, ego, tick):
    """Cast four edge rays per full silhouette in one batch for this camera."""
    keys, pixels, poses, sizes = [], [], [], []
    for key, (l, t, r, b), pose in requests:
        if min(l, t, 640 - r, 416 - b) < 3 or r - l < 15 or b - t < 9:
            continue
        keys.append(key)
        poses.append(pose)
        sizes.append((r - l, b - t))
        pixels.extend(((l, (t + b) / 2), (r, (t + b) / 2), ((l + r) / 2, t), ((l + r) / 2, b)))
    if not keys:
        return
    d = rays(model, np.asarray(pixels)).reshape(len(keys), 4, 3)
    angles = np.arctan2(d[:, :2, 0], d[:, :2, 1]) + ego[2]
    slopes = d[:, 2:, 2] / np.linalg.norm(d[:, 2:, :2], axis=-1)
    eye = ego[:2] + rot(ego[2]) @ model[6:8]
    for key, pose, az, el, extent in zip(keys, poses, angles, slopes, sizes):
        center, yaw = world_pose(pose, ego)
        yield key, [tick, *center, yaw, *eye, *az, *el, model[4], *extent]


def sample(model, box, ego, pose, tick):
    result = next(batch_samples(model, [(0, box, pose)], ego, tick), None)
    return None if result is None else result[1]


def support(angles, yaw, size):
    """Half-width at each silhouette edge, with a small corner allowance."""
    t = angles-yaw
    return .469*(size[0]*abs(np.cos(t))+size[1]*abs(np.sin(t)))


def setup(data):
    eye = data[:,4:6]
    angles = np.unwrap(data[:,6:8],axis=1)
    mid = angles.mean(1)
    n = np.column_stack((np.cos(mid),-np.sin(mid)))
    d = np.sum(eye*n,axis=1)
    u = angles.ravel()
    edge = np.column_stack((np.cos(u),-np.sin(u)))
    return eye, angles, mid, n, d, edge


def residual(data, point, axis, size):
    eye, angles, mid, n, d, edge = setup(data)
    h = support(angles, axis, size)
    h[:,1] *= -1.
    vec = point-eye
    diff = np.sum(edge.reshape(-1,2,2)*vec[:,None,:], axis=2)-h
    # Both edges must face the camera. A line fit alone permits negative range.
    depth = np.sum(vec*np.column_stack((np.sin(mid),np.cos(mid))),axis=1)
    width = depth*(angles[:,1]-angles[:,0])
    transverse = np.abs(diff.mean(1))
    extent = abs(diff[:,1]-diff[:,0])
    return depth, width, transverse, extent


def solve(data, size):
    if len(data)<5:
        return None
    eye, angles, mid, n, d, edge = setup(data)
    # A stationary camera or straight approach does not triangulate range.
    sweep = np.ptp(np.unwrap(mid))
    if sweep < np.deg2rad(5.) or np.linalg.norm(np.ptp(eye,axis=0)) < 2.:
        return None
    seed = np.linalg.lstsq(n,d,rcond=None)[0]
    diameter = np.linalg.norm(seed-eye,axis=1)*(angles[:,1]-angles[:,0])
    if np.min(diameter) <= 0.:
        return None
    # Sweep the vehicle axis modulo pi. Resolve only the half-plane nearest
    # the observed direction. Aspect alone cannot tell grille from tailgate.
    yaw = data[0,3]+np.arange(-45,45)*np.pi/90.
    h = support(angles.ravel()[:,None], yaw, size)
    h[1::2] *= -1.
    target = np.sum(edge*np.repeat(eye,2,axis=0),axis=1)[:,None]+h
    norm = 1./(.14+.045*diameter)
    weights = np.repeat(norm,2)[:,None]
    weighted = edge*weights
    normal = weighted.T@weighted
    if np.linalg.cond(normal) > 1e6:
        return None
    xy = np.linalg.solve(normal,weighted.T@(weights*target))
    err = (edge@xy-target).reshape(-1,2,len(yaw))
    loss = np.mean((np.abs(err.mean(1))+.34*abs(err[:,0]-err[:,1]))*norm[:,None],axis=0)
    best = loss.argmin()
    point = xy[:,best]
    axis = yaw[best]
    other = abs(np.sin(yaw-axis)) > .5
    confidence = float(loss[other].min()-loss[best])
    depth, width, lateral, extent = residual(data,point,axis,size)
    if np.min(depth)<1.:
        return None
    near = depth-.5*(size[0]*abs(np.sin(mid-axis))+size[1]*abs(np.cos(mid-axis)))
    height = (data[:,8]-data[:,9])*near/size[2]
    z = data[:,10]+data[:,9]*near
    ratio = depth/np.maximum(1.,np.linalg.norm(data[:,1:3]-eye,axis=1))
    return Solution(point,float(axis),float(loss[best]),float(np.degrees(sweep)),
                    *map(float, map(np.median, (z,height,ratio,lateral,extent))),confidence)


def observations(db, poses, models):
    from collections import defaultdict
    rows = defaultdict(list)
    by_camera = defaultdict(list)
    for k, frame in enumerate(db['images']):
        seen = {r[0]: r for r in db['frames'][k] if not r[12]}
        for c, objects in frame.items():
            for item in objects:
                r = seen.get(item['track_id'])
                if r is None or item['score'] < .34:
                    continue
                a = sample(models[c], item['box'], poses[k], r[5:8], k)
                if a is not None:
                    rows[tuple(r[:2])].append(a)
                    by_camera[tuple(r[:2])].append(c)
    return {key:(np.array(a),np.asarray(by_camera[key])) for key,a in rows.items()}


def consistent(a):
    return (a is not None and a.sweep >= 14 and a.loss <= 1.24
            and abs(a.z) <= .68 and .82 < a.height < 1.32
            and .78 < a.ratio < 1.29 and a.transverse < .27 and a.width < .47)


def candidate(samples, cameras, size):
    """Use three frames in four for fitting, split by time, never by lens."""
    ticks = np.unique(samples[:,0])
    if len(ticks) < 16:
        return None
    keep = ~np.isin(samples[:,0],ticks[2::4])
    train = samples[keep]
    sol = solve(train, size)
    if not consistent(sol):
        return None
    depth, width, side, extent = residual(train, sol.point, sol.axis, size)
    if (np.percentile(side/width, 85) > .125 or np.median(extent/width) > .125
            or np.percentile(side/width, 98) > .27):
        return None
    # A near object with a wide baseline has independent visibility from
    # several mounts. A narrower sweep needs neighbouring support below.
    multi = (sol.sweep >= 65 and sol.confidence > .32
             and sum(n >= 4 for n in np.unique(cameras[keep], return_counts=True)[1]) >= 2)
    return sol, multi, samples[~keep]


def neighbors(a, b):
    """Require distinct, side-by-side footprints with compatible long axes."""
    x, y = a.point-b.point
    if abs(np.sin(a.axis-b.axis)) > .40:
        return False
    across, along = np.abs(np.array([x,y]) @ rot(a.axis))
    return 1.9 <= across < 10. and along < min(3., .68*across+.6)


def fit_stationary(db, poses, models):
    data = observations(db, poses, models)
    usable = {}
    for key, (samples, cams) in data.items():
        body = db['bodies'][f'{key[0]}/{key[1]}']
        if body['cls'] != 2:
            continue
        x = candidate(samples, cams, body['size'])
        if x is not None:
            usable[key] = x
    fits = {}
    for key, (sol, multi, held) in usable.items():
        neighbors_found = sum(k != key and neighbors(sol, s[0]) for k,s in usable.items())
        if not multi and not neighbors_found:
            continue
        # Keep the same front/back branch as the first heading when it is
        # unambiguous. On a perpendicular row the road-facing branch is a
        # display convention, not a measured direction.
        first = data[key][0][0]
        axis = sol.axis
        if abs(np.cos(first[3]-axis)) < .45:
            if (first[4:6]-sol.point)@rot(axis)[:,1] < 0:
                axis += np.pi
        fits[key] = dict(center=sol.point.tolist(), axis=float(axis),
                         support='multiview' if multi else 'row',
                         held=sorted(set(map(int,held[:,0]))),
                         sweep=round(sol.sweep, 2), neighbors=int(neighbors_found))
    return fits


def adjust(db, fits, egos):
    """Generate a separate comparison, keeping the exact same visible IDs."""
    from hw4_vehicle_motion import local_pose
    output = []
    for k, group in enumerate(db['frames']):
        e = egos[k]
        delay = max(0., k/db['fps']-(e.seq-db['seq'][0])/36.)
        rows = []
        for original in group:
            r = list(original)
            fit = fits.get(tuple(r[:2]))
            if fit:
                xy = np.asarray(fit['center'])
                velocity = np.zeros(2)
                r[2:5] = local_pose(xy,fit['axis'],e.pose(delay))
                r[5:8] = local_pose(xy,fit['axis'],e.pose())
                r[8:10] = velocity
                r[10:12] = e.relative(xy,velocity)[2:]
                r[13] = 'stopped'
            rows.append(r)
        output.append(rows)
    return output


def assessment(db, poses, models, fits):
    """Select using the non-reserved ticks. Report reserved points separately.

    Reserved frames are only held out of this additional static fit. The
    upstream segmentation and identity assignment process every frame.
    """
    from hw4_frame_tracking import box_points, project
    from hw4_vehicle_motion import local_pose
    scores = {k:[[],[]] for k in fits}
    for k, objects in enumerate(db['images']):
        frame = {r[0]:r for r in db['frames'][k] if not r[12]}
        for c, detections in objects.items():
            for d in detections:
                row = frame.get(d['track_id'])
                if row is None or d['score'] < .34:
                    continue
                key = tuple(row[:2])
                if key not in fits:
                    continue
                l,t,r,b = d['box']
                if min(l, t, 640-r, 416-b) < 3 or r-l < 15 or b-t < 9:
                    continue
                fit = fits[key]
                target = np.array([.5*(l+r), b])
                size = db['bodies'][f'{key[0]}/{key[1]}']['size']
                candidate_pose = local_pose(np.array(fit['center']), fit['axis'], poses[k])
                values = []
                for pose in (row[5:8], candidate_pose):
                    box = box_points(np.array(pose[:2]), rot(pose[2]).T, *size)
                    uv,z = project(models[c],box)
                    if z.min() <= .3:
                        break
                    foot = np.array([.5*(uv[:,0].min()+uv[:,0].max()),uv[:,1].max()])
                    values.append(float(np.linalg.norm(foot-target)))
                if len(values)==2:
                    scores[key][int(k in fit['held'])].append(values)
    return scores


def separate(center, constraints, distance=.6):
    """One bounded translation for the whole trajectory, never a per-frame push."""
    offset = np.zeros(2)
    for _ in range(12):
        worst = 0.
        for d, axes, radius in constraints:
            projected = d + offset @ axes
            slack = radius-abs(projected)
            i = np.argmin(slack)
            if slack[i] > worst:
                worst = slack[i]
                axis = axes[:,i] * (1 if projected[i]>=0 else -1)
        if worst <= 0.:
            return np.asarray(center) + offset
        offset += (worst+.01)*axis
        if np.linalg.norm(offset) > distance:
            return None
    return None


def clearance(db, egos, fits):
    """Check each candidate against measured and predicted neighbours.

    Resolve candidates in order of best parallax. An earlier solution sees
    the untouched neighbours, a later one must also clear accepted solutions.
    """
    from math import hypot
    sizes = {tuple(map(int,k.split('/'))): np.array(v['size'][:2])
             for k,v in db['bodies'].items()}
    accepted = {}
    for key in sorted(fits, key=lambda k: -fits[k]['sweep']):
        sol = fits[key]
        constraints = []
        for k,frame in enumerate(db['frames']):
            if not any(tuple(r[:2]) == key for r in frame):
                continue
            e = egos[k]
            delay = max(0.,k/db['fps']-(e.seq-db['seq'][0])/36.)
            pose = e.pose(delay)
            for r in frame:
                other = tuple(r[:2])
                if other==key:
                    continue
                fit = accepted.get(other)
                if fit is not None:
                    center, axis = np.array(fit['center']), fit['axis']
                else:
                    center, axis = world_pose(r[2:5],pose)
                delta = sol['center']-center
                if hypot(*delta) > .5*(hypot(*sizes[key])+hypot(*sizes[other]))+.7:
                    continue
                a,b = rot(sol['axis']),rot(axis)
                axes = np.column_stack((a,b))
                radius = .41*(sizes[key] @ abs(a.T@axes)+sizes[other] @ abs(b.T@axes))
                constraints.append((delta@axes,axes,radius))
        position = separate(sol['center'],constraints)
        if position is not None:
            accepted[key] = {**sol, 'center':position.tolist()}
    return accepted


def choose(db, egos, models):
    poses = [e.pose() for e in egos]
    candidates = fit_stationary(db, poses, models)
    scores = assessment(db, poses, models, candidates)
    def useful(train):
        if len(train) < 12:
            return False
        old, new = np.mean(train,axis=0)
        return new < .93*old

    selected = {k:v for k,v in candidates.items() if useful(scores[k][0])}
    while selected:
        chosen = clearance(db,egos,selected)
        final = assessment(db, poses, models, chosen)
        valid = {k for k in chosen if useful(final[k][0])}
        if valid == selected.keys():
            hold = [x for k in chosen for x in final[k][1]]
            return chosen, scores, hold
        selected = {k:v for k,v in selected.items() if k in valid}
    return {}, scores, []


def review_layer(db, egos, models, surfaces=None):
    """Keep this offline alternative separate from the immutable forward rows."""
    from hw4_vehicle_appearance import surface_projection
    fits, scores, hold = choose(db, egos, models)
    adjusted = adjust(db, fits, egos)
    by_lens = {(float(m[0]),float(m[5])):m for m in models.values()}
    layer = []
    for k, frame in enumerate(adjusted):
        edits = []
        for j, r in enumerate(frame):
            key = tuple(r[:2])
            if key not in fits:
                continue
            # A changed pose also needs a new UV projection. The pixels
            # themselves come from this exact exposure in the base layer.
            patch = surfaces[k][j] if surfaces is not None else None
            proj = None
            if patch:
                model = by_lens[tuple(patch['lens'])]
                l,t,w,h = patch['rect']
                body = db['bodies'][f'{r[0]}/{r[1]}']
                proj = surface_projection(np.array([l,t,l+w,t+h]),model,
                                          np.array(r[5:7]),rot(r[7]).T,body['size'])
            edits.append([j,*key,*[round(float(a),6) for a in (*r[2:8],*r[10:12])],proj])
        layer.append(edits)
    summary = dict(candidates=len(scores), accepted=len(fits), reserved=len(hold),
                   p50_p95_px=np.percentile(hold,[50,95],axis=0).round(3).tolist() if hold else [])
    return dict(frames=layer, summary=summary,
                tracks={f'{i}/{s}':v for (i,s),v in fits.items()})
