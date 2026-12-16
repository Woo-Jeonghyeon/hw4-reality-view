"""Cross-camera paint agreement, with exposure poses and sign convention from clip.

No re-rendered pixels. Physical baseline rays define common longitudinal station
IDs once. Keep those same source pixels and IDs for every tested calibration.
The result measures transverse disagreement, not absolute surveyed accuracy.
"""
import json
import pickle
import sys
from pathlib import Path

from clip import CACHE, MODELS, SEQ, exposure_poses, np, rotations
from refit_hw4_public import ground

DEST = CACHE / 'pillar_symmetry'
POSE = exposure_poses()
ROT = rotations(POSE[:, 2])
AXES = np.load(CACHE / 'lane_study' / 'levelled.npz')['axes']


def raw_samples():
    """Read source-image centres. Discard previously remapped XYZ data."""
    yellow = [[], []]
    for k, camera, colour, uv, *_ in pickle.loads(
            (CACHE / 'lane_study' / 'source_strips.pkl').read_bytes()):
        if colour != 'yellow' or camera not in ('front', 'left_pillar') or len(uv) < 4:
            continue
        xy = ground(MODELS[camera], uv)
        dx, dy = np.ptp(xy, axis=0)
        # Reject short flecks and transverse paint. The left pillar often
        # sees the far yellow line beyond the median, not the nearest line.
        if not (.5 <= dy and dx < .3 * dy and -8 < np.median(xy[:, 0]) < -.6):
            continue
        yellow[int(camera == 'left_pillar')].append(np.c_[np.full(len(uv), k), uv])
    solid = np.load(CACHE / 'joint_geometry' / 'curves.npz')['solid_holdout']
    assert np.all(solid[:, 0] % 3 == 1)
    return {
        'left_yellow': ('left_pillar', [np.vstack(a) for a in yellow]),
        'right_solid': ('right_pillar', [solid[solid[:, 1] == i][:, [0, 2, 3]] for i in (0, 1)]),
    }


def project_raw(m, rows):
    k = rows[:, 0].astype(int)
    xy = ground(m, rows[:, 1:3])
    world = np.einsum('nij,nj->ni', ROT[k], xy) + POSE[k, :2]
    road = world @ AXES.T
    if not np.all(np.isfinite(road)):
        raise ValueError('Candidate projects an observed paint ray outside ground support')
    return road


def summarize(a):
    return {'median_abs_m': float(np.median(abs(a))),
            'p90_abs_m': float(np.percentile(abs(a), 90)),
            'median_signed_m': float(np.median(a))}


def clusters(points, ids, frames, separate):
    """One vote per exposure in each 1m road station, then one per camera."""
    groups = [ids]
    if separate and len(ids):
        x = points[0, :, 0]
        ordered = ids[np.argsort(x[ids])]
        groups = np.split(ordered, np.flatnonzero(np.diff(x[ordered]) > .65) + 1)
    result = []
    for group in groups:
        ticks = np.unique(frames[group])
        if len(ticks) < 2:
            continue
        per_frame = np.array([np.median(points[:, group[frames[group] == k], :], axis=1)
                              for k in ticks])
        result.append((np.median(per_frame, axis=0), group, ticks))
    return result


def evaluate(name, cam, rows, candidate):
    tracks = []
    for camera, uv in zip(('front', cam), rows):
        q = np.stack([project_raw(rig[camera], uv) for rig in (MODELS, candidate)])
        tracks.append((q, np.floor(q[0, :, 1]).astype(int), uv[:, 0].astype(int)))
    stations = sorted(set(tracks[0][1]) & set(tracks[1][1]))
    selected = []
    inputs = [[], []]
    for i in stations:
        yellow = name == 'left_yellow'
        a, b = [clusters(p, np.flatnonzero(y == i), t, yellow) for p, y, t in tracks]
        # White input is already independently classified as the outer
        # continuous stripe. Yellow has two possible sides of the median.
        pairs = [(f, s) for f in a for s in b if not yellow or abs(f[0][0, 0]-s[0][0, 0]) < 1.]
        if len(pairs) != 1:
            continue
        front, side = pairs[0]
        diff = front[0] - side[0]
        selected.append([i, *diff[:, 0], *diff[:, 1], np.median(side[2])])
        for m, cluster in enumerate(pairs[0]):
            inputs[m].append(np.c_[np.full(len(cluster[1]), i), rows[m][cluster[1]]])
    if not selected:
        raise ValueError('No matched stations for ' + name)
    table = np.asarray(selected)
    front, side = [np.vstack(x) for x in inputs]
    np.savez_compressed(DEST / (name + '_pairs.npz'), front=front, pillar=side,
                        result=table, source_seq=SEQ)
    split = []
    for start in range(0, 600, 120):
        v = table[(table[:, -1] >= start) & (table[:, -1] < start+120)]
        if len(v):
            split.append(dict(start_s=start / 30, n=len(v), median_abs_m=np.median(abs(v[:, 1:3]), axis=0).tolist()))
    return dict(stations=len(table), front_samples=len(front), pillar_samples=len(side),
                front_frames=len(np.unique(front[:, 1])), pillar_frames=len(np.unique(side[:, 1])),
                before=summarize(table[:, 1]), after=summarize(table[:, 2]),
                pillar_longitudinal_change_median_abs_m=float(np.median(abs(table[:, 4]-table[:, 3]))),
                by_pillar_time=split)


def pixel_checks(candidate):
    """Alternative check in side sensor pixels. White records may include dashes."""
    from clip import project
    from markings import normal_dist
    records = pickle.loads((CACHE / 'markings.pkl').read_bytes())
    groups = {}
    for r in records:
        k, j, cam = r['k'], r['j'], r['cam']
        key = cam + '_' + r['kind']
        group = groups.setdefault(key, dict(source_count=0, error=[]))
        group['source_count'] += 1
        errs = []
        for m in (MODELS, candidate):
            front = ground(m['front'], r['seg'])
            xyz = (front @ ROT[j].T + POSE[j, :2] - POSE[k, :2]) @ ROT[k]
            uv, z = project(m[cam], np.c_[xyz, np.zeros(len(xyz))])
            ok = (z > 1) & (uv[:, 0] > -30) & (uv[:, 0] < 670)
            errs.append(normal_dist(uv[ok], r['xs'], r['ys'], r['ny']))
        vals = np.stack(errs, axis=1)
        valid = np.isfinite(vals).all(axis=1)
        if valid.sum() >= 4:
            group['error'].append(np.median(np.abs(vals[valid]), axis=0))
    result = {}
    for key, g in groups.items():
        if not g['error']:
            continue
        p = np.array(g['error'])
        result[key] = dict(total=g['source_count'], matched_segments=len(p),
                           median_abs_px=np.median(p, axis=0).tolist(),
                           p90_abs_px=np.percentile(p, 90, axis=0).tolist())
    return result


def main(path):
    candidate = {k: np.asarray(v, dtype=float) for k, v in MODELS.items()}
    models = json.loads(Path(path).read_text(encoding='utf-8-sig'))['models']
    for cam in ('left_pillar', 'right_pillar'):
        if cam not in models:
            raise ValueError('Missing ' + cam)
    candidate.update({k: np.asarray(v, dtype=float) for k, v in models.items()})
    DEST.mkdir(parents=True, exist_ok=True)
    report = dict(model=str(path), scheme='Frozen baseline samples in 1m longitudinal bins. '
        'Lateral difference front minus pillar per station. Two or more captures per camera. '
        'Left yellow requires a single unambiguous match within 1m on the reference rig. '
        'Right solid uses stored held-out white observations. Plane z=0. '
        'These are within-clip consistency metrics, not independent ground truth.')
    for key, (cam, pair) in raw_samples().items():
        report[key] = evaluate(key, cam, pair, candidate)
        print(key, report[key], flush=True)
    report['pixel_checks'] = pixel_checks(candidate)
    print('Side camera residuals', report['pixel_checks'], flush=True)
    (DEST / 'lane_agreement.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1])
