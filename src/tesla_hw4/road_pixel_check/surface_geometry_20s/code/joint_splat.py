"""Refine a narrow strip of published ground Gaussians against the physical rig fit.

The multi-camera solve in joint_geometry supplies an offline world-space target.
Only coherent, existing paint ridges move. A regularized displacement field keeps
local paint width and the original RGB, covariance, alpha and acquisition clock.
This is a sparse geometry update, not photometric retraining of the full model.
"""
import base64
import gzip
import json

import numpy as np

from clip import CACHE, DISPLAY_POSE, screen, source_clock
from right_sidewalk import AXES, CAMERAS, DEST
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

WORK = CACHE / 'joint_geometry'
SPLAT = np.dtype([('xyz', '<f4', 3), ('axes', '<f2', 6), ('rgba', 'u1', 4)])
PATCH = np.dtype([('i', '<u4'), ('mm', '<i2', 3)])
LIMIT = np.array([.12, .06])  # lateral and vertical metres, before mm rounding


def scene():
    raw = json.loads((DEST/'scene.js').read_text().split('=', 1)[1].strip().rstrip(';'))
    route = np.asarray(raw['route'])
    # At 18 Hz and 30 Hz these are common timestamps on the same trajectory.
    np.testing.assert_allclose(route[::3, :3], DISPLAY_POSE[::5], atol=2e-5)
    return np.frombuffer(gzip.decompress(base64.b64decode(raw['packed'])), dtype=SPLAT)


def samples(p):
    # A near-ground centre alone is insufficient. Reject any upright or
    # stretched non-road splats as well as low-opacity and non-neutral pixels.
    rgb = p['rgba'][:, :3]
    ok = (abs(p['xyz'][:, 2]) < .04) & (p['rgba'][:, 3] >= 130)
    ok &= (abs(p['axes'][:, 2]) < .012) & (abs(p['axes'][:, 5]) < .012)
    ids = np.flatnonzero(ok & (np.ptp(rgb, axis=1) <= 39))
    axes = p['axes'][ids].reshape(-1, 2, 3)[:, :, :2].astype(float) @ AXES.T
    sigma = np.sqrt((axes ** 2).sum(1))
    ids = ids[(sigma[:, 0] <= .20) & (sigma[:, 1] <= .55)]
    xy = p['xyz'][ids, :2] @ AXES.T
    order = xy[:, 1].argsort()
    ids = ids[order]
    luma = rgb[ids].astype(float) @ [.299, .587, .114]
    return ids, np.column_stack((xy[order], p['xyz'][ids, 2], luma))


def runs(valid):
    ids = np.flatnonzero(valid)
    for group in np.split(ids, 1 + np.flatnonzero(np.diff(ids) != 1)):
        if len(group) >= 3:
            yield group


def ridge(residual, y, luma, station):
    """Contrast against *both* flanks, then a robust bright centre estimate."""
    local = np.flatnonzero(abs(y - station) <= .95)
    r = residual[local, 0]
    left, right = local[r < -.48], local[r > .48]
    if min(len(left), len(right)) < 3:
        return None
    floor = max(149., 12. + max(np.median(luma[left]), np.median(luma[right])))
    sel = local[(abs(r) <= .43) & (luma[local] > floor)]
    if len(sel) < 5 or np.ptp(y[sel]) < .55:
        return None
    w = np.clip(luma[sel]-floor, 0., 45.)**1.5
    dx = residual[sel, 0]
    centre = np.average(dx, weights=w)
    for _ in range(4):
        robust = w / (1. + ((dx - centre) / .15)**2)
        centre = np.average(dx, weights=robust)
    tight = abs(dx - centre) < .22
    if tight.sum() < 4 or np.ptp(y[sel[tight]]) < .50:
        return None
    if w[tight].sum() < .68 * w.sum() or w[tight].sum() < 100.:
        return None
    centre = np.average(residual[sel[tight]], axis=0, weights=robust[tight])
    if abs(centre[0]) > .31 or abs(centre[1]) > .125:
        return None
    return centre, floor, sel[tight], robust[tight]


def smooth(residual, confidence):
    """IRLS on metre-spaced stations. Retain the source, penalize bending."""
    n = len(confidence)
    d1 = diags([-1., 1.], [0, 1], shape=(n-1, n))
    d2 = diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n))
    regularizer = .16 * diags(np.ones(n)) + .32 * (d1.T @ d1) + .65 * (d2.T @ d2)
    delta = np.zeros_like(residual)
    for _ in range(5):
        error = np.linalg.norm((residual + delta) / LIMIT, axis=1)
        weight = confidence / np.maximum(1., error)
        delta = spsolve((regularizer + diags(weight)).tocsc(), -weight[:, None] * residual)
        delta = np.clip(delta, -LIMIT, LIMIT)
    return delta


def fit(p, solid):
    """Return sparse GPU records and the same supported ridges before/after.

    Centre rows contain run id, station, target X Z, old X Z, new X Z.
    The held-out camera observations are never passed to this function.
    """
    ids, data = samples(p)
    patches, centres = [], []
    used = np.zeros(len(p), bool)
    for seg in np.unique(solid[:, 4]):
        a = solid[solid[:, 4] == seg]
        a = a[np.argsort(a[:, 0])]
        if len(a) < 3:
            continue
        if not np.allclose(np.diff(a[:, 0]), 1.):
            raise ValueError('Each supported segment must use contiguous 1 m stations')
        lo, hi = np.searchsorted(data[:, 1], [a[0, 0]-.001, a[-1, 0]+.001])
        band = data[lo:hi]
        near = abs(band[:, 0] - np.interp(band[:, 1], a[:, 0], a[:, 1])) < .86
        row_ids = ids[lo:hi][near]
        x, y, z, luma = band[near].T
        residual = np.c_[x - np.interp(y, a[:, 0], a[:, 1]), z - np.interp(y, a[:, 0], a[:, 2])]
        obs = [ridge(residual, y, luma, s) if c >= .35 else None for s, c in a[:, [0, 3]]]
        for group in runs([o is not None for o in obs]):
            station, tx, tz, conf, _ = a[group].T
            feature = np.asarray([obs[i][0] for i in group])
            floor = np.array([obs[i][1] for i in group])
            shift = smooth(feature, conf)
            keep = (y >= station[0]-.0001) & (y <= station[-1]+.0001) & ~used[row_ids]
            keep &= abs(residual[:, 0] - np.interp(y, station, feature[:, 0])) < .22
            keep &= luma > np.interp(y, station, floor)
            j = np.flatnonzero(keep)
            if len(j) == 0:
                continue
            delta = np.zeros((len(row_ids), 3))
            delta[j, :2] = np.interp(y[j], station, shift[:, 0])[:, None] * AXES[0]
            delta[j, 2] = np.interp(y[j], station, shift[:, 1])
            patch = np.zeros(len(j), dtype=PATCH)
            patch['i'], patch['mm'] = row_ids[j], np.rint(1000. * delta[j])
            patches.append(patch[np.any(patch['mm'] != 0, axis=1)])
            used[row_ids[j]] = True
            # Evaluate the real quantized XYZ changes, including zero motion of
            # any ridge members outside the accepted part of this segment.
            delta[j] = patch['mm'].astype(float) * .001
            d = np.c_[delta[:, :2] @ AXES[0], delta[:, 2]]
            displacement = np.array([np.average(d[obs[i][2]], axis=0, weights=obs[i][3])
                                     for i in group])
            old = np.c_[tx, tz] + feature
            centres.append(np.c_[np.full(len(group), len(centres)), station, tx, tz, old,
                                 old + displacement])
    result = np.concatenate(patches) if patches else np.empty(0, dtype=PATCH)
    result.sort(order='i')
    return result, np.vstack(centres) if centres else np.empty((0, 8))


def pack(count, patch):
    if patch.dtype != PATCH or PATCH.itemsize != 10:
        raise ValueError('Expected a uint32 scene index followed by signed XYZ mm')
    ids = patch['i']
    if len(ids) and (ids[-1] >= count or (ids[1:] <= ids[:-1]).any()):
        raise ValueError('Scene indices must be unique, sorted and in range')
    return dict(count=count, n=len(ids), stride=10, packed=base64.b64encode(patch).decode('ascii'))


def polyline_distance(uv, polyline, depth):
    """Distances to finite visible segments, no infinite end tangents."""
    valid = (depth[:-1] > 1.) & (depth[1:] > 1.)
    if not np.any(valid):
        return np.full(len(uv), np.inf)
    d = np.diff(polyline, axis=0)[valid]
    r = uv[:, None] - polyline[:-1][None, valid]
    t = np.sum(r*d, axis=-1) / np.maximum(1e-9, np.sum(d*d, axis=-1))
    return np.linalg.norm(r - np.clip(t, 0., 1.)[:, :, None]*d, axis=-1).min(1)


def held_out(centres, obs):
    """Paired image residuals on the same observed paint, 640x416 source pixels.

    Assign a run using only the original, uncorrected flat-plane intersection.
    Use raw 2D distances afterwards. No exclusion based on the final residual.
    """
    from clip import intersect
    rows = []
    eligible = []
    for run in np.unique(centres[:, 0]):
        group = centres[centres[:, 0] == run]
        lines = [np.c_[group[:, [c, 1]] @ AXES, group[:, c+1]] for c in (4, 6)]
        eligible.append((group, lines))
    with source_clock(True):
        for k, ci in np.unique(obs[:, :2].astype(int), axis=0):
            uv = obs[(obs[:, 0] == k) & (obs[:, 1] == ci), 2:4]
            camera = CAMERAS[ci]
            x, y = (intersect(k, camera, uv)[:, :2] @ AXES.T).T
            for group, pair in eligible:
                mask = (y >= group[0, 1]) & (y <= group[-1, 1])
                mask &= abs(x - np.interp(y, group[:, 1], group[:, 4])) < 1.25
                if not mask.any():
                    continue
                dist = [polyline_distance(uv[mask], *screen(k, camera, line)) for line in pair]
                a = np.column_stack((np.full(mask.sum(), k), np.full(mask.sum(), ci),
                                     y[mask], *dist))
                rows.append(a[np.isfinite(a).all(1)])
    return np.vstack(rows) if rows else np.empty((0, 5))


def report(total, solid, patch, centres, validation, obs):
    stats = dict(scene_count=total, moved=len(patch), target_knots=len(solid),
                 supported_knots=len(centres), holdout_rows=len(obs), paired_px={})
    if len(centres):
        stats['support_metres'] = len(centres) - len(np.unique(centres[:, 0]))
        stats['median_abs_xz_m'] = {
            key: np.round(np.median(abs(centres[:, j:j+2]-centres[:, 2:4]), axis=0), 4).tolist()
            for key, j in [('before', 4), ('after', 6)]}
    for ci, name in enumerate(CAMERAS):
        v = validation[validation[:, 1] == ci]
        if len(v):
            stats['paired_px'][name] = dict(
                samples=len(v), frames=len(np.unique(v[:, 0])),
                median=np.round(np.median(v[:, 3:], axis=0), 3).tolist(),
                p90=np.round(np.percentile(v[:, 3:], 90, axis=0), 3).tolist(),
                improved=round(float((v[:, 4] < v[:, 3]).mean()), 3))
    return stats


def main():
    with np.load(WORK/'curves.npz') as source:
        solid = source['solid']
        obs = source['solid_holdout']
    p = scene()
    patch, centres = fit(p, solid)
    validation = held_out(centres, obs)
    stats = report(len(p), solid, patch, centres, validation, obs)
    js = 'window.jointSplat=' + json.dumps(pack(len(p), patch), separators=(',', ':')) + ';\n'
    (WORK/'joint_splat.js').write_text(js, encoding='ascii')
    np.savez_compressed(WORK/'joint_splat.npz', centres=centres, validation=validation)
    (WORK/'joint_splat.json').write_text(json.dumps(stats, indent=2), encoding='ascii')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
