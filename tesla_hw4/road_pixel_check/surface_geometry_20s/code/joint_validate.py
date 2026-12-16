"""Paired held-out reprojection checks of the 3D and planar roadside curves.

This evaluator never fits the knots. It uses common, finite station intervals
and distorted physical image pixels at the actual source exposure times.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from clip import CACHE, SEQ, source_clock, screen
from right_sidewalk import AXES

WORK = CACHE / 'joint_geometry'
CAMS = ('front', 'right_pillar')
FEATURES = ('solid', 'curb')


def intervals(knots):
    """Index valid one-metre spans without bridging missing or split knots."""
    result = {}
    for a, b in zip(knots, knots[1:]):
        if a[4] == b[4] and np.isclose(b[0]-a[0], 1):
            result[int(a[0])] = np.stack((a, b))
    return result


def common_spans(flat, joint):
    parts = [intervals(knots) for knots in (flat, joint)]
    starts = np.array(sorted(set(parts[0]) & set(parts[1])), int)
    if not starts.size:
        raise ValueError('No shared curve supports')
    runs = np.cumsum(np.r_[True, np.diff(starts) > 1])
    worlds = []
    for part in parts:
        q = np.stack([part[y] for y in starts])
        xy = q[:, :, [1, 0]] @ AXES
        xyz = np.concatenate((xy, q[:, :, 2:3]), axis=2)
        worlds.append(np.concatenate((xyz, xyz.mean(1, keepdims=True)), axis=1))
    return starts, runs, worlds


def closest_arc(pixels, abm):
    """Signed normal residual, chosen span, foot point and end clipping code.

    The calibrated division camera maps image offsets (x, y) back to a
    direction proportional to (x, y, f - k*(x*x + y*y)/f). The plane through
    lens and 3D line therefore cuts a circle or a line in the raw image.
    Each visible metre subtends a minor arc. Fit it to its projected two
    endpoints and 3D midpoint, then take the nearest point of the finite arc.
    No chord linearization is needed. A sag below 1e-8 pixel is treated as
    straight for numerical stability. Positive residual is left of the tangent
    in image-coordinate order, oriented by increasing station.
    """
    a, b, m = abm.transpose(1, 0, 2)
    center = .5*(a+b)
    h = .5*np.linalg.norm(b-a, axis=1)
    if np.any(h < 1.e-9):
        raise ValueError('Zero-length projected segment')
    e = (b-a) / (2*h[:, None])
    n = np.c_[-e[:, 1], e[:, 0]]
    sag = np.sum((m-center)*n, axis=1)
    curved = abs(sag) > 1.e-8
    # Local circle centre is (0,c) in the orthonormal chord frame.
    c = np.zeros_like(sag)
    np.divide(np.sum((m-center)**2, axis=1)-h*h, 2*sag, out=c, where=curved)
    if np.any(curved & (c*sag > 0)):
        raise ValueError('Invalid arc, split segments wider than a semicircle')
    delta = pixels[:, None, :]-center
    x = np.einsum('ijk,jk->ij', delta, e)
    y = np.einsum('ijk,jk->ij', delta, n)
    r = np.hypot(x, y-c)
    radius = np.hypot(h, c)
    qx = np.where(curved, x*radius/np.maximum(r, 1e-20), x)
    # Rationalized form of r-radius, to retain precision for large circles.
    radial = (x*x + y*y - 2*y*c - h*h) / (r+radius)
    signed = np.where(curved, -np.sign(c)*radial, y)
    end = (abs(qx) >= h) | (curved & ((y-c)*c >= 0))
    endpoint_delta = np.hypot(abs(x)-h, y)
    signed = np.where(end, np.copysign(endpoint_delta, y), signed)
    ids = np.arange(len(x))
    seg = np.argmin(abs(signed), axis=1)
    select = (ids, seg)
    side = np.where(end[select], np.where(x[select] < 0, -1, 1), 0)
    foot_x = np.where(end[select], side*h[seg], qx[select])
    # Stable equivalent of c + radius*(y-c)/r.
    foot_y = np.where(end[select] | ~curved[seg], 0.,
                      (foot_x**2-h[seg]**2) /
                      np.where(curved[seg], c[seg] + np.copysign(
                          np.sqrt(np.maximum(0., radius[seg]**2-foot_x**2)), c[seg]), 1.))
    foot = center[seg]+foot_x[:, None]*e[seg]+foot_y[:, None]*n[seg]
    return signed[select], seg, foot, side


def frame_residuals(k, cam, uv, geometry):
    starts, runs, worlds = geometry
    projected = []
    visible = np.ones(len(starts), bool)
    for curves in worlds:
        q, depth = screen(k, cam, curves.reshape(-1, 3))
        q = q.reshape(-1, 3, 2)
        # Restrict to jointly forward spans. The actual closest foot must
        # also be in view. Avoid any threshold on the error being measured.
        visible &= (depth.reshape(-1, 3) > .1).all(1)
        visible &= np.linalg.norm(q[:, 0]-q[:, 1], axis=1) > 1.e-8
        projected.append(q)
    if not np.any(visible):
        return np.empty((0, 6))
    y, run = starts[visible], runs[visible]
    first = np.r_[True, np.diff(y) > 1]
    last = np.r_[np.diff(y) > 1, True]
    residuals, indices = [], []
    pair = np.ones(len(uv), bool)
    for q in projected:
        err, index, pos, side = closest_arc(uv, q[visible])
        internal = ~(((side < 0) & first[index]) | ((side > 0) & last[index]))
        pair &= internal & (pos >= 0.).all(1) & (pos < [640., 416.]).all(1)
        residuals.append(err)
        indices.append(index)
    i, j = indices
    pair &= run[i] == run[j]
    return np.column_stack([np.full(len(uv), k), run[i], y[i], y[j],
                            *residuals])[pair]


def quantiles(vals):
    a = np.asarray(vals)
    return dict(n=int(a.size),
                median_px=round(float(np.median(a)), 6) if a.size else None,
                p90_px=round(float(np.percentile(a, 90)), 6) if a.size else None)


def compare(pair):
    e0, e1 = abs(pair).T
    return dict(flat=quantiles(e0), joint=quantiles(e1),
                joint_lower_fraction=round(float(np.mean(e1 < e0)), 6)
                if len(pair) else None)


def jitter_samples(rows):
    """Compare changes at the same metre repeatedly seen in a single camera."""
    same = rows[rows[:, 2] == rows[:, 3]]
    groups = {}
    for k, run, y, _, flat, joint in same:
        groups.setdefault((k, run, y), []).append((flat, joint))
    center = {key: np.median(values, axis=0) for key, values in groups.items()}
    diffs = [now-center[(k-3, run, y)] for (k, run, y), now in center.items()
             if (k-3, run, y) in center]
    return np.asarray(diffs).reshape(-1, 2)


def time_windows(rows):
    """Two-second windows, counting each paired observation exactly once."""
    bins = []
    for start in range(0, len(SEQ), 60):
        stop = min(len(SEQ), start+60)
        r = rows[(rows[:, 0] >= start) & (rows[:, 0] < stop)]
        bins.append(dict(start_s=start/30., stop_s=stop/30.,
                         frames=len(np.unique(r[:, 0])), residual=compare(r[:, 4:6])))
    return bins


def evaluate_camera(raw, ci, geom):
    obs = raw[raw[:, 1] == ci]
    if not (obs[:, 0].astype(int) % 3 == 1).all():
        raise ValueError('Unexpected training frame in holdout')
    frames = np.unique(obs[:, 0]).astype(int)
    chunks = [frame_residuals(k, CAMS[ci], obs[obs[:, 0] == k, 2:4], geom)
              for k in frames]
    rows = np.vstack(chunks) if chunks else np.empty((0, 6))
    frame_err = [np.median(abs(z[:, 4:6]), axis=0) for z in chunks if len(z)]
    jitter = jitter_samples(rows)
    report = dict(raw_observations=len(obs), raw_frames=len(frames),
                  paired_observations=len(rows), paired_frames=len(frame_err),
                  residual=compare(rows[:, 4:6]),
                  per_frame_median=compare(np.asarray(frame_err).reshape(-1, 2)),
                  temporal_change=compare(jitter), time_windows=time_windows(rows))
    return report, rows[:, 4:6], jitter


def evaluate(path=WORK/'curves.npz'):
    docs = {
        'input_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'resolution': [640, 416],
        'split': 'k % 3 == 1, identical detector pixels for both fits',
        'support': ('Common uninterrupted one-metre intervals in both fits. '
                    'Closest physical projection must be inside each camera, '
                    'on the same shared run, not clamped to an outer endpoint. '
                    'Every qualifying pixel receives equal weight.'),
        'residual': 'Euclidean distance from held-out raw pixel to its closest finite projected arc, pixels.',
        'per_frame_median': 'Distribution of paired-exposure median absolute pixel errors.',
        'time_windows': 'Per-camera residuals by display time, in half-open two-second windows.',
        'temporal_change': ('Absolute change in median signed image-normal residual, same camera '
                            'and metre span in both fits, across adjacent withheld samples '
                            '(k to k+3, nominally 100 ms). This is not a playback FPS measure.'),
        'limits': ('Detector agreement, not surveyed ground truth. Holds out exposures '
                   'on the same drive only. No measurement for unseen intervals.'),
    }
    with np.load(path) as data, source_clock(True):
        for feature in FEATURES:
            geom = common_spans(data[feature+'_flat'], data[feature])
            raw = data[feature+'_holdout']
            docs[feature] = {'common_metres': len(geom[0])}
            errors, jitter = [], []
            for ci, cam in enumerate(CAMS):
                report, r, j = evaluate_camera(raw, ci, geom)
                docs[feature][cam] = report
                errors.append(r)
                jitter.append(j)
            docs[feature]['combined'] = dict(
                residual=compare(np.vstack(errors)),
                temporal_change=compare(np.vstack(jitter)))
    return docs


if __name__ == '__main__':
    result = evaluate()
    dest = WORK/'joint_validate.json'
    tmp = dest.with_suffix('.part.json')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(dest)
    for name in FEATURES:
        for view in (*CAMS, 'combined'):
            item = result[name][view]
            print(name, view, item['residual'], 'change', item['temporal_change'])
