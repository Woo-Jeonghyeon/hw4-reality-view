"""Estimate relative camera clocks from chassis rotation, without object tracks.

A positive lag means that the same rotation occurs at a *larger* source stamp
in this file. To get an exposure corresponding to front stamp s, read s+lag
through that camera's own sequence-to-index table. This is a recording clock
diagnostic, not a claim about sensor latency or a correction to extrinsics.
"""
from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

CAMERAS = ('left_pillar', 'front', 'right_pillar', 'left_repeater', 'back', 'right_repeater')


def _unit(v):
    return v / np.maximum(1e-7, np.linalg.norm(v, axis=-1, keepdims=True))


def rotation_step(model, previous, current):
    """Fit an angular increment using flow normal to forward translation.

    Under a locally straight translation the depth-dependent component is
    parallel to the epipolar plane. Eliminate it before robust least squares.
    The angular components are only used for correlation, not for integration.
    """
    import cv2
    from refit_hw4_public import rays

    p = cv2.goodFeaturesToTrack(previous, 380, .006, 10, blockSize=5)
    if p is None:
        return np.full(3, np.nan)
    opts = dict(winSize=(21, 21), maxLevel=2, criteria=(3, 16, .035))
    q, status, err = cv2.calcOpticalFlowPyrLK(previous, current, p, None, **opts)
    r, back, _ = cv2.calcOpticalFlowPyrLK(current, previous, q, None, **opts)
    valid = ((status * back > 0) & (err < 20)).ravel()
    valid &= np.linalg.norm((r - p).reshape(-1, 2), axis=1) < 1.4
    if valid.sum() < 24:
        return np.full(3, np.nan)

    u, v = (_unit(rays(model, pts[valid, 0])) for pts in (p, q))
    direction = _unit(u + v)
    normal = _unit(np.cross(direction, [0., 1., 0.]))
    jac = np.cross(direction, normal)
    rhs = np.sum((v - u) * normal, axis=1)
    weights = np.ones(len(jac))
    for iteration in range(6):
        a = jac.T @ (weights[:, None] * jac) + np.diag([.6, 1.6, .8])
        omega = np.linalg.solve(a, jac.T @ (weights * rhs))
        scale = max(.0006, .003 * .65**iteration)
        weights = 1 / (1 + ((rhs - jac @ omega) / scale)**2)
    return omega


def measure(streams, models, start, stop, cameras=CAMERAS):
    """Use the original recording clock, retaining gaps at missing frames."""
    import cv2
    result = np.full((stop - start - 1, len(cameras), 3), np.nan)
    previous = {}
    for stamp in range(start, stop):
        for j, camera in enumerate(cameras):
            stream = streams[camera]
            if stamp not in stream.mapping:
                previous.pop(camera, None)
                continue
            image = cv2.cvtColor(stream.read(stamp), cv2.COLOR_BGR2GRAY)
            if camera in previous:
                result[stamp-start-1, j] = rotation_step(models[camera], previous[camera], image)
            previous[camera] = image
    return result


def _signature(motion):
    # Roll and pitch retain sharp, common motion in a turn. Yaw also contains
    # large scene-dependent translation terms and is held out of the fit.
    x = np.asarray(motion, float)[:, :, :2]
    valid = np.isfinite(x)
    avg = gaussian_filter1d(np.where(valid, x, 0.), 3., axis=0)
    support = gaussian_filter1d(valid.astype(float), 3., axis=0)
    high = x - avg / np.maximum(support, .1)
    rms = np.sqrt(np.nansum(high**2, axis=0) / np.maximum(valid.sum(axis=0), 1))
    out = np.clip(high / np.maximum(.00003, rms), -3.5, 3.5)
    return np.where(valid & (rms >= .00003), out, np.nan)


def _similarity(a, b, shift):
    x = a[max(0, -shift):len(a)-max(0, shift)]
    y = b[max(0, shift):len(b)-max(0, -shift)]
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    if valid.sum() < max(36, int(len(x) * .65)):
        return -1.
    x = x[valid] - x[valid].mean(axis=0)
    y = y[valid] - y[valid].mean(axis=0)
    norm = np.sqrt((x*x).sum(axis=0) * (y*y).sum(axis=0))
    if np.min(norm) < 1e-6:
        return -1.
    return float(np.mean((x*y).sum(axis=0) / norm))


@dataclass(frozen=True)
class Alignment:
    lag: int
    before: float
    after: float
    margin: float
    windows: tuple
    accepted: bool


def estimate(motion, cameras=CAMERAS, reference='front', limit=25, blocks=2):
    """Reject weak, periodic or changing offsets instead of forcing alignment."""
    if (np.ndim(motion) != 3 or np.shape(motion)[1] != len(cameras)
            or np.shape(motion)[2] < 2 or len(set(cameras)) != len(cameras)
            or reference not in cameras or blocks < 2 or limit < 1
            or len(motion) < blocks * (limit + 48)):
        raise ValueError('need multiple sufficiently long, distinct camera traces')
    signals = _signature(motion)
    ref = cameras.index(reference)
    offsets = np.arange(-limit, limit+1)
    scores = {}
    for j, name in enumerate(cameras):
        if j == ref:
            scores[name] = Alignment(0, 1., 1., 1., (0,)*blocks, True)
            continue
        def correlate(samples):
            return np.array([_similarity(samples[:, ref], samples[:, j], d) for d in offsets])
        all_scores = correlate(signals)
        best = int(np.argmax(all_scores))
        lag = int(offsets[best])
        margin = float(all_scores[best] - np.delete(all_scores, best).max())
        # When the car stops the only peak can be compression noise. Such a
        # window contributes no vote. Never turn a weak vote into zero lag.
        votes = []
        for block in np.array_split(signals, blocks):
            part = correlate(block)
            peak = int(np.argmax(part))
            unique = part[peak] - np.delete(part, peak).max() >= .065
            votes.append(int(offsets[peak]) if unique and part[peak] >= .6 else None)
        votes = tuple(votes)
        reliable = [v for v in votes if v is not None]
        ok = (abs(lag) < limit and all_scores[best] >= .6 and margin >= .065
              and len(reliable) >= 2 and all(v == lag for v in reliable))
        scores[name] = Alignment(lag if ok else 0, float(all_scores[limit]),
                                 float(all_scores[best]), margin, votes, bool(ok))
    return scores


def offsets(scores):
    rejected = [c for c, item in scores.items() if not item.accepted]
    if rejected:
        raise ValueError(f'camera clocks not established for {rejected}')
    return {c: item.lag for c, item in scores.items()}


def fingerprint(streams, start, stop):
    """Bind the clock to the actual pre-roll images and sequence tables."""
    digest = hashlib.sha256()
    for c in CAMERAS:
        s = streams[c]
        stamps = [t for t in range(start, stop) if t in s.mapping]
        if len(stamps) < 3:
            raise ValueError(f'missing pre-roll for {c}')
        digest.update(c.encode('ascii'))
        digest.update(np.asarray(sorted(s.mapping.items()), dtype='<i8').tobytes())
        for t in (stamps[0], stamps[len(stamps)//2], stamps[-1]):
            digest.update(s.read(t).tobytes())
    return digest.hexdigest()


def verify(report, rig_digest, capture_digest, first):
    """Accept only pre-roll estimates for this rig and recording."""
    if (report.get('rig_sha256') != rig_digest or report.get('capture_sha256') != capture_digest
            or report.get('reference') != 'front' or report.get('hz') != 36
            or not 0 <= report['start'] < report['stop'] <= first
            or set(report['evidence']) != set(CAMERAS)):
        raise ValueError('incompatible recording, rig or pre-roll time range')
    scores = {k: Alignment(**v) for k,v in report['evidence'].items()}
    lags = offsets(scores)
    if lags != report['offsets'] or lags['front'] != 0:
        raise ValueError('offsets do not match measured evidence')
    for c, s in scores.items():
        votes = [v for v in s.windows if v is not None]
        if (type(s.lag) is not int or abs(s.lag) >= 25 or s.accepted is not True
                or len(votes) < 2 or any(v != s.lag for v in votes)
                or not (.6 <= s.after <= 1.00001 and .065 <= s.margin <= 2.00001)):
            raise ValueError(f'unsupported camera timing for {c}')
    return lags


def main():
    import argparse
    from pathlib import Path
    import cv2
    from hw4_fixed_calibration import RIG_PATH
    from hw4_traffic_masks import camera_readers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=32)
    parser.add_argument('--stop', type=int, default=372, help='exclusive')
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    streams = camera_readers()
    models = {k: np.asarray(m) for k, m in json.loads(RIG_PATH.read_text())['models'].items()}
    try:
        traces = measure(streams, models, args.start, args.stop)
        capture = fingerprint(streams, args.start, args.stop)
    finally:
        for stream in streams.values():
            stream.cap.release()
    scores = estimate(traces, blocks=args.blocks)
    result = dict(start=args.start, stop=args.stop, reference='front', hz=36,
                  rig_sha256=hashlib.sha256(RIG_PATH.read_bytes()).hexdigest(),
                  capture_sha256=capture,
                  evidence={name: asdict(s) for name, s in scores.items()})
    print(json.dumps(result, indent=2))
    result['offsets'] = offsets(scores)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
