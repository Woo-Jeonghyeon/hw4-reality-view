"""Evaluate saved flow. All audit groups and later exposures stay outside the estimators."""

from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path

import numpy as np

from export_hw4_occ import validate
from hw4_ego_dynamics import EgoClock
from hw4_occ_flow import VEHICLE, XY, norm, support
from hw4_occ_motion import MIN_CONFIDENCE
from hw4_occ_rig import SIDE, to_pixel
from hw4_vehicle_motion import rot


def array(folder, name):
    return np.load(Path(folder) / (name + '.npy'), mmap_mode='r', allow_pickle=False)


class Run:
    def __init__(self, folder, pair=None):
        self.folder = Path(folder)
        self.record = json.loads((self.folder / 'record.json').read_text(encoding='ascii'))
        validate(self.record)
        self.seq = self.record['seq']
        self.pose = array(self.folder, 'pose')
        self.coverage = array(self.folder, 'coverage')
        self.active = array(self.folder, 'active')
        self.labels = array(self.folder, 'labels')
        self.grid = array(self.folder, 'grid_flow')
        self.flow = array(self.folder, 'flow')
        n = len(self.seq)
        if (self.pose.shape != (n, 3) or self.coverage.shape != (SIDE, SIDE) or
                self.active.shape != (n, 6) or self.labels.shape != (n, SIDE, SIDE, 16) or
                self.grid.shape != (n, SIDE, SIDE, 3) or self.flow.shape != self.grid.shape):
            raise ValueError('incomplete replay')
        if pair is not None:
            contents = Path(pair).read_text(encoding='utf-8').strip()
            self.tracks = json.loads(contents.removeprefix('window.hw4MotionFit=').rstrip(';'))
            if any(self.tracks[k] != self.record[k] for k in ('seq', 'rig', 'offsets')):
                raise ValueError('inconsistent timestamps or rig')
            # Stored viewer odometry is extrapolated from the exposure to
            # the 30 Hz display clock. Validate both independently and use
            # only rows[5:8] at the actual exposure for this comparison.
            sensor = EgoClock.recording(self.seq)
            egos = [sensor.advance(s) for s in self.seq]
            delay = [max(0., k / self.tracks['fps'] - (s - self.seq[0]) / self.tracks['hz'])
                     for k, s in enumerate(self.seq)]
            display = [e.pose(t) for e, t in zip(egos, delay)]
            if (len(self.tracks['fit']['frames']) != n or
                    not np.allclose([e.pose() for e in egos], self.pose, rtol=0, atol=2e-7) or
                    not np.allclose(self.tracks['odometry'], display, rtol=0, atol=2e-7)):
                raise ValueError('inconsistent exposure or display odometry')
            self.frames = self.tracks['fit']['frames']
            self.bodies = self.tracks['bodies']

    def masks(self, k):
        visible = support(self.coverage, self.active[k])
        cars = VEHICLE[self.labels[k]].any(2) & visible
        return visible, cars


def footprint(row, size):
    """Clip to common grid. Inclusion is defined by pixel centres in the A footprint."""
    xy = np.asarray(row[5:7])
    uv = to_pixel(xy)
    radius = np.ceil(np.hypot(*size[:2]) / .8) + 1
    x1, y1 = np.maximum(0, np.floor(uv - radius)).astype(int)
    x2, y2 = np.minimum(SIDE, np.ceil(uv + radius)).astype(int)
    local = (XY[y1:y2, x1:x2] - xy) @ rot(row[7])
    mask = np.all(np.abs(local) <= np.asarray(size[:2]) / 2, axis=-1)
    y, x = np.nonzero(mask)
    return y + y1, x + x1


def reading(data, region, minimum=4):
    values = data[region]
    known = values[:, 2] >= MIN_CONFIDENCE
    if np.count_nonzero(known) < minimum:
        return None
    velocity = np.float32(values[known, :2])
    # Magnitudes before aggregation avoid declaring opposing vectors stationary.
    return np.median(norm(velocity)), np.median(velocity[:, 1])


def categorize(value):
    if value is None:
        return 'unknown'
    speed, forward = value
    if speed <= 1.5:
        return 'stationary'
    if forward < -3.:
        return 'oncoming'
    if forward > 3.:
        return 'forward'
    return 'other'


def summarize(samples):
    results = {'samples': len(samples)}
    for key in ('a', 'grid', 'checked'):
        values = [s[key] for s in samples]
        counts = Counter(map(categorize, values))
        speeds = [float(v[0]) for v in values if v is not None]
        results[key] = dict(counts, measured=len(speeds),
                            median_mps=round(float(np.median(speeds)), 3) if speeds else None)
    results['covered'] = sum(s['covered'] for s in samples)
    results['occupied'] = sum(s['occupied'] for s in samples)
    return results


def track_report(run, cohorts):
    # Fixed, independently reviewed examples. Never used as detector or motion inputs.
    groups = {tuple(item): name for name, keys in cohorts.items() for item in keys}
    counts = Counter()
    rows = defaultdict(list)
    by_track = defaultdict(list)
    for k, items in enumerate(run.frames):
        covered, occupied = run.masks(k)
        for r in items:
            if r[12]:
                continue
            group = groups.get(tuple(r[:2]), 'unreviewed')
            counts[group] += 1
            if np.any(np.abs(r[5:7]) >= 40.):
                continue
            key = f'{r[0]}/{r[1]}'
            region = footprint(r, run.bodies[key]['size'])
            if len(region[0]) < 4:
                continue
            state = r[13]
            velocity = np.asarray(r[8:10]) @ rot(run.pose[k, 2])
            a = (norm(velocity), velocity[1]) if state != 'unknown' else None
            entry = dict(k=k, a=a, grid=reading(run.grid[k], region),
                         checked=reading(run.flow[k], region),
                         covered=int(np.count_nonzero(covered[region]) >= 4),
                         occupied=int(np.count_nonzero(occupied[region]) >= 4))
            rows[group].append(entry)
            by_track[(group, key)].append(entry)
    report = {}
    for g, sample in rows.items():
        paired = [e for e in sample if e['grid'] is not None and e['checked'] is not None]
        report[g] = dict(
            direct=counts[g], all=summarize(sample), common=summarize(paired),
            blocks=[summarize([s for s in sample if lo <= s['k'] < lo + 150])
                    for lo in range(0, len(run.seq), 150)],
            tracks={key: summarize(vals) for (name, key), vals in by_track.items() if name == g})
    return report


def forward_hits(run, offset):
    """Evaluate fixed predictions on a later observation, never feed the result back.

    On *identical source cells*, test zero velocity, occupancy-only LK and
    checked motion. Count agreement with later occupancy only where all
    predicted destinations have camera support. This is not a range accuracy.
    """
    totals = np.zeros((3, 4), dtype=np.int64)
    for i in range(len(run.seq) - offset):
        j = i + offset
        _, current = run.masks(i)
        visible, observed = run.masks(j)
        dt = (run.seq[j] - run.seq[i]) / 36.
        a, b = run.pose[i], run.pose[j]
        coordinates = XY[current]
        rough, checked = (np.float32(flow[i][current]) for flow in (run.grid, run.flow))
        velocities = [np.zeros_like(coordinates)]
        for v in (rough, checked):
            velocities.append(np.where(v[:, 2:3] >= MIN_CONFIDENCE, v[:, :2], 0.))
        pred = (coordinates + np.stack(velocities) * dt) @ rot(b[2] - a[2])
        pred += (a[:2] - b[:2]) @ rot(b[2])
        uv = np.rint(to_pixel(pred)).astype(int)
        ok = ((uv >= 0) & (uv < SIDE)).all(axis=(0, 2))
        u, v = np.moveaxis(np.clip(uv, 0, SIDE - 1), -1, 0)
        ok &= visible[v, u].all(axis=0)
        hit = observed[v, u]
        known = checked[:, 2] >= MIN_CONFIDENCE
        for t, use in enumerate((ok, ok & known, ok & known & (norm(checked[:, :2]) >= 3.))):
            totals[t, 0] += use.sum()
            totals[t, 1:] += hit[:, use].sum(1)
    return {name: dict(zip(('n', 'static', 'grid', 'checked'), counts.tolist()))
            for name, counts in zip(('all', 'decided', 'moving'), totals)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--pair', type=Path, help='local causal_vehicle_data.js')
    parser.add_argument('--cohorts', type=Path, help='local audit groups, used only for scoring')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = Run(args.folder, args.pair)
    result = dict(agreement={str(d): forward_hits(run, d) for d in (5, 10)})
    if args.pair:
        cohorts = json.loads(args.cohorts.read_text(encoding='utf8')) if args.cohorts else {}
        result['counts'] = track_report(run, cohorts)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
