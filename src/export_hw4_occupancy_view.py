"""Build a private, lazy-loaded map for the existing HW4 viewer. No photo data."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from hw4_occ_flow import norm, top_class
from hw4_occ_motion import MIN_CONFIDENCE, MOVING, classify
from hw4_occ_report import Run, footprint, reading
from hw4_occ_rig import SIDE

# Off-frustum, surface, vegetation, structure, free, miscellaneous, vehicle.
COLORS = np.array([5, 3, 5, 5, 5, 5, 5, 5, 5, 5, 5, 1, 1, 1, 2, 3, 2, 4], np.uint8)


def glyphs(flow, occupied):
    """Aggregate direction over occupied cells for display only. No effect on scores."""
    velocity = np.float32(flow[:, :, :2])
    state = classify(velocity, flow[:, :, 2])
    moving = (state == MOVING) & occupied
    y, x = np.nonzero(moving)
    vx, vy = velocity[y, x].T
    keys = (y // 12) * 17 + x // 12
    count = np.bincount(keys)
    good = count >= 5
    values = [np.bincount(keys, w)[good] / count[good]
              for w in (x, y, vx, vy, norm(velocity[y, x]))]
    cx, cy, vx, vy, speed = values
    # Suppress arrows from contradictory directions within a display bin.
    keep = np.hypot(vx, vy) >= .78 * speed
    vectors = np.column_stack((cx, cy, vx, vy))[keep].round(2).tolist()
    counts = [int(np.count_nonzero((state == i) & occupied)) for i in range(3)]
    return state, vectors, counts


def pack(labels, supported, cars, coarse, checked):
    plain, a, raw_counts = glyphs(coarse, cars)
    final, b, checked_counts = glyphs(checked, cars)
    grid = COLORS[top_class(labels)]
    grid[~supported] = 0
    grid[cars] = 6 + plain[cars] * 3 + final[cars]
    return grid, [a, b], [raw_counts, checked_counts]


def measurements(run, k, occupied):
    """Read the two finished flow maps in A's box. B never receives the box."""
    out = {}
    for row in run.frames[k]:
        if np.any(np.abs(row[5:7]) >= 40.):
            continue
        key = f'{row[0]}/{row[1]}'
        region = footprint(row, run.bodies[key]['size'])
        if not len(region[0]):
            continue
        n = int(np.count_nonzero(occupied[region]))
        out[key] = [n]
        for field in (run.grid[k], run.flow[k]):
            speed = reading(field, region)
            seen = int(np.count_nonzero(field[region][:, 2] >= MIN_CONFIDENCE))
            if seen > n:
                raise ValueError('motion without occupied cells')
            value = None if speed is None else [round(float(v), 3) for v in speed]
            out[key].append([seen, value])
    return out


def encode(run):
    frames = np.empty((len(run.seq), SIDE, SIDE), np.uint8)
    vectors, counts, probes = [], [], []
    for i in range(len(run.seq)):
        visible, occupied = run.masks(i)
        grid, arrows, sizes = pack(run.labels[i], visible, occupied, run.grid[i], run.flow[i])
        frames[i] = grid
        vectors.append(arrows)
        counts.append(sizes)
        probes.append(measurements(run, i, occupied))
    raw = frames.tobytes()
    return dict(
        schema=1, rig=run.record['rig'], source=run.tracks['source'], capture=run.tracks['capture'],
        profile=run.record['profile'], models=run.record['models'],
        offsets=run.record['offsets'], seq=run.seq, side=SIDE,
        yaw=run.pose[:, 2].round(8).tolist(), counts=counts, vectors=vectors, probes=probes,
        sha256=hashlib.sha256(raw).hexdigest(),
        payload=base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode('ascii'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('pair', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--masks', type=Path, help='post-inference non-overlap diagnostics only')
    args = p.parse_args()
    run = Run(args.folder, args.pair)
    data = encode(run)
    if args.masks:
        from hw4_occupancy_eval import audit
        data['audit'] = audit(run, args.masks)
    encoded = json.dumps(data, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    dest = args.output
    tmp = dest.with_suffix('.tmp')
    tmp.write_text('window.hw4OccPayload=' + encoded + ';', encoding='ascii')
    tmp.replace(dest)
    print(len(run.seq), len(encoded), data['sha256'])


if __name__ == '__main__':
    main()
