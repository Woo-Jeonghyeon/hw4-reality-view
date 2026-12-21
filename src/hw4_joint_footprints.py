"""Displace conflicting tracks minimally, with no new overlap at either clock."""
from math import hypot

import numpy as np

from hw4_causal_motion import protect as _fallback
from hw4_track_visibility import collides
from hw4_vehicle_motion import rot


def separation(a, b, sa, sb):
    """Shortest common separating-axis move, in the capture frame.

    The heading of each vehicle is fixed across the sensor/display delay.
    Thus both poses share the same axes up to the change in ego orientation.
    """
    ar, br = rot(a[7]), rot(b[7])
    axes = np.column_stack((ar, br))
    # Same conservative footprint as hw4_vehicle_continuity.overlap.
    extent = .41 * (sa[:2] @ abs(ar.T @ axes) + sb[:2] @ abs(br.T @ axes))
    x = np.subtract(a[5:7], b[5:7]) @ axes
    y = np.subtract(a[2:4], b[2:4]) @ rot(a[4]-a[7]) @ axes
    # Separate at both times in the same direction.
    pos, neg = extent - np.minimum(x, y), extent + np.maximum(x, y)
    cost = np.minimum(pos, neg)
    j = int(cost.argmin())
    return axes[:, j] * (max(0., cost[j]) + .001) * (1. if pos[j] < neg[j] else -1.)


def translated(row, motion):
    result = list(row)
    for start, offset in ((5, motion), (2, rot(row[4]-row[7]) @ motion)):
        result[start] = round(float(row[start]+offset[0]), 6)
        result[start+1] = round(float(row[start+1]+offset[1]), 6)
    return result


def protect(rows, proposals, sizes):
    """Prefer translation, then damp the full pose update for tight chains."""
    out = list(proposals)
    moved = {}
    radii = [.5 * hypot(*s[:2]) for s in sizes]
    for _ in range(8):
        dirty = False
        for i in range(len(out)):
            for j in range(i):
                a, b = out[i], out[j]
                sa, sb = sizes[i], sizes[j]
                if (abs(a[2]-b[2]) > radii[i]+radii[j] and
                        abs(a[5]-b[5]) > radii[i]+radii[j]):
                    continue
                if not collides(a, sa, b, sb) or collides(rows[i], sa, rows[j], sb):
                    continue
                dirty = True
                step = separation(a, b, sa, sb)
                # Relax a coast more than a directly observed body.
                wa = 2.5 if a[12] else 1.
                wb = 2.5 if b[12] else 1.
                for k, w in ((i, wa), (j, -wb)):
                    move = moved.get(k, 0.) + step * (w/(wa+wb))
                    if hypot(*move) > .63 * sizes[k][0]:
                        return _fallback(rows, proposals, sizes)
                    moved[k] = move
                    out[k] = translated(proposals[k], move)
        if not dirty:
            return out
    # Tight chains can be infeasible under the displacement bound.
    return _fallback(rows, proposals, sizes)
