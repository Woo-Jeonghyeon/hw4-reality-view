"""Conservative duplicate check in the fisheye / side-camera overlap."""

from dataclasses import dataclass
from math import hypot

import numpy as np

from hw4_body_projection import Rig
from hw4_vehicle_motion import angle, world_pose


@dataclass
class Pair:
    owner: tuple
    stamp: float
    rear: tuple
    side: tuple


class SharedViews:
    """Keep one body when its projection explains a second camera's mask.

    The rear camera can see only a sliver of a passing vehicle. Its apparent
    width and bottom pixel are then poor independent estimates of range.
    This guard checks the side hypothesis against the actual rear silhouette
    and never uses two different masks from the same camera as a match.
    """

    def __init__(self, models):
        self.rig = Rig(models)
        self.pairs = {}

    def step(self, now, eye, proposals, obs, appearance):
        rear = {}
        side = {}
        for key, (r, views, size) in proposals.items():
            if r[12]:
                continue
            if len(views) == 1 and views[0][0] == "back":
                if views[0] in obs:
                    rear[key] = obs[views[0]]
            elif not any(q[0] == "back" for q in views):
                for q in views:
                    if q[0].endswith("_repeater") and q in obs:
                        side[key] = obs[q]
        bids = []
        if rear and side:
            poses, sizes = [], []
            for key in side:
                r, _, size = proposals[key]
                p, yaw = world_pose(r[5:8], eye)
                poses.append([*p, yaw])
                sizes.append(size)
            boxes, _, near = self.rig.envelopes(
                ["back"] * len(side), eye, np.asarray(poses), np.asarray(sizes)
            )
            for i, (owner, src) in enumerate(side.items()):
                rect = boxes[i].clip(0, [640, 416, 640, 416])
                w, h = rect[2:] - rect[:2]
                if min(w, h) < 7:
                    continue
                a, _, sa = proposals[owner]
                for other, dst in rear.items():
                    b, _, sb = proposals[other]
                    known = self.pairs.get(other)
                    same = known and known.owner == owner and known.rear == dst.ref
                    if not np.allclose(sa[:2], sb[:2], rtol=0.17):
                        continue
                    if abs(angle(a[7] - b[7])) > 0.50:
                        continue
                    pixels = np.abs(rect - dst.rect)
                    dx = max(pixels[0], pixels[2]) / max(10.0, dst.width)
                    dy = min(pixels[1], pixels[3]) / max(12.0, dst.height)
                    diff = appearance(src.signature, dst.signature)
                    separation = hypot(*np.subtract(a[5:7], b[5:7]))
                    # An edge crop can occupy a small fraction of the full car.
                    entering = dst.clipped and dst.width > 38 and src.width > 65
                    close = (
                        separation < 0.44 * sa[1] and min(src.score, dst.score) > 0.55
                    )
                    # A fisheye can see the near side while the far corner
                    # lies behind its optical plane. Require strict agreement
                    # of the visible edge for a new association in that case.
                    if (
                        near[i] < 0.2
                        and not same
                        and not (entering and dx < 0.13 and dy < 0.18)
                    ):
                        continue
                    if same:
                        if dx > 0.88 or dy > 1.0 or diff > 38:
                            continue
                    elif (
                        not (
                            close
                            or entering
                            or (
                                separation < 12.0
                                and dst.width > 50
                                and min(src.score, dst.score) > 0.55
                                and dx < 0.22
                            )
                        )
                        or dx > 0.34
                        or dy > 0.60
                        or diff > 21
                        or src.height < 22
                        or dst.height < 17
                        or src.score < 0.42
                        or dst.score < 0.3
                        or not 0.56 < w / dst.width < 1.5
                    ):
                        continue
                    bids.append(
                        (dx + 0.35 * dy + 0.02 * diff - 0.6 * bool(same), owner, other)
                    )
        result = dict(proposals)
        for score, owner, other in sorted(bids):
            if any(
                (aa == owner or bb == other)
                and (aa, bb) != (owner, other)
                and rival < score + 0.18
                for rival, aa, bb in bids
            ):
                continue
            self.pairs[other] = Pair(owner, now, rear[other].ref, side[owner].ref)
        for other, pair in list(self.pairs.items()):
            owner = pair.owner
            if now - pair.stamp > 0.45 or owner not in result:
                del self.pairs[other]
                continue
            if other not in result:
                continue
            a, av, size = result[owner]
            b, bv, _ = result[other]
            if not b[12] and (
                bv != [pair.rear]
                or set(c for c, _ in av).intersection(c for c, _ in bv)
            ):
                del self.pairs[other]
                continue
            if not b[12] and pair.stamp < now and not a[12]:
                # Allow a disappearing sliver to finish crossing the lens.
                border = rear.get(other)
                if not (border and border.clipped and pair.side in av):
                    del self.pairs[other]
                    continue
                pair.stamp = now
            if not a[12] and not b[12]:
                result[owner] = (a, [*av, *bv], size)
            del result[other]
        return result
