"""An optional first-frame parking heading, inferred from nearby silhouettes.

The bearing and the front/rear sign are ambiguous in one image. Several
independent, stationary, compact neighbours may establish a transverse row.
Neither a side of the road, nor a particular vehicle ID is privileged.
"""
from math import copysign, cos, hypot, log, pi, sin

import numpy as np

from hw4_vehicle_motion import angle, rot


def transverse(eye, xy, yaw):
    """Choose the traffic-facing sign of the transverse road axis."""
    side = (xy-eye[:2]) @ rot(eye[2])[:, 0]
    return angle(yaw-copysign(.5*pi, side*cos(yaw-eye[2])))


def silhouette(v):
    width, height = v.box[2:] - v.box[:2]
    w, h = v.projected[2:] - v.projected[:2]
    return .7*abs(log(w/width)) + .3*abs(log(w*height/(width*h)))


def pairs(current, alternate):
    by_camera = {v.camera: v for v in alternate if not v.partial}
    return [(v, by_camera[v.camera]) for v in current
            if not v.partial and v.camera in by_camera]


class ParkingAxis:
    """Keep a short causal memory of same-exposure comparisons per body."""

    def __init__(self):
        self.points = {}

    def expire(self, now):
        self.points = {k: v for k, v in self.points.items() if now - v[0] < 2.5}

    def remember(self, key, now, state, xy, current, alternate):
        if state == 'moving':
            self.points.pop(key, None)
            return
        if state != 'stopped':
            return
        weight = value = 0.
        for a, b in pairs(current, alternate):
            w1, w2 = (v.projected[2]-v.projected[0] for v in (a, b))
            w = min(1., (a.box[2]-a.box[0])/35.)*min(1., abs(log(w1/w2))/.27)
            value += w*(silhouette(a)-silhouette(b))
            weight += w
        if weight <= 0.:
            return
        previous = self.points.get(key)
        if previous and now - previous[0] < 2.5:
            value += .92*previous[2]
            weight += .92*previous[3]
        self.points[key] = (now, np.asarray(xy), value, weight)

    def propose(self, now, eye, xy, yaw, speed, length, current, alternate):
        """Call at birth only. A changed heading will never rotate a parked car."""
        if length > 6. or speed > 3. or abs(sin(yaw-eye[2])) > .5:
            return None
        distance = abs((xy-eye[:2]) @ rot(eye[2])[:, 0])
        if distance < max(9., 2.*length):
            return None
        if sum(silhouette(b)-silhouette(a) for a, b in pairs(current, alternate)) > .27:
            return None
        road = rot(yaw)
        support = []
        opposed = 0
        for stamp, point, value, weight in self.points.values():
            delta = point-xy
            if now-stamp >= 2.5 or hypot(*delta) >= 55.:
                continue
            x, y = delta @ road
            if abs(x) >= max(3., .24*distance):
                continue
            if weight > 1.3 and value/weight > .08:
                support.append(y)
            elif weight > .75 and value/weight < -.12:
                opposed += 1
        if (len(support) < 2 or len(support) <= opposed
                or min(map(abs, support)) > 5.*length
                or np.ptp([0., *support]) < 5.
                or min(np.diff(sorted(support))) > 2.*length):
            return None
        return transverse(eye, xy, yaw)
