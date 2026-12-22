"""Differentiable cuboid reprojection for the calibrated HW4 rig.

Input is the world frame at the aligned exposure. The image model and the
eight box corners match hw4_frame_tracking.project and audit_hw4_path.
Only a body already associated with a camera can receive its observation.
"""
from dataclasses import dataclass
from math import hypot

import numpy as np

from calibrate_hw4_road import basis
from hw4_vehicle_motion import rot


@dataclass(slots=True)
class View:
    camera: str
    point: np.ndarray         # reference world xy used for linearization
    error: np.ndarray         # image innovation, px, use visible x edge if clipped
    jac: np.ndarray           # pixels per metre in world xy
    sigma: np.ndarray         # observation noise, px
    box: np.ndarray           # measured left, top, right, bottom
    projected: np.ndarray
    edges: np.ndarray         # Jacobian at each of the four silhouette edges
    partial: bool = False


_CORNERS = .5 * np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


class Rig:
    """Evaluate a mixed batch of cameras without repeated per-track trigonometry."""

    def __init__(self, models):
        self.index = {name: i for i, name in enumerate(models)}
        self.models = np.asarray(list(models.values()), float).reshape(-1, 8)
        self.axes = np.asarray([basis(*m[1:4]).T for m in self.models])

    def envelopes(self, cameras, capture, poses, sizes):
        idx = [self.index[c] for c in cameras]
        m, axes = self.models[idx], self.axes[idx]
        ego = rot(capture[2])
        xy = (poses[:, :2] - capture[:2]) @ ego
        yaw = poses[:, 2] - capture[2]
        sn, cs = np.sin(yaw)[:, None], np.cos(yaw)[:, None]
        x, y = (sizes[:, None, :2] * _CORNERS).transpose(2, 0, 1)
        p = np.empty((len(idx), 8, 3))
        p[:, :4, 0] = (xy[:, 0] - m[:, 6])[:, None] + x*cs + y*sn
        p[:, :4, 1] = (xy[:, 1] - m[:, 7])[:, None] - x*sn + y*cs
        p[:, :4, 2] = -m[:, 4, None]
        p[:, 4:] = p[:, :4]
        p[:, 4:, 2] += sizes[:, 2, None]
        q = p @ axes
        z = q[:, :, 2]
        k4 = 4. * m[:, 5, None]
        d = np.sqrt(np.maximum(.0001, z*z + k4 * (q[:, :, :2]**2).sum(2)))
        denom = np.maximum(.01, z+d)
        scale = 2.*m[:, 0, None] / denom
        delta = q[:, :, :2] * scale[:, :, None]
        uv = delta + [319.5, 207.5]
        extrema = np.concatenate((uv.argmin(1), uv.argmax(1)), axis=1)
        i = np.arange(len(idx))[:, None]
        j = np.array([0, 1, 0, 1])
        edges = uv[i, extrema, j]
        # The winning corners change at an edge crossing. Recompute them
        # every exposure and use only the local derivative for correction.
        coeff = np.empty_like(q)
        coeff[:, :, :2] = -q[:, :, :2] * (k4 / (d * denom))[:, :, None]
        coeff[:, :, 2] = -1. / d
        dq = ego @ axes[:, :2]
        log_gradient = coeff @ dq.transpose(0, 2, 1)
        direct = dq.transpose(0, 2, 1)[:, j]
        jac = (direct * scale[i, extrema, None]
               + delta[i, extrema, j, None] * log_gradient[i, extrema])
        return edges, jac, z.min(1)

    def views(self, capture, poses, sizes, assigned, boxes, partial=False):
        batches = [[] for _ in poses]
        rows, cameras, obs, scores = [], [], [], []
        for i, refs in enumerate(assigned):
            for camera, key in sorted(refs):
                det = boxes[camera, key]
                l, t, r, b = det['box']
                if (det['score'] < .24 or min(t, 416.-b) < 3. or min(r-l, b-t) < 6.
                        or (l < 3. and 640.-r < 3.)
                        or (not partial and min(l, 640.-r) < 3.)):
                    continue
                rows.append(i)
                cameras.append(camera)
                scores.append(det['score'])
                obs.append(det['box'])
        if not rows:
            return batches
        body = np.asarray(poses)[rows]
        prediction, edges, depth = self.envelopes(cameras, capture, body, np.asarray(sizes)[rows])
        measured = np.asarray(obs, float)
        error = measured - prediction
        err = np.column_stack(((error[:, 0]+error[:, 2])*.5, error[:, 3]))
        jac = np.stack(((edges[:, 0]+edges[:, 2])*.5, edges[:, 3]), axis=1)
        span = measured[:, 2:] - measured[:, :2]
        expected = prediction[:, 2:] - prediction[:, :2]
        # Partial occlusions can shift the centre by much more than the
        # detector's nominal pixel noise. Do not let a partial silhouette
        # reset the track's range or outvote an intact view.
        ratio = np.log(np.maximum(1., expected) / span)
        margin = np.minimum(measured[:, 0], 640. - measured[:, 2])
        near_edge = np.maximum(0., 1. - margin / np.minimum(18., .25*span[:, 0]))
        noise = 1. + .85*(1. - np.asarray(scores))**2 + near_edge**2
        noise *= np.sqrt(1. + 3.*ratio[:, 0]**2 + 1.3*ratio[:, 1]**2)
        sigma = (np.array([1.45, 3.8]) + span * [.027, .065]) * noise[:, None]
        # During a hand-off, the centre of a truncated box is biased
        # inwards. Keep the opposite edge only, with a noise floor for
        # the unknown extent of the body. Never infer the missing edge.
        for k, i in enumerate(rows):
            clipped = margin[k] < 3.
            if clipped:
                if span[k, 0] < .15*expected[k, 0]:
                    continue
                edge = 2 if measured[k, 0] < 3. else 0
                err[k, 0] = error[k, edge]
                jac[k, 0] = edges[k, edge]
                sigma[k, 0] = max(sigma[k, 0], 3.5 + .07*expected[k, 0])
                sigma[k, 1] *= 2.
            if depth[k] > .3 and hypot(*jac[k, 0]) > .01:
                batches[i].append(View(cameras[k], body[k, :2], err[k], jac[k],
                                       sigma[k], measured[k], prediction[k], edges[k], bool(clipped)))
        return batches
