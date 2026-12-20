"""Geometry shared by occupancy flow and separate camera diagnostics."""

import numpy as np

from calibrate_hw4_road import basis
from hw4_camera_clock import CAMERAS
from hw4_occ_rig import CELL, SIDE, VEHICLES


class RayTable:
    """Closest non-free voxel along regularly sampled rays in the original cameras.

    Use the identical HW4 field of view and the identical physical grid across
    all variants, including cells inferred outside the resampled pinholes.
    This measures silhouette agreement with an independent detector, not
    semantic ground truth or absolute range. Rays that miss count as no vehicle.
    """

    def __init__(self, models, stride=8):
        if stride < 2 or 416 % stride or 640 % stride:
            raise ValueError('stride must divide both dimensions')
        self.stride = stride
        self.shape = len(CAMERAS), 416 // stride, 640 // stride
        vv, uu = np.indices(self.shape[1:])
        pixels = np.stack((uu, vv), axis=-1).reshape(-1, 2) * stride + (stride - 1) / 2
        refs, counts = [], []
        distances = np.arange(0.8, 61, CELL * 0.45, dtype=np.float32)
        for name in CAMERAS:
            model = np.asarray(models[name])
            cam = model[[6, 7, 4]]
            p = (pixels - [319.5, 207.5]) / model[0]
            dirs = np.column_stack((p, 1 - model[5] * (p * p).sum(1))) @ basis(*model[1:4])
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            for start in range(0, len(dirs), 1024):
                xyz = (cam.astype('f') + dirs[start:start+1024].astype('f')[:, None, :] *
                       distances[None, :, None])
                x, y, z = np.moveaxis(xyz, -1, 0)
                col = np.floor((40 + x) / CELL).astype('i')
                row = np.floor((40 - y) / CELL).astype('i')
                layer = np.floor((1 + z) / CELL).astype('i')
                indices = (row * SIDE + col) * 16 + layer
                valid = ((row >= 0) & (row < SIDE) & (col >= 0) & (col < SIDE) &
                         (layer >= 0) & (layer < 16) &
                         ((np.abs(x) > 1.15) | (np.abs(y) > 2.65)))
                keep = valid.copy()
                keep[:, 1:] &= (~valid[:, :-1]) | (indices[:, 1:] != indices[:, :-1])
                # Terminate each row with a separate free sentinel, even when empty.
                keep = np.column_stack((keep, np.ones(len(x), bool)))
                padded = np.column_stack((indices, np.full(len(x), SIDE * SIDE * 16, np.int32)))
                refs.append(padded[keep])
                counts.append(keep.sum(1))
        self.indices = np.concatenate(refs)
        self.ranges = np.r_[0, np.cumsum(np.concatenate(counts))[:-1]]
        self.hits = np.arange(len(self.indices), dtype=np.int32)
        self.cars = np.isin(np.arange(18), VEHICLES)
        self.pixels = pixels.astype(int)

    def trace(self, labels):
        if labels.shape != (SIDE, SIDE, 16):
            raise ValueError('unexpected voxel tensor')
        values = np.concatenate((labels.ravel(), np.array([17], np.uint8)))[self.indices]
        offsets = np.minimum.reduceat(np.where(values < 17, self.hits, len(values)), self.ranges)
        first = np.full(len(offsets), 17, np.uint8)
        good = offsets < len(values)
        first[good] = values[offsets[good]]
        indices = np.full(len(offsets), -1, np.int32)
        indices[good] = self.indices[offsets[good]]
        return first.reshape(self.shape), indices.reshape(self.shape)

    def vehicle_pixels(self, labels, supported=None):
        """Classify the first visible surface, optionally using the map's FOV mask."""
        kind, voxel = self.trace(labels)
        pixels = self.cars[kind]
        if supported is not None:
            pixels &= (voxel >= 0) & supported.ravel()[np.maximum(voxel, 0) // 16]
        return pixels

    def render(self, labels):
        return self.trace(labels)[0]
