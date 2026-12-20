"""Calibrated six-camera lifting for the M0 BEV and voxel heads.

HW4 local coordinates are (right, forward, up). Array [row, column] returned
by the runner is a top-down map, with forward at the top and right to the
right. It covers exactly the 80 m square seen by the checkpoint.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix

from calibrate_hw4_road import basis
from hw4_camera_clock import CAMERAS
from hw4_frame_tracking import project

SIDE = 200
CELL = 0.4
HEIGHT, WIDTH = 256, 704
FB_H, FB_W = 16, 44
DEPTHS = np.arange(1, 45, dtype=np.float64)
VEHICLES = (3, 4, 5, 9, 10)
# The training loader reads PIL RGB and applies mmcv's channel interchange.
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def grid_xy():
    row, col = np.indices((SIDE, SIDE), dtype=np.float32)
    return CELL * np.stack((col - 99.5, 99.5 - row), axis=-1)


def to_pixel(xy):
    return np.asarray(xy) * [1.0 / CELL, -1.0 / CELL] + 99.5


def to_metric(uv):
    return (np.asarray(uv) - 99.5) * [CELL, -CELL]


def virtual_intrinsics(name, model, profile):
    # Keep the true optical centres. Vary the ray sampling, never the rig.
    if profile in ('wide', 'scaled', 'mixed'):
        focal = 450.0 if name != 'back' else 315.0
    elif profile == 'matched':
        focal = 560.0 if name != 'back' else 360.0
    elif profile == 'native':
        focal = max(320.0, 1.08 * float(model[0]))
    else:
        raise ValueError('unknown sampling profile')
    return focal, 351.5, 64.0


class Lens:
    def __init__(self, name, source, profile):
        self.model = np.asarray(source, dtype=np.float64)
        self.center = self.model[[6, 7, 4]]
        self.focal, self.cx, self.cy = virtual_intrinsics(name, self.model, profile)
        # The image tower receives no intrinsics. Test a first-order pinhole
        # size correction for the wider crop in a distinct, opt-in profile.
        nominal = 360.0 if name == 'back' else 560.0
        rescale = profile == 'scaled' or (profile == 'mixed' and name != 'front')
        self.depth_scale = self.focal / nominal if rescale else 1.0
        self.frame = basis(self.model[1], 0.0, 0.0)
        v, u = np.indices((HEIGHT, WIDTH), dtype=np.float64)
        mapping, valid = self.sample(u, v)
        self.valid = valid
        self.maps = cv2.convertMaps(np.where(valid[..., None], mapping, -10).astype('f'),
                                    None, cv2.CV_16SC2)
        x, y = np.meshgrid(np.linspace(0, WIDTH - 1, FB_W), np.linspace(0, HEIGHT - 1, FB_H))
        _, support = self.sample(x, y)
        self.keep = support
        self.rays = self.direction(x, y)

    def direction(self, u, v):
        q = np.stack(((u - self.cx) / self.focal, (v - self.cy) / self.focal,
                      np.ones_like(u)), axis=-1)
        return q @ self.frame

    def sample(self, u, v):
        ray = self.direction(u, v)
        uv, z = project(self.model, self.center + ray)
        inside = (uv[..., 0] >= 0) & (uv[..., 0] < 639) & (uv[..., 1] >= 0) & (uv[..., 1] < 415)
        return uv, inside & (z > 0.0)

    def image(self, bgr):
        if bgr.shape != (416, 640, 3) or bgr.dtype != np.uint8:
            raise ValueError('expected decoded BGR HW4 image')
        return cv2.remap(bgr, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(124, 116, 104))


class Rig:
    def __init__(self, models, profile='matched'):
        if set(models) != set(CAMERAS):
            raise ValueError('need all six calibrated cameras')
        self.lenses = [Lens(c, models[c], profile) for c in CAMERAS]
        self.profile = profile
        points = np.stack([lens.center + lens.rays[None] * (DEPTHS * lens.depth_scale)[:, None, None, None]
                           for lens in self.lenses])
        x, y, z = points.transpose(4, 0, 1, 2, 3)
        # The training BEV tensor uses columns along forward, rows along left.
        # Match the reference conversion to signed long (truncation toward zero).
        cols = np.trunc((y + 40.0) / CELL).astype(np.int32)
        rows = np.trunc((40.0 - x) / CELL).astype(np.int32)
        z_index = np.trunc((z + 1.0) / 6.4).astype(np.int32)
        observed = np.stack([lens.keep for lens in self.lenses])[:, None]
        ok = observed & (z_index == 0) & (cols >= 0) & (cols < SIDE) & (rows >= 0) & (rows < SIDE)
        dest = SIDE * rows + cols
        self.indices = np.flatnonzero(ok)
        self.indices = self.indices[np.argsort(dest.ravel()[self.indices], kind='stable')]
        unique = len(CAMERAS) * FB_H * FB_W
        pixels = np.arange(unique, dtype=np.int32).reshape(len(CAMERAS), 1, FB_H, FB_W)
        from_pixel = np.broadcast_to(pixels, dest.shape).ravel()[self.indices]
        bins = np.bincount(dest.ravel()[self.indices], minlength=SIDE * SIDE)
        ptr = np.r_[0, bins.cumsum()].astype(np.int32)
        self.lookup = csr_matrix((np.zeros(len(self.indices), np.float32), from_pixel, ptr),
                                 shape=(SIDE * SIDE, unique))
        self.coverage = self.visible_cells()

    def visible_cells(self):
        """Bit mask of real camera support near vehicle height, independent of logits."""
        xy = grid_xy()
        result = np.zeros(xy.shape[:2], np.uint8)
        for i, lens in enumerate(self.lenses):
            for height in (0.25, 0.85, 1.35):
                p = np.dstack((xy, np.full_like(xy[..., 0], height)))
                q = (p - lens.center) @ lens.frame.T
                depth = q[..., 2]
                u = q[..., 0] * lens.focal / np.maximum(depth, 0.01) + lens.cx
                v = q[..., 1] * lens.focal / np.maximum(depth, 0.01) + lens.cy
                hit = (u >= 0) & (v >= 0) & (u < WIDTH) & (v < HEIGHT)
                good = np.zeros_like(hit)
                good[hit] = lens.valid[v[hit].astype(int), u[hit].astype(int)]
                result[good & (depth >= lens.depth_scale) & (depth < 45.0 * lens.depth_scale)] |= (1 << i)
        return result

    def signature(self):
        """Bind a static pooling graph to the exact ordered rays and target cells."""
        tag = hashlib.sha256(self.profile.encode('ascii'))
        for lens in self.lenses:
            tag.update(np.asarray(lens.model, dtype='<f8').tobytes())
        for array in (self.indices, self.lookup.indices, self.lookup.indptr):
            tag.update(np.asarray(array, dtype='<i8').tobytes())
        tag.update(self.coverage.tobytes())
        return tag.hexdigest()

    def rectify(self, images):
        if np.shape(images) != (6, 416, 640, 3):
            raise ValueError('camera order must match hw4_camera_clock.CAMERAS')
        return np.stack([lens.image(im) for lens, im in zip(self.lenses, images, strict=True)])

    def normalize(self, images):
        views = self.rectify(images)
        x = views.transpose(0, 3, 1, 2).astype(np.float32, order='C')
        x -= MEAN[None, :, None, None]
        x /= STD[None, :, None, None]
        return x

    def pool(self, depth, features):
        if depth.shape != (6, 44, 16, 44) or features.shape != (6, 64, 16, 44):
            raise ValueError('unexpected depth or feature map')
        self.lookup.data[:] = depth.ravel()[self.indices]
        feat = features.transpose(0, 2, 3, 1).reshape(-1, 64)
        bev = self.lookup @ feat
        return np.ascontiguousarray(bev.T.reshape(1, 64, SIDE, SIDE))


def session(path, device):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.inter_op_num_threads = 1
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    providers = ['CPUExecutionProvider']
    if device is not None:
        if 'DmlExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('install ONNX Runtime DirectML or choose CPU explicitly')
        opt.enable_mem_pattern = False
        providers.insert(0, ('DmlExecutionProvider', {'device_id': device}))
    net = ort.InferenceSession(str(path), sess_options=opt, providers=providers)
    if device is not None and net.get_providers()[0] != 'DmlExecutionProvider':
        raise RuntimeError('requested accelerator unavailable')
    return net


class Runner:
    def __init__(self, folder, device=None, batch=6):
        if batch not in (1, 2, 3, 6):
            raise ValueError('expected a batch size dividing six')
        self.batch = batch
        self.images = session(Path(folder) / f'images-{batch}.onnx', device)
        self.volume = session(Path(folder) / 'occupancy.onnx', device)

    def encode(self, inputs):
        chunks = [self.images.run(None, {'input': part})
                  for part in np.split(inputs, 6 // self.batch)]
        return tuple(np.concatenate(a, axis=0) for a in zip(*chunks))

    def decode(self, features):
        outputs = self.volume.run(None, {'input': features})
        return presentation(outputs)


def presentation(outputs):
    """Transpose left, forward to image row, column for display and motion."""
    return tuple(np.ascontiguousarray(q.swapaxes(0, 1)[::-1, ::-1]) for q in outputs)


class PackedRunner:
    def __init__(self, path, device, rig):
        self.net = session(path, device)
        tag = self.net.get_modelmeta().custom_metadata_map
        if tag.get('hw4_pool') != rig.signature():
            raise ValueError('this graph belongs to a different camera rig or projection')
        self.precision = tag['hw4_precision']

    def predict(self, pixels, active):
        inputs = {'pixels': pixels, 'active': np.float32(active)}
        return presentation(self.net.run(None, inputs))
