"""Pack the calibrated M0 pipeline into one fixed-rig ONNX graph.

A ray contributes to one cell. Group destination cells by similar numbers
of incoming samples so that a few extreme cells do not set the padding cost
of the entire map. All six views and both CNNs stay on the same device.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hw4_fixed_calibration import RIG_PATH
from hw4_occ_network import modules
from hw4_occ_rig import MEAN, STD, Rig


def groups(rig):
    counts = np.diff(rig.lookup.indptr)
    limit, start = 1, 1
    inverse = np.zeros(len(counts), np.int32)
    if not np.any(counts):
        raise ValueError('no calibrated rays')
    while limit <= 2 * counts.max():
        dest = np.flatnonzero((counts > limit / 2) & (counts <= limit))
        limit *= 2
        if not len(dest):
            continue
        width = int(counts[dest].max())
        slots = rig.lookup.indptr[dest, None] + np.arange(width)
        keep = slots < rig.lookup.indptr[dest + 1, None]
        slots = np.where(keep, slots, 0)
        depth = rig.indices[slots]
        pixels = rig.lookup.indices[slots]
        inverse[dest] = np.arange(start, start + len(dest))
        start += len(dest)
        yield depth, pixels, keep, inverse


class Bucket(nn.Module):
    def __init__(self, depth, pixels, keep):
        super().__init__()
        self.register_buffer('depth', torch.as_tensor(depth, dtype=torch.int))
        self.register_buffer('pixels', torch.as_tensor(pixels, dtype=torch.int))
        self.register_buffer('keep', torch.as_tensor(keep, dtype=torch.float32))

    def forward(self, depth, feat):
        weight = depth[self.depth] * self.keep
        return (weight.unsqueeze(-1) * feat[self.pixels]).sum(1)


class Pool(nn.Module):
    def __init__(self, rig):
        super().__init__()
        self.parts = nn.ModuleList()
        for depth, pix, keep, grid in groups(rig):
            self.parts.append(Bucket(depth, pix, keep))
        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.int))
        self.register_buffer('zero', torch.zeros(1, 64))

    def forward(self, depth, feat, active):
        depth = (depth * active.reshape(6, 1, 1, 1)).reshape(-1)
        feat = feat.permute(0, 2, 3, 1).reshape(-1, 64)
        values = torch.cat([self.zero] + [m(depth, feat) for m in self.parts], dim=0)
        return values[self.grid].T.reshape(1, 64, 200, 200)


class Packed(nn.Module):
    def __init__(self, checkpoint, rig):
        super().__init__()
        self.images, self.volume = modules(checkpoint)
        self.lift = Pool(rig)
        self.register_buffer('mean', torch.tensor(MEAN))
        self.register_buffer('std', torch.tensor(STD))

    def forward(self, pixels, active):
        x = ((pixels.float() - self.mean) / self.std).permute(0, 3, 1, 2)
        depth, feat = self.images(x)
        return self.volume(self.lift(depth, feat, active))


def main():
    import onnx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--profile', default='mixed', choices=['matched', 'native', 'wide', 'scaled', 'mixed'])
    parser.add_argument('--half', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    rig = Rig(json.loads(RIG_PATH.read_text(encoding='utf-8'))['models'], args.profile)
    model = Packed(args.checkpoint, rig).eval()
    args.folder.mkdir(exist_ok=True, parents=True)
    path = args.folder / (args.profile + '-fp32.onnx')
    # No dynamic axes. Changing any calibration requires exporting a new graph.
    with torch.inference_mode():
        inputs = (torch.zeros((6, 256, 704, 3), dtype=torch.uint8), torch.ones(6))
        torch.onnx.export(model, inputs, str(path), input_names=['pixels', 'active'],
                          output_names=['labels', 'vehicle', 'empty'], opset_version=17, dynamo=False)
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {'hw4_pool': rig.signature(), 'hw4_precision': 'fp32'})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    print(path.name, path.stat().st_size)
    if args.half:
        from onnxruntime.transformers.float16 import convert_float_to_float16
        reduced = convert_float_to_float16(graph, keep_io_types=True)
        onnx.helper.set_model_props(reduced, {'hw4_pool': rig.signature(), 'hw4_precision': 'fp16'})
        target = args.folder / (args.profile + '-fp16.onnx')
        onnx.save(reduced, target)
        print(target.name, target.stat().st_size)


if __name__ == '__main__':
    main()
