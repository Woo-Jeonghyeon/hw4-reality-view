"""Standalone inference graph for the single-exposure FlashOCC M0 checkpoint.

Reference architecture: Yzichen/FlashOCC, projects/configs/flashocc/
flashocc-r50-M0.py, revision 449dc79. This module implements only inference.
The caller supplies the published weights locally. Depth lifting and pooling
depend on the rig and run between these two graphs, outside ONNX.
"""

from pathlib import Path
import argparse
import hashlib

import torch
from torch import nn
import torch.nn.functional as F

M0_SHA256 = 'cb776378659af93c2e6968d89767e4c03b6d3720d11fc2071e57b8d5af1d1cd5'


def read_m0(path):
    with Path(path).open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != M0_SHA256:
            raise ValueError('expected the original M0 checkpoint')
        handle.seek(0)
        data = torch.load(handle, weights_only=True, map_location='cpu')
    state = data['state_dict']
    if len(state) != 430 or state['img_view_transformer.depth_net.weight'].shape[0] != 108:
        raise ValueError('wrong image or depth head')
    return state


class Blocks(nn.Module):
    """Build the fixed evaluation graph, folding each batch norm exactly once."""

    def __init__(self, state):
        super().__init__()
        self.ops = nn.ModuleDict()
        self.state = state

    def add(self, name, key, stride=1, norm=None):
        w = self.state.pop(key + '.weight').float()
        if w.ndim == 2:
            w = w[:, :, None, None]  # A linear map applied at every image location.
        out, inp, width, _ = w.shape
        bias = self.state.pop(key + '.bias', torch.zeros(out)).float()
        if norm:
            gain, offset, mean, var = [
                self.state.pop(norm + '.' + suffix).float()
                for suffix in ('weight', 'bias', 'running_mean', 'running_var')
            ]
            self.state.pop(norm + '.num_batches_tracked')
            scale = gain * torch.rsqrt(var + 1e-5)
            bias = offset + (bias - mean) * scale
            w = w * scale[:, None, None, None]
        layer = nn.Conv2d(inp, out, width, stride, width // 2, bias=True)
        layer.weight = nn.Parameter(w.contiguous(), requires_grad=False)
        layer.bias = nn.Parameter(bias.contiguous(), requires_grad=False)
        self.ops[name] = layer

    def stage(self, x, name, count, bottleneck):
        for i in range(count):
            p = name + str(i)
            residual = self.ops[p + 'skip'](x) if i == 0 else x
            x = self.ops[p + 'b'](F.relu(self.ops[p + 'a'](x)))
            if bottleneck:
                x = self.ops[p + 'c'](F.relu(x))
            x = F.relu(residual + x)
        return x


class Images(Blocks):
    """Six BGR images in, 44 optical-axis depth bins and 64 feature channels out."""

    def __init__(self, state):
        super().__init__(state)
        self.add('stem', 'img_backbone.conv1', 2, 'img_backbone.bn1')
        for level, count in enumerate((3, 4, 6, 3), 1):
            for i in range(count):
                prefix = f'img_backbone.layer{level}.{i}.'
                name = f'r{level}{i}'
                stride = 2 if level > 1 and i == 0 else 1
                self.add(name + 'a', prefix + 'conv1', 1, prefix + 'bn1')
                self.add(name + 'b', prefix + 'conv2', stride, prefix + 'bn2')
                self.add(name + 'c', prefix + 'conv3', 1, prefix + 'bn3')
                if i == 0:
                    self.add(name + 'skip', prefix + 'downsample.0', stride, prefix + 'downsample.1')
        self.add('c3', 'img_neck.lateral_convs.0.conv')
        self.add('c4', 'img_neck.lateral_convs.1.conv')
        self.add('pyramid', 'img_neck.fpn_convs.0.conv')
        self.add('lift', 'img_view_transformer.depth_net')

    def forward(self, images):
        ops = self.ops
        x = F.max_pool2d(F.relu(ops['stem'](images)), 3, 2, 1)
        x = self.stage(self.stage(x, 'r1', 3, True), 'r2', 4, True)
        middle = self.stage(x, 'r3', 6, True)
        deep = self.stage(middle, 'r4', 3, True)
        pyramid = ops['c3'](middle) + F.interpolate(ops['c4'](deep), scale_factor=2, mode='nearest')
        packed = ops['lift'](ops['pyramid'](pyramid))
        return packed[:, :44].softmax(dim=1), packed[:, 44:]


class Occupancy(Blocks):
    """BEV encoder and semantic head. Axes are left, forward, up, class."""

    def __init__(self, state):
        super().__init__(state)
        for level in range(3):
            for i in range(2):
                prefix = f'img_bev_encoder_backbone.layers.{level}.{i}.'
                name = f'b{level}{i}'
                self.add(name + 'a', prefix + 'conv1', 1 if i else 2, prefix + 'bn1')
                self.add(name + 'b', prefix + 'conv2', 1, prefix + 'bn2')
                if not i:
                    self.add(name + 'skip', prefix + 'downsample', 2)
        neck = 'img_bev_encoder_neck.'
        for stage, name in [('conv.0', 'merge'), ('conv.3', 'filter'), ('up2.1', 'refine')]:
            self.add(name, neck + stage, 1, neck + stage[:-1] + str(int(stage[-1]) + 1))
        self.add('channels', neck + 'up2.4')
        self.add('local', 'occ_head.final_conv.conv')
        self.add('expand', 'occ_head.predicter.0')
        self.add('classify', 'occ_head.predicter.2')

    def logits(self, bev):
        ops = self.ops
        fine = self.stage(bev, 'b0', 2, False)
        coarse = self.stage(self.stage(fine, 'b1', 2, False), 'b2', 2, False)
        up = F.interpolate(coarse, scale_factor=4, mode='bilinear', align_corners=True)
        x = F.relu(ops['merge'](torch.cat([fine, up], 1)))
        x = F.interpolate(F.relu(ops['filter'](x)), scale_factor=2, mode='bilinear', align_corners=True)
        x = ops['channels'](F.relu(ops['refine'](x)))
        x = F.relu(ops['local'](x))
        x = ops['classify'](F.softplus(ops['expand'](x)))
        return x.reshape(1, 16, 18, 200, 200).permute(0, 3, 4, 1, 2)[0]

    def forward(self, bev):
        scores = self.logits(bev)
        probability = scores.softmax(dim=-1)
        # Occ3D nuScenes classes bus, car, construction vehicle, trailer and truck.
        vehicles = (probability[..., 3:6].sum(-1) + probability[..., 9:11].sum(-1))
        return scores.argmax(-1).to(torch.int32), vehicles.amax(-1), probability[..., 17].amin(-1)


def modules(checkpoint):
    tensors = read_m0(checkpoint)
    image, bev = Images(tensors).eval(), Occupancy(tensors).eval()
    if tensors:
        raise ValueError(f'unused checkpoint tensors: {list(tensors)[:5]}')
    return image, bev


def export(checkpoint, folder, batch):
    if batch not in (1, 2, 3, 6):
        raise ValueError('camera batch must divide six')
    torch.set_num_threads(2)
    folder.mkdir(parents=True, exist_ok=True)
    image, bev = modules(checkpoint)
    paths = [
        (image, torch.zeros(batch, 3, 256, 704), f'images-{batch}', ['depth', 'features']),
        (bev, torch.zeros(1, 64, 200, 200), 'occupancy', ['labels', 'vehicle', 'empty']),
    ]
    with torch.inference_mode():
        for model, sample, name, outputs in paths:
            path = folder / f'{name}.onnx'
            torch.onnx.export(model, (sample,), str(path), input_names=['input'],
                              output_names=outputs, opset_version=17, dynamo=False)
            print(name, path.stat().st_size, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--batch', type=int, default=6)
    args = parser.parse_args()
    export(args.checkpoint, args.folder, args.batch)
