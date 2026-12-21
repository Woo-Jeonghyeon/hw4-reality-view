"""Export private same-angle images for the six source cameras in joint_fit.html.

Run with the occupancy replay record, exposure-aligned tracking JS, and optionally
the verified BGR packet cache. The tracking data supplies the exact camera stamps.
No labels, poses or other rendered pixels are mixed into the source images.
"""
import argparse
import base64
from contextlib import closing
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from calibrate_hw4_road import basis
from export_hw4_occ import validate
from export_hw4_occupancy_cameras import camera_inputs
from hw4_camera_clock import CAMERAS
from hw4_fixed_calibration import physical_models
from hw4_frame_tracking import project

WIDTH, HEIGHT = 640, 360
# Preserve the original three rectilinear views. Use a centred, high-coverage
# rectilinear crop for the other lenses (the full rear fisheye is not pinhole).
FOCAL = dict(front=705, left_pillar=369, right_pillar=366,
             left_repeater=368, back=120, right_repeater=368)
GROUP = 30
QUALITY = 93


def rectification(name, model):
    """Use the physical camera centre and orientation, without the chase road warp."""
    focal = FOCAL[name]
    right, down, forward = axes = basis(*model[1:4])
    eye = model[[6, 7, 4]]
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    rays = np.stack(((x - (WIDTH - 1) / 2) / focal,
                     (y - (HEIGHT - 1) / 2) / focal,
                     np.ones_like(x)), axis=-1)
    pixels, z = project(model, eye + rays @ axes)
    if not (np.all(z > 0) and np.all((pixels >= 0) & (pixels <= [639, 415]))):
        raise ValueError(f'{name} view exceeds source support')
    # Invert the raw lens warp on every target sample. This validates the
    # convention and half-pixel centres, not the accuracy of the calibration.
    uv = (pixels - [319.5, 207.5]) / model[0]
    test = uv / (1 - model[5] * (uv * uv).sum(-1, keepdims=True))
    max_error = np.max(np.abs(test - rays[..., :2])) * focal
    if max_error > 1e-6:
        raise ValueError(f'{name} round-trip error {max_error:.3g}px')
    rig = dict(eye=eye.tolist(), r=right.tolist(), u=(-down).tolist(),
               f=forward.tolist(), focal=float(focal))
    return rig, pixels.astype(np.float32)


def metadata(record, tracks):
    validate(record)
    if (any(record[k] != tracks[k] for k in ('seq', 'rig', 'offsets'))
            or len(tracks['seq']) != len(tracks['stamps'])
            or tracks['fps'] != GROUP or tracks['hz'] != 36):
        raise ValueError('different source calibration, stamps or timing')
    for seq, stamps in zip(tracks['seq'], tracks['stamps']):
        if any(stamps[name] not in (None, seq + record['offsets'][name]) for name in CAMERAS):
            raise ValueError(f'inconsistent camera clock at reference stamp {seq}')
    data = dict(version=1, group=GROUP, quality=QUALITY, rig=tracks['rig'],
                capture=tracks['capture'], offsets=tracks['offsets'], seq=tracks['seq'])
    setup = json.dumps([data, FOCAL, record['digests']], sort_keys=True)
    data['key'] = hashlib.sha256(setup.encode()).hexdigest()[:24]
    return data


def export(folder, pair, packets, output):
    record = json.loads((folder / 'record.json').read_text(encoding='ascii'))
    tracks = json.loads(pair.read_text(encoding='utf-8').strip()
                        .removeprefix('window.hw4MotionFit=').rstrip(';'))
    manifest = metadata(record, tracks)
    output.mkdir(exist_ok=True, parents=True)
    rig, maps = {}, {}
    chunk = {cam: [] for cam in CAMERAS}
    for cam, model in physical_models().items():
        rig[cam], maps[cam] = rectification(cam, model)
    # Independent JPEG frames give deterministic local seek and avoid a
    # six-camera video decoder on every frame. A missing image stays missing.
    count = {cam: 0 for cam in CAMERAS}
    with closing(camera_inputs(record, packets)) as source:
        for k in range(len(record['seq'])):
            images = next(source)
            start = k // GROUP * GROUP
            for name, raw in zip(CAMERAS, images):
                encoded = None
                valid = tracks['stamps'][k][name] is not None
                if valid != bool(np.any(raw)):
                    raise ValueError(f'visibility mismatch for {name} at {k}')
                if valid:
                    image = cv2.remap(raw, maps[name], None, cv2.INTER_LINEAR)
                    ok, blob = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
                    if not ok:
                        raise RuntimeError(f'failed to encode {name} at {k}')
                    encoded = base64.b64encode(blob).decode('ascii')
                    count[name] += 1
                chunk[name].append(encoded)
                if len(chunk[name]) == GROUP or k + 1 == len(record['seq']):
                    payload = json.dumps([manifest['key'], name, start, chunk[name]], separators=(',', ':'))
                    # Script nodes are loaded by file:// and discarded after decoding.
                    (output / f'{name}_{start}.js').write_text(
                        'window.hw4SourceChunk=' + payload + ';\n', encoding='ascii')
                    chunk[name].clear()
    manifest['available'] = count
    (output / 'index.js').write_text('window.sourceRig=' + json.dumps(rig) +
                                     ';\nwindow.hw4SourceIndex=' + json.dumps(manifest) + ';\n',
                                     encoding='ascii')
    print('Rectified, clock-aligned camera exposures', count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='occupancy run with the verified record.json')
    parser.add_argument('pair', type=Path, help='causal_vehicle_data.js')
    parser.add_argument('--packets', type=Path, help='optional verified BGR cache')
    parser.add_argument('--output', type=Path, required=True, help='private source_cameras directory')
    args = parser.parse_args()
    export(args.folder, args.pair, args.packets, args.output)
