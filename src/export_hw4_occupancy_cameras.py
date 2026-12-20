"""Optional private camera strips for comparing silhouettes. Never sync the output."""

import argparse
import base64
from contextlib import closing
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from export_hw4_occ import cached, decoded
from hw4_camera_clock import CAMERAS
from hw4_fixed_calibration import RIG_PATH
from hw4_occ_report import Run
from hw4_occ_surface import RayTable
from hw4_occupancy_eval import matched_views

SHOWN = ('left_pillar', 'front', 'right_pillar')
W, H = 448, 210
A, B, BOTH = (254, 174, 87), (43, 142, 253), (241, 251, 234)  # BGR


def encode(suffix, image, params):
    ok, blob = cv2.imencode(suffix, image, params)
    if not ok:
        raise ValueError('frame encoding failed')
    return base64.b64encode(blob).decode('ascii')


def camera_inputs(record, packets):
    if packets is not None:
        yield from cached(packets, record)
        return
    # A strip can be regenerated from the recording without a second full BGR cache.
    from hw4_traffic_masks import camera_readers
    streams = camera_readers()
    try:
        with closing(decoded(streams, record, workers=3)) as feed:
            for k, frame in enumerate(feed):
                if hashlib.sha256(frame).hexdigest() != record['digests'][k]:
                    raise ValueError(f'camera group differs from inference at {k}')
                yield frame
    finally:
        for reader in streams.values():
            reader.cap.release()


def camera_frames(run, packets, masks, table):
    with closing(camera_inputs(run.record, packets)) as source, gzip.open(masks, 'rt', encoding='utf-8') as f:
        meta = json.loads(next(f))
        if meta['rig'] != run.record['rig'] or meta['capture_sha256'] != run.tracks['capture']:
            raise ValueError('camera run mismatch')
        for k in range(len(run.seq)):
            group, items = json.loads(next(f))
            valid = matched_views(run.record, run.active, k, group)
            frames = next(source)
            visible, _ = run.masks(k)
            occupied = table.vehicle_pixels(run.labels[k], visible)
            photos, overlays = [], []
            for name in SHOWN:
                index = CAMERAS.index(name)
                image = frames[index]
                b = occupied[index] & valid[index]
                b = cv2.resize(np.uint8(b), (640, 416), interpolation=cv2.INTER_NEAREST)
                a = np.zeros((416, 640), np.uint8)
                for det in (items[name] if valid[index] else []):
                    if det['cls'] in (2, 5, 7) and len(det['poly']) >= 3:
                        cv2.fillPoly(a, [np.int32(det['poly'])], 1)
                photo = cv2.resize(image[58:358], (W, H), interpolation=cv2.INTER_AREA)
                code = cv2.resize((a + 2 * b)[58:358], (W, H), interpolation=cv2.INTER_NEAREST)
                edge = cv2.morphologyEx(code, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                lut = np.array([(0, 0, 0), A, B, BOTH], np.uint8)
                overlay = np.dstack((lut[code], np.uint8(np.where(code, np.where(edge, 222, 120), 0))))
                photos.append(photo)
                overlays.append(overlay)
            yield [encode('.jpg', np.vstack(photos), [cv2.IMWRITE_JPEG_QUALITY, 85]),
                   encode('.png', np.vstack(overlays), [cv2.IMWRITE_PNG_COMPRESSION, 3])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('pair', type=Path)
    parser.add_argument('--packets', type=Path, help='optional verified BGR cache for the same interval')
    parser.add_argument('--masks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = Run(args.folder, args.pair)
    models = json.loads(RIG_PATH.read_text(encoding='utf-8'))['models']
    table = RayTable(models)
    cv2.setNumThreads(2)
    meta = dict(schema=1, width=W, height=H, order=SHOWN, seq=run.seq,
                capture=run.tracks['capture'], rig=run.record['rig'], models=run.record['models'],
                profile=run.record['profile'], offsets=run.record['offsets'],
                active=run.active[:, [CAMERAS.index(c) for c in SHOWN]].tolist())
    tmp = args.output.with_suffix('.tmp')
    with tmp.open('w', encoding='ascii') as out:
        out.write('window.hw4OccCameras=' + json.dumps(meta)[:-1] + ',"frames":[')
        for k, packet in enumerate(camera_frames(run, args.packets, args.masks, table)):
            if k:
                out.write(',\n')
            out.write(json.dumps(packet))
        out.write(']};')
    tmp.replace(args.output)
    with args.output.open('rb') as f:
        print(len(run.seq), args.output.stat().st_size, hashlib.file_digest(f, 'sha256').hexdigest())


if __name__ == '__main__':
    main()
