"""Independent 2D consistency checks for HW4 occupancy. No detection is used in the model."""

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from hw4_camera_clock import CAMERAS
from hw4_fixed_calibration import RIG_PATH
from hw4_occ_flow import support
from hw4_occ_surface import RayTable


class MaskScore(RayTable):
    def observations(self, masks):
        result = np.zeros(self.shape, bool)
        x, y = self.pixels.T
        image = np.zeros((416, 640), np.uint8)
        for i, name in enumerate(CAMERAS):
            image.fill(0)
            for item in masks[name]:
                if item['cls'] not in (2, 5, 7) or len(item['poly']) < 3:
                    continue
                cv2.fillPoly(image, [np.int32(item['poly'])], 1)
            result[i] = image[y, x].reshape(self.shape[1:]) != 0
        return result

    def compare(self, labels, masks, visible=None):
        pred = self.vehicle_pixels(labels, visible)
        observed = self.observations(masks)
        return np.stack([pixels.sum(axis=(1, 2)) for pixels in (pred & observed, pred, observed)],
                        axis=1)


def matched_views(record, active, i, group):
    """Exclude absent views only if both the clock and the inference packet agree."""
    seq, cameras, digest = group
    if (seq != record['seq'][i] or
            ('digests' in record and digest != record['digests'][i])):
        raise ValueError('unsynchronized images')
    for j, camera in enumerate(CAMERAS):
        expected = seq + record['offsets'][camera] if active[i, j] else None
        if cameras[camera] != expected:
            raise ValueError(f'unsynchronized {camera} at {seq}')
    return active[i]


def score(folder, masks, table, viewer_mask=False):
    record = json.loads((folder / 'record.json').read_text())
    labels = np.load(folder / 'labels.npy', mmap_mode='r')
    active = np.load(folder / 'active.npy', mmap_mode='r')
    coverage = np.load(folder / 'coverage.npy') if viewer_mask else None
    if tuple(record['order']) != tuple(CAMERAS) or active.shape != (len(labels), len(CAMERAS)):
        raise ValueError('mismatched camera layout')
    if len(labels) != len(record['seq']):
        raise ValueError('mismatched sample count')
    rows = []
    with gzip.open(masks, 'rt', encoding='utf-8') as f:
        meta = json.loads(next(f))
        if meta['rig'] != record['rig']:
            raise ValueError('rig mismatch')
        for i in range(len(labels)):
            group, detections = json.loads(next(f))
            valid = matched_views(record, active, i, group)
            observed = {c: detections[c] if valid[j] else [] for j, c in enumerate(CAMERAS)}
            visible = support(coverage, valid) if viewer_mask else None
            counts = table.compare(labels[i], observed, visible)
            counts[~valid] = 0
            rows.append(counts)
    return np.asarray(rows)


def iou(totals):
    common, detected, segmented = np.moveaxis(np.asarray(totals), -1, 0)
    return common / np.maximum(1, detected + segmented - common)


def disagreement(cars, cells, masks, minimum=64):
    """Review only. Mark large components with weak camera-mask support.

    Consider components per exposure, never vehicle IDs. Allow a one-sample
    offset in every view before flagging weak agreement. Retain exact counts.
    """
    n, parts = cv2.connectedComponents(cars.astype(np.uint8), connectivity=8)
    rays = np.where(cells >= 0, parts.ravel()[np.maximum(0, cells)], 0)
    footprint = np.stack([np.bincount(r.ravel(), minlength=n) for r in rays])
    near = np.stack([cv2.dilate(m.astype('u1'), np.ones((3, 3), np.uint8)) for m in masks])
    matched = np.bincount(rays[near != 0], minlength=n)
    exact = np.bincount(rays[masks != 0], minlength=n)
    samples = footprint.sum(0)
    large = footprint.max(0) >= minimum
    large[0] = False
    # 10% is an inspection threshold only. Do not edit B, even if the masks
    # don't intersect. One car can be missed by all detectors simultaneously.
    weak = np.flatnonzero(large & (10 * matched < samples))
    return [int(np.count_nonzero(large)), [
        [int(exact[i]), int(matched[i]), int(samples[i]), np.flatnonzero(parts == i).tolist()]
        for i in weak]]


def audit(run, masks):
    """Post-inference display diagnostic. No label or motion estimate is mutated."""
    from hw4_occ_flow import VEHICLE
    rig = json.loads(RIG_PATH.read_text(encoding='utf-8'))['models']
    table = MaskScore(rig, stride=8)
    cards = []
    with gzip.open(masks, 'rt', encoding='utf-8') as f:
        meta = json.loads(next(f))
        if meta['rig'] != run.record['rig'] or meta['capture_sha256'] != run.tracks['capture']:
            raise ValueError('camera run mismatch')
        for k in range(len(run.seq)):
            group, items = json.loads(next(f))
            valid = matched_views(run.record, run.active, k, group)
            observed = table.observations({c: items[c] if valid[j] else []
                                           for j, c in enumerate(CAMERAS)})
            _, cars = run.masks(k)
            kind, flat = table.trace(run.labels[k])
            cell = np.where(VEHICLE[kind] & valid[:, None, None], flat // 16, -1)
            cards.append(disagreement(cars, cell, observed))
    return cards


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--masks', type=Path, required=True)
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--viewer-mask', action='store_true',
                   help='apply the same field-of-view support to B as in the comparison panel')
    p.add_argument('folders', nargs='+', type=Path)
    args = p.parse_args()
    table = MaskScore(json.loads(RIG_PATH.read_text(encoding='utf-8'))['models'], args.stride)
    for folder in args.folders:
        counts = score(folder, args.masks, table, args.viewer_mask)
        suffix = '-viewer' if args.viewer_mask else ''
        np.save(folder / f'ray-counts-{args.stride}{suffix}.npy', counts)
        print(folder.name, 'per camera', np.round(iou(counts.sum(0)), 4),
              'pooled', round(float(iou(counts.sum((0, 1)))), 4), flush=True)


if __name__ == '__main__':
    main()
