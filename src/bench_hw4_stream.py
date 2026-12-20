"""Measure sequential HW4 image-to-pose latency with no detection cache.

Requires the private camera recordings, calibrated rig, pre-roll clock
report, telemetry, playback timestamps and ONNX detectors. The optional
reference file is read only after the last vehicle estimate. This benchmark
does not render, load a Gaussian scene or generate vehicle textures.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

# Configure the DirectML runtime before importing tracking dependencies.
from hw4_detection_audit import cv2
from export_hw4_aligned import AlignedVehicles, Segmenter, encode, exposures
from hw4_camera_clock import CAMERAS, fingerprint, verify
from hw4_causal_motion import CausalMotion
from hw4_ego_dynamics import EgoClock
from hw4_live_vehicles import CALIBRATION, MODELS, Replay

STAGES = ('decode_ego', 'detect', 'associate', 'baseline', 'motion', 'total')


def timing(rows, warmup):
    ms = np.asarray(rows, dtype=float) * 1000.0
    if ms.ndim != 2 or ms.shape[1] != len(STAGES) or not 0 <= warmup < len(ms):
        raise ValueError('need measured samples following warm-up')
    if not np.all(np.isfinite(ms)) or np.any(ms < 0):
        raise ValueError('invalid measurement')
    p50, p95 = np.percentile(ms[warmup:], [50, 95], axis=0)
    return dict(
        ticks=len(ms),
        cold_ms=round(float(ms[0, -1]), 3),
        processing_s=round(float(ms[:, -1].sum()) / 1000.0, 3),
        warmup=warmup,
        p50_ms=dict(zip(STAGES, p50.round(3))),
        p95_ms=dict(zip(STAGES, p95.round(3))),
    )


def measure(replay, config, device):
    seq = replay.frames
    if not seq or any(b <= a for a, b in zip(seq, seq[1:])):
        raise ValueError('expected increasing playback timestamps')
    # Use only the playback timestamps. Replace the recorded pose array
    # before association. Each new pose is integrated from the ego stream.
    replay.ego = [None] * len(seq)
    run = AlignedVehicles(MODELS, adaptive=True)
    motion = CausalMotion(MODELS, 36)
    clock = EgoClock.recording(seq)
    outputs, times = [], []
    with Segmenter(None, config, device) as detector:
        for k, stamp in enumerate(seq):
            start = perf_counter()
            ego = clock.advance(stamp)
            pose = ego.pose()
            if not k:
                origin = pose[:2].copy()
            pose[:2] -= origin
            replay.ego[k] = pose
            images, sources = exposures(replay.streams, stamp, config['offsets'])
            decoded = perf_counter()
            masks = detector.masks(stamp, sources, images)
            inferred = perf_counter()
            packet = replay.step(k, masks, images=images)
            grouped = perf_counter()
            dt = max(0.0, k / 30.0 - (stamp - seq[0]) / 36.0)
            base = run.step(packet, masks, images, ego, dt)
            filtered = perf_counter()
            result = motion.step(ego, dt, base, packet['image_tracks'], run.bodies)
            end = perf_counter()
            times.append((decoded - start, inferred - decoded, grouped - inferred,
                          filtered - grouped, end - filtered, end - start))
            outputs.append(result)
    return times, outputs


def verify_poses(reference, seq, outputs):
    text = reference.read_text(encoding='ascii').strip()
    key = 'window.hw4MotionFit='
    if not text.startswith(key) or not text.endswith(';'):
        raise ValueError('expected a viewer motion export')
    doc = json.loads(text[len(key):-1])
    expected = doc['fit']['frames']
    if doc['seq'][:len(seq)] != seq or len(outputs) != len(seq) or len(expected) < len(seq):
        raise ValueError('different playback timestamps')
    for tick, rows in enumerate(outputs):
        if rows != expected[tick]:
            raise ValueError(f'first pose difference at tick {tick}')
    return len(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clock', type=Path, required=True)
    parser.add_argument('--verify', type=Path, help='Local causal_vehicle_data.js for comparison.')
    parser.add_argument('--device', type=int, required=True, help='DirectML adapter index.')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--warmup', type=int, default=10)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    report = json.loads(args.clock.read_text(encoding='utf-8'))
    replay = Replay(None, joint_centers=True, link_views=True)
    try:
        n = args.limit if args.limit is not None else len(replay.frames)
        if not 0 <= args.warmup < n <= len(replay.frames):
            parser.error('check --limit and --warmup against the playback length')
        replay.frames = replay.frames[:n]
        rig = hashlib.sha256(CALIBRATION.read_bytes()).hexdigest()
        capture = fingerprint(replay.streams, report['start'], report['stop'])
        config = dict(
            offsets=verify(report, rig, capture, replay.frames[0]),
            detectors={name: 'm' if name == 'back' else 'n' for name in CAMERAS},
            threshold=0.24,
        )
        times, outputs = measure(replay, config, args.device)
    finally:
        for reader in replay.streams.values():
            reader.cap.release()
    result = timing(times, args.warmup)
    result['vehicle_rows'] = sum(map(len, outputs))
    if args.verify:
        result['matched_ticks'] = verify_poses(args.verify, replay.frames, outputs)
    print(encode(result))


if __name__ == '__main__':
    main()
