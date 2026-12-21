"""Generate the after layer of the visibility comparison from synchronized packets."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from hw4_display_continuity import DisplayContinuity
from hw4_ego_dynamics import EgoClock
from hw4_fixed_calibration import RIG_PATH


def forward(data, observations, count):
    clock = EgoClock.recording(data['seq'][:count], clip=data.get('validation_clip', 'clip_00'))
    models = {c:np.array(m) for c,m in json.loads(RIG_PATH.read_bytes())['models'].items()}
    gate = DisplayContinuity(models, data['hz'])
    frames, audit, times = [], [], []
    for k in range(count):
        s = data['seq'][k]
        ego = clock.advance(s)
        delay = max(0., k/data['fps'] - (s-data['seq'][0])/data['hz'])
        if not np.allclose(ego.pose(delay), data['odometry'][k], atol=2e-7, rtol=0):
            raise ValueError('vehicle and camera clocks disagree')
        t = perf_counter()
        rows = gate.step(ego, delay, data['fit']['frames'][k],
                         data['hold']['decisions'][k], observations[k], data['bodies'])
        times.append((perf_counter()-t)*1000.)
        frames.append(rows)
        audit.append([[*key, reason] for key, reason in gate.reasons.items()])
    return frames, audit, times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True, help='causal_vehicle_data.js')
    p.add_argument('--audit', type=Path, required=True, help='synchronized telemetry audit')
    p.add_argument('--output', type=Path, required=True, help='gap_vehicle_data.js')
    p.add_argument('--log', type=Path)
    p.add_argument('--prefix', nargs='*', type=int, default=[])
    args = p.parse_args()
    files = [f.resolve() for f in vars(args).values() if isinstance(f,Path)]
    if len(set(files)) != len(files):
        p.error('distinct inputs and outputs required')
    script = args.source.read_bytes()
    data = json.loads(script.decode('utf8').strip().removeprefix('window.hw4MotionFit=').rstrip(';'))
    db = json.loads(gzip.decompress(args.audit.read_bytes()))
    for k in ('seq','fps','hz','stamps','rig','timing','bodies','hold','frames','capture','offsets'):
        if data[k] != db[k]:
            p.error('replay mismatch at '+k)
    if (data['rig'] != sha256(RIG_PATH.read_bytes()).hexdigest()
            or not db['telemetry_pose'] or db['control']):
        p.error('expected current calibrated causal motion inputs')
    n = len(data['seq'])
    frames, audit, times = forward(data, db['images'], n)
    for count in args.prefix:
        if not 0 < count < n:
            p.error('invalid prefix length')
        prefix = forward(data, db['images'][:count], count)
        if prefix[0] != frames[:count] or prefix[1] != audit[:count]:
            raise ValueError(f'forward-only check failed at {count}')
    payload = dict(seq=data['seq'], rig=data['rig'], frames=frames,
                   sourceSha256=sha256(script).hexdigest())
    encoded = json.dumps(payload, separators=(',',':'), allow_nan=False)
    args.output.write_text('window.hw4GapReview='+encoded+';',encoding='ascii')
    if args.log:
        args.log.write_text(json.dumps(dict(events=audit,ms=times)),encoding='utf8')
    print(f'{n} frames, {sum(map(len,frames))} displayed rows, '
          f'{np.median(times):.3f} ms median, {np.percentile(times,95):.3f} ms p95')


if __name__ == '__main__':
    main()
