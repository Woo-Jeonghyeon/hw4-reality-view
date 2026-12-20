"""Synthetic tests for current/past silhouette motion, without local recordings."""

from copy import deepcopy
from math import pi
from unittest import TestCase, main

import numpy as np

from hw4_bearing_fit import bearing_innovation, hypotheses
from hw4_causal_motion import CausalMotion, protect, reconcile_position, replay
from hw4_ego_dynamics import Ego
from hw4_frame_tracking import box_points, project
from hw4_stationary_fit import batch_samples, sample
from hw4_track_visibility import collides
from hw4_vehicle_motion import local_pose, rot, world_pose

SIZE = np.array([1.85, 4.6, 1.55])
CAM = np.array([370.0, 90.0, 4.0, 0.0, 1.45, 0.11, 0.8, 0.0])
MODELS = {'side': CAM}
BODY = {'1/0': dict(size=SIZE.tolist(), lock=0, shape='car')}


def sensor(k, speed=12.0):
    return Ego(k, 0.0, k * speed / 36.0, 0.0, speed, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def packet(k, velocity=0.0, facing=0.0, parked_until=0, error=0.0, ego_speed=12.0):
    ego = sensor(k, ego_speed)
    speed = velocity if k >= parked_until else 0.0
    pos = np.array([22.0, 9.0 + max(0, k - parked_until) * velocity / 36])
    real = local_pose(pos, facing, ego.pose())
    p = np.array(real)
    p[0] += error
    pts = box_points(np.array(real[:2]), rot(facing).T, *SIZE)
    uv, z = project(CAM, pts)
    if np.any(z <= 0.0):
        raise AssertionError('target behind test camera')
    box = [*uv.min(0), *uv.max(0)]
    image = dict(id=9, track_id=1, score=0.98, box=box)
    row = [
        1,
        0,
        *p,
        *p,
        0.0,
        speed,
        0.0,
        speed - ego.speed,
        0,
        'moving' if speed else 'unknown',
        'observe',
        k,
        1.0,
        'observed',
    ]
    return ego, [row], dict(side=[image])


def drive(n=33, **kw):
    records = [packet(k, error=0.28 * (-1) ** k, **kw) for k in range(n)]
    egos, rows, images = zip(*records)
    return dict(
        seq=list(range(n)),
        hz=36,
        fps=36,
        frames=list(rows),
        images=list(images),
        bodies=deepcopy(BODY),
    ), list(egos)


class TestForwardMotion(TestCase):
    def test_recent_bearings_recover_direction_and_expire(self):
        history = []
        for tick in range(14):
            ego, rows, view = packet(tick, velocity=-8.0)
            history.append(sample(CAM, view['side'][0]['box'], ego.pose(), rows[0][5:8], tick / 36))
        now = 13 / 36
        xy = np.array([22.0, 9.0 - now * 8.0])
        args = (SIZE, xy, 0.0, np.array([0.0, -4.0]))
        self.assertIsNone(bearing_innovation(history[:2], *args, now))
        axis, offset, rate, confidence = bearing_innovation(history, *args, now)
        self.assertLess(abs(offset), 0.1)
        self.assertAlmostEqual((axis * rate)[1], -4.0, delta=0.6)
        self.assertGreater(confidence, 0.5)
        self.assertIsNone(bearing_innovation(history, *args, now + 0.2))
        with self.assertRaises(ValueError):
            bearing_innovation(history, *args, now - 0.01)

    def test_shared_lens_projection_keeps_order_and_excludes_clipped_edges(self):
        ego, rows, view = packet(3)
        box = view['side'][0]['box']
        other = np.add(box, [4, 2, 4, 2])
        p = rows[0][5:8]
        seq = [(42, box, p), (12, [0, 100, 35, 125], p), (24, other, p)]
        batch = list(batch_samples(CAM, seq, ego.pose(), 0.0))
        self.assertEqual([item[0] for item in batch], [42, 24])
        for (_, obs), b in zip(batch, (box, other), strict=True):
            np.testing.assert_allclose(obs, sample(CAM, b, ego.pose(), p, 0.0), atol=1e-12)
        self.assertFalse(list(batch_samples(CAM, [], ego.pose(), 0.0)))

    def test_accepted_pose_has_no_memory_across_lifetimes_or_absent_rows(self):
        tracker = CausalMotion(MODELS)
        for k in range(12):
            ego, rows, view = packet(k)
            tracker.step(ego, 0.0, rows, view, BODY)
        self.assertIn((1, 0), tracker.previous)
        self.assertEqual(tracker.step(sensor(12), 0.0, [], {'side': []}, BODY), [])
        self.assertFalse(tracker.previous)
        ego, rows, view = packet(13, error=2.0)
        rows[0][1] = 1
        new_body = {'1/1': deepcopy(BODY['1/0'])}
        actual = tracker.step(ego, 0.0, rows, view, new_body)
        self.assertIn((1, 1), tracker.previous)
        self.assertNotIn((1, 0), tracker.previous)
        self.assertEqual(actual, CausalMotion(MODELS).step(ego, 0.0, rows, view, new_body))

    def test_unallocated_lifetime_keeps_its_own_camera_history(self):
        tracker = CausalMotion(MODELS)
        for k in range(3):
            ego, _, view = packet(k)
            tracker.step(ego, 0.0, [], view, BODY)
        ego, rows, view = packet(3)
        tracker.step(ego, 0.0, rows, view, BODY)
        self.assertEqual(len(tracker.tracks[(1, 0)].stop.samples), 4)

    def test_stationary_correction_resists_range_more_than_bearing(self):
        capture = np.zeros(3)
        prior = (1.0, np.array([25.0, 0.0]), np.zeros(2))
        pos = np.array([25.1, 0.1])
        row = [1, 0, 0.0, 0.0, 0.0, *pos, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 'stopped']
        reconcile_position(row, pos, 0.0, prior, 0.9, SIZE, capture, 1.0 + 1 / 30)
        self.assertLess(abs(pos[0] - 25.0), abs(pos[1]))
        np.testing.assert_array_equal(row[8:10], [0.0, 0.0])
        # A discontinuous clock must not extrapolate a stale correction.
        fresh = np.array([25.8, 0.8])
        reconcile_position(row, fresh, 0.0, prior, 0.9, SIZE, capture, 2.0)
        np.testing.assert_array_equal(fresh, [25.8, 0.8])

    def test_silhouettes_need_time_and_parallax(self):
        points = []
        for k in range(30):
            ego, rows, images = packet(k, facing=pi / 2)
            obs = sample(CAM, images['side'][0]['box'], ego.pose(), rows[0][5:8], k / 36)
            points.append(obs)
        self.assertIsNone(hypotheses(np.asarray(points[:4]), SIZE, 0.0, np.zeros(2)))
        fixed, moving = hypotheses(np.asarray(points), SIZE, 0.0, np.zeros(2))
        self.assertLess(np.linalg.norm(fixed.xy - [22.0, 9.0]), 0.6)
        self.assertLess(abs(np.cos(fixed.axis)), 0.3)
        self.assertLess(fixed.loss, moving.loss)
        self.assertGreater(fixed.sweep, 12.0)

    def test_no_parallax_does_not_move_a_stopped_queue(self):
        motion = CausalMotion(MODELS)
        for k in range(24):
            ego, rows, images = packet(k, ego_speed=0.0)
            rows[0][13] = 'stopped'
            # A shifting mask edge while both vehicles have stopped.
            box = images['side'][0]['box']
            box[0] += 1.5 * np.sin(k)
            result = motion.step(ego, 0.0, rows, images, BODY)
            np.testing.assert_allclose(result[0][2:10], rows[0][2:10], atol=1e-6)
        for k in range(24, 42):
            ego, rows, images = packet(k, velocity=5.0, parked_until=24, ego_speed=0.0)
            result = motion.step(ego, 0.0, rows, images, BODY)
        self.assertNotEqual(result[0][13], 'stopped')
        self.assertGreater(result[0][3], 10.5)

    def test_stop_and_opposing_motion_have_distinct_evidence(self):
        parked, egos = drive()
        result, log = replay(parked, egos, MODELS)
        self.assertTrue(log[-1])
        self.assertEqual(result[-1][0][13], 'stopped')
        self.assertEqual(result[-1][0][8:10], [0.0, 0.0])
        no_motion, still = drive(ego_speed=0.0)
        self.assertFalse(any(replay(no_motion, still, MODELS)[1]))
        moving, egos = drive(n=24, velocity=-10.0, facing=pi)
        result, log = replay(moving, egos, MODELS)
        self.assertFalse(any(log))
        self.assertTrue(all(r[0][13] == 'moving' and r[0][9] < -5.0 for r in result))

    def test_stop_does_not_survive_departure(self):
        d, e = drive(n=56, velocity=8.0, parked_until=23)
        rows, log = replay(d, e, MODELS)
        self.assertTrue(log[22])
        self.assertFalse(log[-1])
        self.assertEqual(rows[-1][0][13], 'moving')
        self.assertGreater(rows[-1][0][9], 5.0)

    def test_each_prefix_is_immutable(self):
        d, e = drive()
        saved = deepcopy(d)
        out, log = replay(d, e, MODELS)
        self.assertEqual(saved, d)
        for end in (1, 8, 21):
            prefix = {k: v[:end] if k in ('seq', 'frames', 'images') else v for k, v in d.items()}
            self.assertEqual((out[:end], log[:end]), replay(prefix, e[:end], MODELS))
        for a, b in zip(d['frames'], out, strict=True):
            self.assertEqual(a[0][:2] + a[0][12:13] + a[0][14:], b[0][:2] + b[0][12:13] + b[0][14:])

    def test_predict_does_not_refresh_evidence_or_change_shell(self):
        tracker = CausalMotion(MODELS)
        for k in range(19):
            ego, rows, images = packet(k)
            tracker.step(ego, 0.0, rows, images, BODY)
        state = tracker.tracks[1, 0]
        n, stamp = len(state.stop.samples), state.stop.stamp
        rows[0][12] = 1
        rows[0][17] = 'motion'
        out = tracker.step(sensor(19), 0.0, rows, images, BODY)
        self.assertEqual(out[0][12], 1)
        self.assertEqual((len(state.stop.samples), state.stop.stamp), (n, stamp))
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            tracker.step(sensor(20), 0.0, rows, images, {'1/0': dict(size=[2.0, 6.0, 2.0])})

    def test_waypoints_and_clock_validation(self):
        tracker = CausalMotion(MODELS)
        ego, rows, images = packet(4, velocity=5.0)
        out = tracker.step(ego, 0.016, rows, images, BODY)[0]
        x, _ = world_pose(out[5:8], ego.pose())
        y, _ = world_pose(out[2:5], ego.pose(0.016))
        np.testing.assert_allclose(y - x, 0.016 * np.array(out[8:10]), atol=2e-6)
        with self.assertRaises(ValueError):
            tracker.step(ego, 0.0, rows, images, BODY)
        with self.assertRaises(ValueError):
            tracker.step(sensor(5), -0.001, rows, images, BODY)

    def test_no_new_collisions_on_capture_or_display(self):
        a = packet(0)[1][0]
        b = a.copy()
        b[0] = 2
        for i in (2, 5):
            b[i] += 2.8
        for i in (2, 5):
            q = b.copy()
            q[i] = a[i]
            self.assertTrue(collides(a, SIZE, q, SIZE))
            u, v = protect([a, b], [a, q], [SIZE, SIZE])
            self.assertFalse(collides(u, SIZE, v, SIZE))

    def test_changed_world_origin_and_yaw_preserve_local_track(self):
        from dataclasses import replace

        data, egos = drive(n=26, velocity=-6.0, facing=pi)
        original, _ = replay(data, egos, MODELS)
        rotated = deepcopy(data)
        yaw = 0.71
        basis = rot(yaw)
        others = []
        for i, old in enumerate(egos):
            x, y = basis @ np.array([old.x, old.y]) + [23.0, -72.0]
            others.append(replace(old, x=x, y=y, yaw=old.yaw + yaw))
            row = rotated['frames'][i][0]
            row[8:10] = basis @ row[8:10]
        new, _ = replay(rotated, others, MODELS)
        np.testing.assert_allclose(
            [r[0][2:8] for r in original], [r[0][2:8] for r in new], atol=2.0e-5
        )
        self.assertEqual([r[0][13] for r in original], [r[0][13] for r in new])

    def test_image_consistency_check_finds_translation_and_rejects_id_switch(self):
        from audit_hw4_pixels import displacements, regions

        rng = np.random.default_rng(7)
        gray = np.zeros((416, 640), np.uint8)
        gray[70:110, 100:180] = rng.integers(0, 255, (40, 80), dtype=np.uint8)
        shifted = np.roll(gray, (3, 5), axis=(0, 1))

        def pack(frame, x, y, ident):
            box = [x, y, x + 80, y + 40]
            poly = [[x, y], [x + 80, y], [x + 80, y + 40], [x, y + 40]]
            detections = [dict(track_id=1, id=ident, box=box)]
            masks = [dict(box=box, poly=poly)]
            return frame, regions(frame, detections, masks, {1: 0})

        start = pack(gray, 100, 70, 42)
        end = pack(shifted, 105, 73, 42)
        ((key, flow),) = list(displacements(start, end, 1))
        self.assertEqual(key, (1, 0))
        np.testing.assert_allclose(flow, [5.0, 3.0], atol=0.05)
        self.assertFalse(list(displacements(start, pack(shifted, 105, 73, 43), 1)))

    def test_missing_or_wrong_rig_cannot_export_a_comparison(self):
        from export_hw4_path import matched_inputs

        with self.assertRaisesRegex(ValueError, 'telemetry-association'):
            matched_inputs({}, {}, 'new')
        fake = dict(
            schema=2, fps=30, hz=36, telemetry_pose=True, origin='first-exposure', rig='stale'
        )
        with self.assertRaises(ValueError):
            matched_inputs(fake, fake, 'current')


if __name__ == '__main__':
    main()
