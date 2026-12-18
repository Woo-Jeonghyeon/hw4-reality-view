import unittest
from unittest.mock import patch

import numpy as np

from export_hw4_continuity import audit
from hw4_ego_dynamics import Ego
from hw4_vehicle_continuity import Continuity, overlap
from hw4_vehicle_motion import local_pose, world_pose


def tick(seq):
    return Ego(seq, .02*seq, .35*seq, seq*.007, 12., .25, .3, .01, 0., 0., .3)


def observation(seq, i=1, segment=0, status='moving'):
    loc = local_pose(np.array([4., 20.+.1*seq]), .12, tick(seq).pose())
    return [i, segment, *loc, *loc, 0., 3.6, 0., 0., 0, status, 'observe', seq, 1.]


def tracker():
    bodies = {i: {'size': [1.85, 4.6, 1.55]} for i in ('1/0', '2/0', '1/1')}
    return Continuity(bodies, {})


class ContinuityTests(unittest.TestCase):
    def test_irregular_clock_turn_and_return(self):
        engine = tracker()
        rows = [[observation(0)], [observation(1)], [], [observation(4)]]
        seq = [0, 1, 3, 4]
        out = [engine.step(tick(s), .018, r, {}, {}) for s, r in zip(seq, rows)]
        self.assertEqual([len(x) for x in out], [0, 0, 1, 0])
        x = out[2][0]
        self.assertEqual(x[:2], [1, 1])
        for start, dt in ((2, .018), (5, 0.)):
            center, yaw = world_pose(x[start:start+3], tick(3).pose(dt))
            np.testing.assert_allclose(center, [4., 20.3+dt*3.6], atol=1e-6)
            self.assertAlmostEqual(yaw, .12, places=5)
        report = audit(dict(frames=rows, seq=seq), out, [tick(s).pose() for s in seq])
        self.assertEqual(report['closed'], {1: 1})
        self.assertLess(report['return_median_p95_m'][0], 1e-5)

    def test_stopped_stays_in_world(self):
        engine = tracker()
        for k in range(3):
            engine.step(tick(k), 0., [observation(k, status='stopped')], {}, {})
        row = engine.step(tick(3), 0., [], {}, {})[0]
        xy, _ = world_pose(row[5:8], tick(3).pose())
        np.testing.assert_allclose(xy, [4., 20.2], atol=1e-6)

    def test_does_not_overwrite_or_resurrect(self):
        engine = tracker()
        for k in range(2):
            engine.step(tick(k), 0., [observation(k)], {}, {})
        self.assertEqual(engine.step(tick(2), 0., [observation(2, i=2)], {}, {}), [])
        self.assertEqual(engine.step(tick(3), 0., [], {}, {}), [])
        with self.assertRaises(ValueError):
            engine.step(tick(3), 0., [], {}, {})
        with self.assertRaises(ValueError):
            engine.step(tick(4), 0., [observation(4)]*2, {}, {})

    def test_new_segment_starts_at_zero_history(self):
        engine = tracker()
        for k in range(5):
            engine.step(tick(k), 0., [observation(k)], {}, {})
        engine.step(tick(5), 0., [observation(5, segment=1)], {}, {})
        self.assertEqual(engine.step(tick(6), 0., [], {}, {}), [])

    @patch('hw4_vehicle_continuity.image_support', return_value=.93)
    def test_strong_match_has_hard_timeout(self, _):
        engine = tracker()
        for k in range(4):
            engine.step(tick(k), 0., [observation(k)], {}, {})
        for k in range(4, 8):
            self.assertEqual(engine.step(tick(k), 0., [], {}, {})[0][:2], [1, 3])
        self.assertFalse(engine.step(tick(8), 0., [], {}, {}))

    def test_existing_prediction_does_not_restart_timer(self):
        engine = tracker()
        for k in range(4):
            engine.step(tick(k), 0., [observation(k)], {}, {})
        coast = observation(3)
        coast[12] = 1
        self.assertEqual(engine.step(tick(4), 0., [coast], {}, {}), [])
        self.assertFalse(engine.step(tick(6), 0., [], {}, {}))

    def test_one_clipped_observation_is_not_enough(self):
        engine = tracker()
        grey = {'cam': np.random.default_rng(0).integers(256, size=(50, 60), dtype=np.uint8)}
        obs = {'cam': [dict(box=[0, 10, 30, 40], id=9, track_id=1)]}
        engine.step(tick(1), 0., [observation(1)], obs, grey)
        self.assertFalse(engine.step(tick(2), 0., [], {'cam': []}, grey))

    def test_footprints(self):
        car = np.array([2., 4., 1.5])
        self.assertTrue(overlap([0., 0., 0.], car, [1., 0., 1.57], car))
        self.assertFalse(overlap([0., 0., 0.], car, [2., 0., 0.], car))


if __name__ == '__main__':
    unittest.main()
