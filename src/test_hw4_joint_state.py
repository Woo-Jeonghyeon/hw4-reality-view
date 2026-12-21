"""Synthetic ego and target motions, without any recorded trajectory labels."""
import unittest
import numpy as np

from hw4_frame_tracking import box_points, project
from hw4_joint_state import MotionBank
from hw4_vehicle_motion import rot


class Ego:
    def __init__(self, t, speed):
        self.t = t
        self.speed = speed

    def pose(self, dt=0.):
        return np.array([0., self.speed*(self.t+dt), 0.])

    def relative(self, xy, velocity):
        return np.r_[xy-self.pose()[:2], velocity[0], velocity[1]-self.speed]


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.models = {'a': np.array([495., 0., 0., 0., 1.45, .49, 0., 0.]),
                       'b': np.array([495., 7., 0., 0., 1.45, .49, .5, .2])}
        self.bank = MotionBank(self.models)
        self.size = np.array([1.85, 4.6, 1.55])

    def tick(self, k, *, ego_speed=0., y=24., x=4., vx=0., vy=0., cam='a',
             measured=True, raw='unknown'):
        now = k / 30.
        ego = Ego(now, ego_speed)
        p = np.array([x, y]) - ego.pose()[:2]
        ref = (cam, 3 if cam == 'a' else 45)
        row = [1, 0, *p, 0., *p, 0., vx, vy, vx, vy-ego_speed, int(not measured),
               raw, 'observe' if measured else 'predict', k, .5, 'mask']
        refs, boxes = [], {}
        if measured:
            uv, _ = project(self.models[cam], box_points(p, rot(0.).T, *self.size))
            bounds = np.r_[uv.min(axis=0), uv.max(axis=0)]
            boxes[ref] = {'box': bounds.tolist(), 'score': .92}
            refs.append(ref)
        out = self.bank.step(now, ego, 0., [row], [refs], boxes, [self.size])[0]
        self.assertEqual(out[:2], [1, 0])
        return out

    def test_stationary_during_ego_motion_and_switch(self):
        rows = [self.tick(k, ego_speed=6., cam='a' if k < 29 else 'b',
                          measured=not 24 <= k < 29)
                for k in range(55)]
        self.assertTrue(all(r[13] == 'stopped' for r in rows[23:]))
        for row in rows[23:]:
            self.assertEqual(row[8:12], [0., 0., 0., -6.])

    def test_motion_through_blind_wedge(self):
        rows = [self.tick(k, x=3., y=36.-8.*k/30., vy=-8., ego_speed=4.,
                          cam='a' if k < 35 else 'b', measured=not 27 <= k < 35)
                for k in range(55)]
        self.assertTrue(all(r[13] == 'moving' for r in rows[26:]))
        self.assertEqual(rows[34][12], 1)
        self.assertEqual(rows[35][12], 0)

    def test_predictions_cannot_establish_a_decision(self):
        self.tick(0)
        for k in range(1, 32):
            row = self.tick(k, measured=False, raw='moving', vy=14.)
            self.assertEqual(row[13], 'unknown')

    def test_start_then_stop(self):
        rows = []
        for k in range(155):
            moving = 40 <= k < 87
            y = 24. + 6.*max(0, min(47, k-40))/30.
            rows.append(self.tick(k, y=y, vy=6. if moving else 0.,
                                  raw='moving' if moving else 'stopped'))
        self.assertEqual(rows[38][13], 'stopped')
        self.assertEqual(rows[83][13], 'moving')
        self.assertEqual(rows[-1][13], 'stopped')

    def test_departure_along_optical_axis(self):
        for speed in (6., -4., 2.):
            with self.subTest(speed=speed):
                self.bank = MotionBank(self.models)
                for k in range(82):
                    row = self.tick(k, x=0., y=24.+speed*max(0, k-40)/30.,
                                    vy=speed if k >= 40 else 0.,
                                    raw='stopped' if k < 40 else 'moving')
                    if k == 39:
                        self.assertEqual(row[13], 'stopped')
                self.assertEqual(row[13], 'moving')

    def test_stopped_track_ignores_extrapolated_motion(self):
        for k in range(35):
            row = self.tick(k, ego_speed=6.)
        self.assertEqual(row[13], 'stopped')
        for k in range(35, 48):
            predicted = self.tick(k, ego_speed=6., y=24.+(k-34)*.5,
                                  vy=15., measured=False, raw='moving')
            self.assertEqual(predicted[13], 'stopped')
            self.assertEqual(predicted[8:10], [0., 0.])
            self.assertAlmostEqual(predicted[6]+6.*k/30., row[6]+6.*34/30., places=5)

    def test_edge_fragment_cannot_confirm_motion(self):
        for k in range(22):
            ego = Ego(k/30., 0.)
            row = [4, 0, -18., 20., 0., -18., 20., 0., 6., 0., 6., 0., 0,
                   'moving', 'observe', k, .5, 'mask']
            boxes = {('a', 2): {'box': [5, 180, 24+k, 222], 'score': .9}}
            out = self.bank.step(k/30., ego, 0., [row], [[('a', 2)]], boxes, [self.size])
            self.assertEqual(out[0][13], 'unknown')
            self.assertEqual(len(self.bank.tracks[4, 0].samples), 0)

    def test_too_little_evidence_and_no_clock_reversal(self):
        self.assertEqual(self.tick(0)[13], 'unknown')
        with self.assertRaises(ValueError):
            self.tick(0)


if __name__ == '__main__':
    unittest.main()
