"""End-to-end invariants of the causal multi-model vehicle pass."""
import copy
import unittest

import numpy as np

from hw4_vehicle_motion import world_pose
from test_hw4_world_motion import Ego, MODELS, SIZE, advance, packet
from test_hw4_body_projection import detected


class MotionReview(unittest.TestCase):
    def setUp(self):
        from hw4_motion_review import MotionReviewBank
        self.bank = MotionReviewBank(MODELS)

    def test_anchor_survives_ego_rotation_and_completely_blind_frames(self):
        for k in range(25):
            ego = Ego(k/30.)
            row = packet(ego, xy=(2.+k*.2, 31.-k*.3), blind=bool(k))
            b, = advance(self.bank, ego, [row], .02)
            for start, t in ((2, .02), (5, 0.)):
                p, h = world_pose(b[start:start+3], ego.pose(t))
                np.testing.assert_allclose(p, [2., 31.], atol=2.e-6)
                self.assertAlmostEqual(h, 0., places=5)
            self.assertEqual(b[8:10], [0., 0.])
            self.assertEqual(b[12:], row[12:])

    def test_different_segment_does_not_inherit_the_last_stop(self):
        for k in range(5):
            ego = Ego(k/30.)
            row = packet(ego, xy=(k, 28.), segment=int(k >= 4))
            b, = advance(self.bank, ego, [row])
        xy, _ = world_pose(b[5:8], ego.pose())
        np.testing.assert_allclose(xy, [4., 28.], atol=.0001)

    def test_reprojection_moves_the_wrong_anchor_across_camera_ids(self):
        target = np.array([3., 28.])
        for k in range(50):
            ego = Ego(k/30., rate=-.02, speed=9.)
            camera = "a" if k < 20 else "b"
            ref = (camera, k+30)
            pixels = detected(MODELS[camera], ego.pose(), target, .0)
            row = packet(ego, xy=(4., 30.), uid=91)
            inputs = [[row], [[ref]], {ref: dict(score=.93, box=pixels.tolist())}, [SIZE.tolist()]]
            before = copy.deepcopy(inputs)
            b, = self.bank.step(ego.t, ego, .01, *inputs)
            self.assertEqual(inputs, before)
            self.assertEqual(b[:2], [91, 0])
        xy, _ = world_pose(b[5:8], ego.pose())
        self.assertLess(np.linalg.norm(xy-target), .6)

    def test_one_illumination_jitter_is_tempered_and_hidden_car_keeps_its_course(self):
        target = np.array([-2., 22.])
        v = np.array([0., 6.])
        for k in range(51):
            t = k/30.
            ego = Ego(t, rate=.05)
            pt = target+t*v
            ref = ("a", k)
            blind = k > 43
            q = pt + ([4., -9.] if blind else [.18*(-1)**k, .10])
            r = packet(ego, xy=q, velocity=v, blind=blind, state="moving")
            box = detected(MODELS["a"], ego.pose(), pt, .0)
            b, = self.bank.step(t, ego, .01, [r], [[]] if blind else [[ref]],
                                {} if blind else {ref: dict(score=.92, box=box)}, [SIZE])
            p, _ = world_pose(b[5:8], ego.pose())
            if k >= 18:
                self.assertLess(abs(p[0] - pt[0]), .14)
                self.assertLess(abs(p[1] - pt[1]), .45)
            a = self.bank.tracks[(1, 0)]
            self.assertAlmostEqual(sum(a.probability), 1., places=6)
        self.assertGreater(a.probability[1], a.probability[0])

    def test_blind_stop_and_restart_preserve_last_known_location(self):
        # A state transition is not a fresh image. The base track has a
        # deliberately bad range in the blind interval.
        last = None
        for k in range(16):
            ego = Ego(k/30.)
            state = 'unknown' if k < 9 or k >= 14 else 'stopped'
            r = packet(ego, xy=(3., 25.) if k < 9 else (4., 21.),
                       velocity=(0., 0.), state=state, blind=k >= 9)
            b, = advance(self.bank, ego, [r])
            p, _ = world_pose(b[5:8], ego.pose())
            if last is not None:
                self.assertLess(np.linalg.norm(p-last), .02)
            last = p

    def test_single_bad_return_in_another_lens_cannot_reset_moving_range(self):
        # The centre follows the body velocity through a short gap.
        # The incoming lens gives one contradictory range measurement.
        speed = np.array([0., 6.])
        for k in range(33):
            t = k/30.
            ego = Ego(t, speed=4.)
            p = np.array([1., 26.]) + speed*t
            blind = 13 <= k < 16
            ref = ("a" if k < 13 else "b", k)
            q = p + ([.7, -3.] if k == 16 else [0., 0.])
            row = packet(ego, xy=q, velocity=speed, blind=blind, state='moving')
            box = detected(MODELS[ref[0]], ego.pose(), q, 0.)
            b, = self.bank.step(t, ego, .01, [row], [[]] if blind else [[ref]],
                                {} if blind else {ref: dict(score=.92, box=box)}, [SIZE])
            x, _ = world_pose(b[5:8], ego.pose())
            if k == 16:
                self.assertLess(np.linalg.norm(x-last-speed/30.), .09)
            last = x
        self.assertLess(np.linalg.norm(x-p), .16)

    def test_reappearing_id_keeps_history_without_shoving_the_visible_body(self):
        for k in range(5):
            ego = Ego(k/30., rate=0.)
            visible = packet(ego, xy=(0., 24.), uid=1, state='unknown')
            other = packet(ego, xy=(.98 if k == 0 else 2., 24.), uid=2, state='unknown')
            result = advance(self.bank, ego, [other] if not k else
                             [visible] if k < 4 else [visible, other])
            if not k:
                remembered = self.bank.tracks[(2, 0)]
        self.assertIs(self.bank.tracks[(2, 0)], remembered)
        point, _ = world_pose(result[0][5:8], ego.pose())
        self.assertLess(abs(point[0]), .005)
        from hw4_track_visibility import collides
        self.assertFalse(collides(result[0], SIZE, result[1], SIZE))

    def test_birth_clearance_does_not_snap_back_into_traffic(self):
        # Simulate a clearance adjustment applied to a just-admitted
        # vehicle. The second view still suggests the original position.
        ego = Ego(0., rate=0.)
        advance(self.bank, ego, [packet(ego, xy=(1., 25.), state='unknown')])
        obj = self.bank.tracks[(1, 0)]
        obj.position = obj.position + [.75, 0.]
        x = obj.position.copy()
        for k in range(1, 46):
            ego = Ego(k/30., rate=0.)
            row = packet(ego, xy=(1., 25.), state='unknown')
            result, = advance(self.bank, ego, [row], delay=.02)
            shown, _ = world_pose(result[2:5], ego.pose(.02))
            p, _ = world_pose(result[5:8], ego.pose())
            self.assertLess(abs(p[0]-x[0]), .10)
            self.assertLess(abs(shown[0]-p[0]), .055)
            x = p
        self.assertLess(abs(p[0]-1.), .18)

    def test_low_confidence_depth_during_a_turn_is_not_a_new_speed(self):
        points = []
        for k in range(38):
            ego = Ego(k/30., rate=.025)
            y = 23. + k*.19
            r = packet(ego, xy=(.2*(-1)**k, y), velocity=(0., 5.7), state='moving')
            b, = advance(self.bank, ego, [r])
            p, _ = world_pose(b[5:8], ego.pose())
            points.append(p)
        # A confident track should attenuate a 40 cm alternating innovation.
        diff = np.abs(np.diff(np.array(points)[20:, 0]))
        self.assertLess(np.max(diff), .065)
        self.assertLess(abs(points[-1][1]-y), .20)

    def test_only_an_image_cannot_supply_a_new_velocity_or_a_new_range(self):
        target = np.array([.4, 25.])
        v = np.array([0., 5.])
        for k in range(30):
            ego = Ego(k/30., rate=0., speed=3.)
            p = target+(k/30.)*v
            ref = ('a', k)
            pixels = detected(MODELS['a'], ego.pose(), p, 0.)
            predicted = k >= 23
            # A 2-D silhouette is still visible as the range update fails.
            q = p + ([0., 9.] if predicted else [0., 0.])
            r = packet(ego, xy=q, velocity=(0., 16.) if predicted else v,
                       blind=predicted, state='moving')
            box = {ref: dict(score=.91, box=pixels)}
            b, = self.bank.step(ego.t, ego, .01, [r], [[ref]], box, [SIZE])
            centre, _ = world_pose(b[5:8], ego.pose())
            self.assertLess(abs(centre[1]-p[1]), .25)
            self.assertLess(abs(b[9]-5.), .4)

    def test_rejects_clock_reversal_nonfinite_and_duplicate_ids(self):
        ego = Ego(.3)
        row = packet(ego)
        with self.assertRaises(ValueError):
            advance(self.bank, ego, [row, row])
        row[5] = float('nan')
        with self.assertRaises(ValueError):
            advance(self.bank, ego, [row])
        advance(self.bank, ego, [], .02)
        with self.assertRaises(ValueError):
            advance(self.bank, ego, [], .02)


if __name__ == '__main__':
    unittest.main()
