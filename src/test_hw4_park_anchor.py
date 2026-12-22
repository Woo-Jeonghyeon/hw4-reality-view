"""A held world position must survive range noise but allow new parallax."""
import unittest

import numpy as np

from hw4_body_projection import Rig
from hw4_fixed_calibration import physical_models
from test_hw4_body_projection import SIZE, detected


class AnchorTest(unittest.TestCase):
    def setUp(self):
        self.rig = Rig(physical_models())
        self.point = np.array([4., 31.])
        self.yaw = .28

    def observe(self, ego, estimate, point=None, offset=0., camera='front'):
        p = self.point if point is None else point
        box = detected(self.rig.models[self.rig.index[camera]], ego, p, self.yaw)
        box[::2] += offset
        boxes = {(camera, 0): dict(score=.92, box=box)}
        return self.rig.views(ego, [[*estimate, self.yaw]], [SIZE],
                              [[(camera, 0)]], boxes)[0]

    def test_blind_period_does_not_move_a_parked_anchor(self):
        from hw4_park_anchor import Anchor
        a = Anchor(self.point.copy())
        for k in range(30):
            a.step(k/30., self.point + [k, -k], [], False)
            np.testing.assert_array_equal(a.xy, self.point)

    def test_direct_range_noise_does_not_move_a_consistent_image(self):
        from hw4_park_anchor import Anchor
        a = Anchor(self.point.copy())
        for k in range(30):
            eye = np.array([.1, .2*k, .003*k])
            m = self.point + [.06*(-1)**k, .4*(-1)**k]
            obs = self.observe(eye, self.point, offset=.3*(-1)**k)
            self.assertTrue(obs)
            a.step(k/30., m, obs, True)
        np.testing.assert_allclose(a.xy, self.point, atol=.002)

    def test_one_bad_return_does_not_drag_a_locked_car(self):
        from hw4_park_anchor import Anchor
        a = Anchor(self.point.copy())
        for k in range(24):
            eye = np.array([0., .5*k, .01])
            m = self.point.copy()
            if k == 12:
                m[0] += 2.
            obs = self.observe(eye, self.point, point=m)
            a.step(k/30., m, obs, True)
            self.assertLess(np.linalg.norm(a.xy - self.point), .04)

    def test_persistent_reprojection_error_refits_a_bad_anchor(self):
        from hw4_park_anchor import Anchor
        first = self.point + [.42, 2.1]
        a = Anchor(first.copy())
        for k in range(46):
            ego = np.array([.05*k, .37*k, .002*k])
            obs = self.observe(ego, a.xy)
            self.assertTrue(obs)
            a.step(k/30., first, obs, True)
        self.assertLess(np.linalg.norm(a.xy - self.point), .38)

    def test_2d_only_rays_support_a_correction_after_parallax(self):
        from hw4_park_anchor import Anchor
        a = Anchor(self.point + [-.6, .55])
        # There is no independent range fix. The tracker forecast is wrong.
        for k in range(45):
            eye = np.array([.17*k, .21*k, 0.])
            a.step(k/30., np.array([41., 53.]), self.observe(eye, a.xy), False)
        self.assertLess(np.linalg.norm(a.xy - self.point), .25)

    def test_different_cameras_can_support_same_world_correction(self):
        from hw4_park_anchor import Anchor
        p = np.array([-15., -6.])
        a = Anchor(p + [1.1, -.7])
        for k in range(32):
            eye = np.array([0., k*.35, 0.])
            rays = []
            for cam in ('left_pillar', 'left_repeater', 'back'):
                rays.extend(self.observe(eye, a.xy, point=p, camera=cam))
            a.step(k/30., p + [1.1, -.7], rays, True)
        self.assertLess(np.linalg.norm(a.xy - p), .40)

    def test_partial_edges_can_confirm_but_do_not_establish_new_depth(self):
        from hw4_park_anchor import Anchor
        a = Anchor(self.point.copy())
        samples = []
        for k in range(8):
            eye = np.array([0., .2*k, 0.])
            obs = self.observe(eye, a.xy, offset=24.)
            obs[0].partial = True
            a.step(k/30., self.point, obs, True)
            samples.append(a.xy.copy())
        self.assertEqual(len(a.history), 0)
        np.testing.assert_allclose(samples, np.tile(self.point, (8, 1)), atol=1.e-8)

    def test_reliable_old_bearings_can_seed_the_anchor_without_retroactive_repair(self):
        from hw4_park_anchor import Anchor
        first = self.point + [.7, -1.5]
        a = Anchor(first.copy())
        for k in range(21):
            eye = np.array([.18*k, .36*k, 0.])
            a.observe(k/30., self.observe(eye, first))
        np.testing.assert_array_equal(a.xy, first)
        for k in range(21, 60):
            eye = np.array([.18*k, .36*k, 0.])
            a.step(k/30., first, self.observe(eye, first), True)
        self.assertLess(np.linalg.norm(a.xy-self.point), .2)
        for k in range(60, 105):
            eye = np.array([.18*60, .36*60, 0.])
            a.step(k/30., first, self.observe(eye, first), True)
        self.assertFalse(a.open)
        np.testing.assert_allclose(a.speed, np.zeros(2), atol=.01)

    def test_idle_camera_cannot_reset_depth_on_one_bearing(self):
        from hw4_park_anchor import Anchor
        a = Anchor(np.array([0., 30.]))
        for k in range(45):
            eye = np.array([0., 0., 0.])
            # All cameras absent except a single fixed front view. The car
            # might be slightly bigger than the nominal cuboid.
            obs = self.observe(eye, a.xy, point=np.array([0., 34.]))
            a.step(k/30., np.array([0., 35.]), obs, True)
        self.assertLess(abs(a.xy[1]-30.), .4)


if __name__ == '__main__':
    unittest.main()
