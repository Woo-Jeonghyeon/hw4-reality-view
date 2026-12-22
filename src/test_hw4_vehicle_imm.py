"""Numerical and causal tests for the interacting motion hypotheses."""
import unittest

import numpy as np


def sensor(t, position, velocity, state, valid=True):
    values = np.array([[*position, *velocity]], float)
    covariance = np.diag([.14, .14, .42, .42])**2
    return t, [(1, 0)], values, covariance[None], [state], [valid]


class InteractionTest(unittest.TestCase):
    def test_turn_jacobian_and_signed_circular_arc_at_zero_and_nonzero_rate(self):
        from hw4_vehicle_imm import arc
        for rate in (0., 1.e-8, -.5, .5):
            x = np.array([[2., 3., 0., 9., rate]])
            y, j = arc(x, np.array([.4]))
            if rate != 0. and abs(rate) > .0001:
                theta = rate*.4
                goal = [2.+9.*(1.-np.cos(theta))/rate, 3.+9.*np.sin(theta)/rate,
                        9.*np.sin(theta), 9.*np.cos(theta), rate]
                np.testing.assert_allclose(y[0], goal, atol=1.e-8)
            else:
                np.testing.assert_allclose(y[0, :2], [2., 6.6], atol=1.e-6)
            for i in range(5):
                u = np.eye(5)[i][None]*1.e-5
                right = arc(x+u, np.array([.4]))[0]
                left = arc(x-u, np.array([.4]))[0]
                np.testing.assert_allclose(j[:, :, i], (right-left)/2.e-5, atol=2.e-6)

    def test_mix_includes_between_mean_covariance_and_is_directional(self):
        from hw4_vehicle_imm import interact
        means = np.zeros((1, 3, 5))
        means[0, :, 0] = (0., 2., 8.)
        cov = np.broadcast_to(np.eye(5), (1, 3, 5, 5))
        p = np.array([[.5, .25, .25]])
        link = np.array([[[.8, .2, 0.], [.4, .4, .2], [.0, .2, .8]]])
        out, var, weight = interact(means, cov, p, link)
        np.testing.assert_allclose(weight, [[.5, .25, .25]])
        self.assertAlmostEqual(out[0, 0, 0], .4)
        self.assertAlmostEqual(var[0, 0, 0, 0], 1.64)
        self.assertAlmostEqual(out[0, 2, 0], 6.8)

    def test_long_stop_followed_by_departure_can_override_old_state(self):
        from hw4_vehicle_imm import Interaction
        f = Interaction()
        for k in range(60):
            x, p, prob = f.step(*sensor(k/30., [1., 2.], [0., 0.], 'stopped'))
        self.assertGreater(prob[0, 0], .93)
        for k in range(1, 40):
            x, p, prob = f.step(*sensor((59+k)/30., [1., 2.+k*.2], [0., 6.], 'moving'))
        self.assertLess(prob[0, 0], .05)
        self.assertAlmostEqual(x[0, 1], 9.8, delta=.15)
        self.assertAlmostEqual(x[0, 3], 6., delta=.25)
        self.assertTrue(np.linalg.eigvalsh(p).min() > 0.)

    def test_turn_becomes_more_likely_than_straight_when_the_heading_changes(self):
        from hw4_vehicle_imm import Interaction
        f = Interaction()
        rate, speed = .53, 12.
        for k in range(100):
            theta = rate*k/30.
            point = speed/rate * np.array([1.-np.cos(theta), np.sin(theta)])
            v = speed*np.array([np.sin(theta), np.cos(theta)])
            x, p, prob = f.step(*sensor(k/30., point, v, 'moving'))
        self.assertGreater(prob[0, 2], prob[0, 1])
        self.assertGreater(x[0, 4], .24)
        self.assertLess(np.linalg.norm(x[0, :2]-point), .15)
        self.assertTrue(np.isfinite(p).all())

    def test_no_image_does_not_fuse_the_extrapolation_as_a_new_measurement(self):
        from hw4_vehicle_imm import Interaction
        f, g = Interaction(), Interaction()
        for k in range(31):
            for model in (f, g):
                x, p, prob = model.step(*sensor(k/30., [0., k/3.], [0., 10.], 'moving'))
        uncertainty = p[0, 1, 1]
        for k in range(31, 38):
            a = f.step(*sensor(k/30., [77., -22.], [44., 44.], 'stopped', False))
            b = g.step(*sensor(k/30., [0., k/3.], [0., 10.], 'moving', False))
            for l, r in zip(a, b, strict=True):
                np.testing.assert_allclose(l, r, atol=1.e-9)
        self.assertGreater(a[1][0, 1, 1], uncertainty)
        self.assertAlmostEqual(a[0][0, 1], 37./3., delta=.2)

    def test_mixed_batch_order_is_irrelevant_and_empty_exposure_is_valid(self):
        from hw4_vehicle_imm import Interaction
        f, g = Interaction(), Interaction()
        keys = [(5, 0), (7, 1)]
        for k in range(21):
            z = np.array([[0., k*.2, 0., 6.], [3., -8., 0., 0.]])
            r = np.stack([np.eye(4)*.1, np.eye(4)*.2])
            x = f.step(k/30., keys, z, r, ['moving', 'stopped'], [True, True])
            y = g.step(k/30., keys[::-1], z[::-1], r[::-1], ['stopped', 'moving'], [True, True])
            for l, q in zip(x, y, strict=True):
                np.testing.assert_allclose(l, q[::-1])
        p = f.step(1., [], np.empty((0, 4)), np.empty((0, 4, 4)), [], [])
        self.assertEqual(p[0].shape, (0, 5))
        self.assertRaises(ValueError, f.step, *sensor(.9, [1., 2.], [0., 0.], 'unknown'))


if __name__ == '__main__':
    unittest.main()
