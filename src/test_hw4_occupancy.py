"""Synthetic checks. The private scene, ONNX graphs and weights are not needed."""

from unittest import TestCase, main

import numpy as np

from export_hw4_occ import forward
from hw4_camera_clock import CAMERAS
from hw4_frame_tracking import project
from hw4_occ_bearings import constraint
from hw4_occ_flow import Evidence, Estimate, GridFlow, XY, reprojection, support, top_class
from hw4_occ_motion import MOVING, STATIONARY, UNKNOWN, MotionCheck, classify
from hw4_occ_rig import Lens, Rig, Runner, to_metric, to_pixel
from hw4_occ_surface import RayTable
from hw4_vehicle_motion import rot


def rig():
    return {name: np.array([480., yaw, 1., .2, 1.4, .3, .3, .2])
            for name, yaw in zip(CAMERAS, [-72, 0, 72, -142, 180, 142])}


def sample(k, x=9., y=4., pose=None):
    if pose is None:
        pose = np.zeros(3)
    inside = (abs(XY[:, :, 0] - x) < 1.2) & (abs(XY[:, :, 1] - y) < 2.4)
    scores = np.float32(inside) * .9
    labels = np.full((200, 200, 16), 17, np.uint8)
    labels[inside, 2:6] = 4
    return Evidence.make(k, pose, np.ones(inside.shape, bool), labels, scores)


class Geometry(TestCase):
    def test_local_axes_and_motion(self):
        np.testing.assert_allclose(to_metric(to_pixel(XY)), XY, atol=1e-5)
        np.testing.assert_allclose(XY[0, 0], [-39.8, 39.8], atol=1e-5)
        a = np.array([1.7, 2.3, -.31])
        b = np.array([3., -.1, .47])
        old = to_metric(reprojection(a, b))
        current_world = XY @ rot(a[2]).T + a[:2]
        old_world = old @ rot(b[2]).T + b[:2]
        np.testing.assert_allclose(current_world, old_world, atol=2e-5)

    def test_render_orientation(self):
        class Head:
            def run(self, outputs, data):
                z = np.zeros((200, 200, 16), 'i')
                z[32, 150, 3] = 4
                return [z]
        runner = Runner.__new__(Runner)
        runner.volume = Head()
        values, = runner.decode(None)
        self.assertEqual(values[49, 167, 3], 4)

    def test_ray_support(self):
        covered = np.full((200, 200), 4, np.uint8)
        self.assertFalse(support(covered, [1, 0, 0, 0, 0, 0]).any())
        valid = support(covered, [0, 0, 1, 0, 0, 0])
        self.assertFalse(valid[100, 100])
        self.assertTrue(valid[99, 160])

    def test_first_surface(self):
        labels = np.full((200, 200, 16), 17, np.uint8)
        table = RayTable(rig(), 16)
        self.assertTrue(np.all(table.render(labels) == 17))
        labels[63:64, 80:120, :] = 4
        labels[77:79, 80:120, :] = 15
        labels[10, 11, 1:4] = 11
        labels[10, 11, 7] = 10
        self.assertEqual(top_class(labels)[10, 11], 10)
        self.assertEqual(top_class(labels)[0, 0], 17)
        first, cells = table.trace(labels)
        index = (CAMERAS.index('front'), 13, 20)
        self.assertEqual(first[index], 15)
        self.assertEqual(labels.ravel()[cells[index]], 15)

    def test_virtual_center_and_sparse_lift(self):
        models = rig()
        for profile in ('matched', 'scaled', 'mixed'):
            lens = Lens('front', models['front'], profile)
            np.testing.assert_array_equal(lens.center, np.array([.3, .2, 1.4]))
        r = Rig(models, 'mixed')
        inputs = np.zeros((6, 416, 640, 3), np.uint8)
        self.assertEqual(r.normalize(inputs).shape, (6, 3, 256, 704))
        depth = np.zeros((6, 44, 16, 44), 'f')
        feat = np.zeros((6, 64, 16, 44), 'f')
        i = CAMERAS.index('front')
        depth[i, 9, 5, 22] = .75
        feat[i, 4, 5, 22] = 12
        field = r.pool(depth, feat)
        pt = r.lenses[i].center + 10 * r.lenses[i].rays[5, 22]
        self.assertAlmostEqual(float(field.sum()), 9.)
        self.assertEqual(field[0, 4, int((40 - pt[0]) / .4), int((pt[1] + 40) / .4)], 9.)
        self.assertEqual(r.pool(depth * 0, feat).sum(), 0.)

    def test_camera_bearings_with_turn(self):
        model = rig()['right_pillar']
        old = np.array([2., 7., .5])
        now = np.array([2.31, 7.7, .54])
        p = np.array([[19., 6., .8], [22., 13., 1.3]])
        v = np.array([[0., 0.], [1.2, -13.]])
        dt = 2 / 36.
        before = p.copy()
        before[:, :2] = (((p[:, :2] - v * dt) @ rot(now[2]).T + now[:2] - old[:2])
                         @ rot(old[2]))
        uv, _ = project(model, p)
        prev, _ = project(model, before)
        normal, measured, _, _ = constraint(model, p[:, :2], uv, prev, now, old, dt)
        np.testing.assert_allclose(measured, (v * normal).sum(1), atol=1e-5)


class CausalFlow(TestCase):
    def test_short_prefix(self):
        stack = [sample(i, y=4 - .4 * (i // 2)) for i in range(13)]
        def trace(inputs):
            tracker = GridFlow()
            return [tracker.step(f) for f in inputs]
        a, b = trace(stack[:8]), trace(stack)
        self.assertEqual(b[0].confidence.sum(), 0.)
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left.confidence, right.confidence)
            np.testing.assert_array_equal(left.velocity, right.velocity)
        self.assertGreater(b[-1].confidence.max(), .25)
        v = np.median(b[-1].velocity[b[-1].confidence >= .25], 0)
        np.testing.assert_allclose(v, [0., -7.2], atol=.65)

    def test_ego_compensation(self):
        flow = GridFlow(lags=(6,))
        flow.step(sample(0, y=7.2))
        r = flow.step(sample(6, y=4.8, pose=np.array([0., 2.4, 0.])))
        self.assertGreater(r.confidence.max(), .5)
        self.assertLess(np.abs(r.velocity).max(), .08)
        with self.assertRaises(ValueError):
            flow.step(sample(6))

    def test_stop_needs_diverse_exposures_and_can_release(self):
        solver = MotionCheck()
        p = sample(0)
        y, x = (int(z) for z in to_pixel([9, 4])[::-1])
        raw = Estimate.empty()
        raw.velocity[y, x] = [0, -9]
        raw.confidence[y, x] = .9
        votes = np.tile(np.float32([y, x, 0, 1, 0, 10, 10, .9]), (9, 1))
        first = solver.step(p, raw, votes)
        self.assertEqual(first.confidence[y, x], 0.)
        second = solver.step(sample(1), raw, votes)
        self.assertEqual(classify(second.velocity, second.confidence)[y, x], STATIONARY)
        votes[:, 4] = -9.
        third = solver.step(sample(2), raw, votes)
        self.assertEqual(classify(third.velocity, third.confidence)[y, x], MOVING)
        self.assertLess(third.velocity[y, x, 1], -8.)
        with self.assertRaises(ValueError):
            solver.step(sample(1), raw, votes)

    def test_no_ray_and_no_grid_are_unknown(self):
        f = MotionCheck()
        for k in (0, 1, 6, 20):
            r = f.step(sample(k), Estimate.empty(), np.empty((0, 8), 'f'))
            self.assertTrue(np.all(classify(r.velocity, r.confidence) == UNKNOWN))

    def test_request_one_group_at_a_time(self):
        class TestRig:
            def normalize(self, images):
                return images

            def pool(self, depth, feat):
                np.testing.assert_array_equal(depth, [1, 0, 1, 1, 1, 1])
        class TestNetwork:
            def encode(self, x):
                return np.ones(6), None

            def decode(self, ignored):
                return np.zeros(16), np.zeros(1), np.ones(1)
        def groups():
            a = np.ones((6, 1, 1, 1), np.uint8)
            a[1] = 0
            yield a
            raise AssertionError('attempted lookahead')
        packet = next(forward(TestNetwork(), TestRig(), groups(), 2))
        self.assertFalse(packet['active'][1])


if __name__ == '__main__':
    main()
