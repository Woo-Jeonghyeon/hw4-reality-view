"""Synthetic regressions for causal multi-view observations and motion."""
import math
import unittest

import numpy as np

from hw4_fixed_calibration import physical_models
from hw4_frame_tracking import box_points, project
from hw4_vehicle_motion import local_pose, rot


SIZE = np.array([1.85, 4.6, 1.55])


def detected(model, capture, point, yaw, size=SIZE):
    """Independent fixture using the original camera projection."""
    x, y, heading = local_pose(point, yaw, capture)
    corners = box_points(np.array([x, y]), rot(heading).T, *size)
    pixels, _ = project(model, corners)
    return np.r_[pixels.min(axis=0), pixels.max(axis=0)]


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.models = physical_models()
        self.ego = np.array([12., -19., .92])

    def test_all_six_lenses_match_reference_and_world_derivative(self):
        from hw4_body_projection import Rig
        rig = Rig(self.models)
        cams = list(self.models)
        points = []
        for cam in cams:
            m = self.models[cam]
            heading = self.ego[2] + math.radians(m[1])
            points.append([*(self.ego[:2] + rot(heading) @ [3., 19.]), heading + .48])
        sizes = np.broadcast_to(SIZE, (len(points), 3))
        boxes, jac, depth = rig.envelopes(cams, self.ego, np.asarray(points), sizes)
        self.assertTrue(np.all(depth > 2.))
        for i, (cam, (x, y, yaw)) in enumerate(zip(cams, points)):
            point = np.array([x, y])
            ref = detected(self.models[cam], self.ego, point, yaw)
            np.testing.assert_allclose(boxes[i], ref, atol=1.e-6)
            for axis, step in enumerate(1.e-5 * np.eye(2)):
                up = detected(self.models[cam], self.ego, point + step, yaw)
                down = detected(self.models[cam], self.ego, point - step, yaw)
                np.testing.assert_allclose(jac[i, :, axis], (up - down) / 2.e-5,
                                           rtol=1.e-5, atol=1.e-6)

    def test_clipped_silhouette_cannot_supply_centre_or_range(self):
        from hw4_body_projection import Rig
        rig = Rig(self.models)
        poses = np.array([[0., 26., .1]])
        refs = [[('front', 8)]]
        for box in [[0., 188., 45., 240.], [552., 189., 640., 242.],
                    [121., 360., 205., 416.], [320., 201., 322., 202.]]:
            obs = {('front', 8): dict(box=box, score=.8)}
            views = rig.views(np.zeros(3), poses, [SIZE], refs, obs)
            self.assertFalse(views[0])

    def test_behind_camera_and_empty_associations_are_ignored(self):
        from hw4_body_projection import Rig
        rig = Rig(self.models)
        data = {('front', 9): dict(box=[200., 180., 249., 245.], score=.8)}
        positions = np.array([[0., -32., .3], [0., 20., 0.]])
        views = rig.views(np.zeros(3), positions, [SIZE, SIZE], [[('front', 9)], []], data)
        self.assertEqual([len(v) for v in views], [0, 0])
        self.assertEqual(rig.views(np.zeros(3), [], [], [], {}), [])

    def test_subpixel_translation_at_rotated_ego_is_recovered_in_world_axes(self):
        from hw4_body_projection import Rig
        rig = Rig(self.models)
        pos = self.ego[:2] + rot(self.ego[2]) @ [2., 20.]
        yaw = self.ego[2] + .45
        point = pos + np.array([.002, -.003])
        pixels = detected(self.models['front'], self.ego, point, yaw)
        obs = {('front', 9): dict(box=pixels, score=.8)}
        views = rig.views(self.ego, np.array([[*pos, yaw]]), [SIZE], [[('front', 9)]], obs)
        self.assertEqual(len(views[0]), 1)
        v = views[0][0]
        np.testing.assert_allclose(np.linalg.solve(v.jac, v.error), point-pos, atol=3.e-6)
        self.assertEqual(v.camera, 'front')

    def test_partial_box_uses_the_one_visible_horizontal_edge(self):
        from hw4_body_projection import Rig
        rig = Rig(self.models)
        ego = np.zeros(3)
        for side in (-1, 1):
            for x in np.linspace(0., 36., 360):
                point = np.array([x*side, 16.])
                box = detected(self.models["front"], ego, point, .15)
                if box[0] < -5. or box[2] > 645.:
                    break
            left = side == -1
            self.assertTrue(box[0] < 0 if left else box[2] > 640.)
            visible = 2 if left else 0
            box[::2] = np.clip(box[::2], 0., 640.)
            box[visible] += 1.45
            assignment = [[('front', 11)]]
            obs = {('front', 11): dict(box=box, score=.81)}
            self.assertFalse(rig.views(ego, [[*point, .15]], [SIZE], assignment, obs)[0])
            view, = rig.views(ego, [[*point, .15]], [SIZE], assignment, obs, partial=True)[0]
            self.assertTrue(view.partial)
            np.testing.assert_allclose(view.jac[0], view.edges[visible])
            self.assertAlmostEqual(view.error[0], 1.45, places=5)
            self.assertGreater(view.sigma[0], 4.)

    def test_partial_mode_rejects_both_sides_or_truncated_bottom(self):
        from hw4_body_projection import Rig
        rig = Rig(self.models)
        for box in ([0, 100, 640, 200], [0, 150, 84, 416], [0, 140, 4, 171]):
            obs = {('front', 7): dict(box=box, score=.8)}
            self.assertFalse(rig.views(np.zeros(3), [[0., 20., 0.]], [SIZE],
                                       [[('front', 7)]], obs, partial=True)[0])

    def test_mask_confidence_and_foreshortening_reduce_trust(self):
        from hw4_body_projection import Rig
        rig = Rig(self.models)
        pos = np.array([0., 21.])
        pixels = detected(self.models['front'], np.zeros(3), pos, .1)

        def sample(score, width):
            edges = pixels.copy()
            edges[0] += width
            edges[2] -= width
            obs = {('front', 1): dict(box=edges, score=score)}
            return rig.views(np.zeros(3), np.array([[*pos, .1]]), [SIZE],
                             [[('front', 1)]], obs)[0][0]

        sharp = sample(.92, 0.)
        self.assertLess(sharp.sigma[0], sample(.32, 0.).sigma[0])
        self.assertLess(sharp.sigma[0], sample(.92, 25.).sigma[0])


if __name__ == '__main__':
    unittest.main()
