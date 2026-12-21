"""Data-free regression tests for the calibrated multi-camera association."""
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from hw4_frame_tracking import box_points, project
from hw4_joint_footprints import protect, translated
from hw4_joint_matching import JointTracker, image_evidence
from hw4_track_visibility import collides
from hw4_vehicle_motion import rot


class Ego:
    def __init__(self, seq):
        self.seq = seq

    def pose(self, delay=0.):
        return np.zeros(3)

    def relative(self, xy, velocity):
        return np.r_[xy, velocity]


def sample(stamp, vehicle, x=0., y=20.):
    return [vehicle, 0, x, y, 0., x, y, 0., 0., 0., 0., 0.,
            0, 'stopped', 'observe', stamp, .3, 'observed']


def body(lock, width=1.85):
    return dict(lock=lock, size=[width, 4.6, 1.55], paint=[.3, .3, .3], cls=2)


class SyntheticRig(unittest.TestCase):
    def setUp(self):
        # Overlapping cameras, identical vehicles and no lookahead. Vary the
        # mounts and yaw. A pixel copy between cameras is an incorrect match.
        self.models = {c: np.array([495., i*4., 0., 0., 1.45, .49, i*.3, 0.])
                       for i, c in enumerate(('front', 'left_pillar', 'right_pillar',
                                              'left_repeater', 'right_repeater', 'back'))}
        self.tracker = JointTracker(self.models)

    def packet(self, detections):
        images = {cam: [] for cam in self.models}
        masks = {cam: [] for cam in self.models}
        for cam, local, identity, x in detections:
            uv, _ = project(self.models[cam], box_points(np.array([x, 20.]), rot(0.).T,
                                                        *body(1)['size']))
            l, t, r, b = np.r_[uv.min(0), uv.max(0)].round().astype(int).tolist()
            shared = dict(box=[l, t, r, b], cls=2)
            images[cam].append(dict(shared, id=local, track_id=identity, score=.94))
            masks[cam].append(dict(shared, poly=[[l, t], [r, t], [r, b], [l, b]]))
        return images, masks

    def feed(self, t, rows, detections, *, reverse=False, bodies=None):
        images, masks = self.packet(detections)
        if reverse:
            images = {c: images[c][::-1] for c in reversed(images)}
            masks = {c: masks[c][::-1] for c in reversed(masks)}
            rows = rows[::-1]
        if bodies is None:
            bodies = {f'{r[0]}/0': body(1) for r in rows}
        return self.tracker.step(Ego(t), .01, rows, images, masks, bodies, [])

    def establish(self, n=8):
        for t in range(1, n+1):
            self.feed(t, [sample(t, 1)], [('front', 2, 1, 0.)])

    def test_new_lens_continues_locked_body(self):
        self.establish()
        rows, links, assigned = self.feed(
            9, [sample(9, 8)], [('left_pillar', 13, 8, 0.)], bodies={'8/0': body(9, 2.1)})
        self.assertEqual([r[:2] for r in rows], [[1, 0]])
        self.assertEqual(links, [[8, 0]])
        self.assertEqual(assigned, [[('left_pillar', 13)]])
        self.assertEqual(self.tracker.bodies, {'1/0': body(1)})

    def test_joint_detection_has_one_owner_per_view(self):
        self.establish()
        refs = [('front', 2, 1, 0.), ('right_pillar', 8, 4, 0.)]
        rows, _, assigned = self.feed(9, [sample(9, 1), sample(9, 4)], refs)
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(assigned[0]), {('front', 2), ('right_pillar', 8)})
        refs = [('front', 2, 1, 0.), ('front', 9, 4, 3.)]
        rows, _, _ = self.feed(10, [sample(10, 1), sample(10, 4, 3.)], refs)
        self.assertEqual([r[0] for r in rows], [1, 4])

    def test_independent_neighbours_and_camera_order(self):
        def run(reverse):
            self.tracker = JointTracker(self.models)
            for i in range(1, 7):
                self.feed(i, [sample(i, 1), sample(i, 2, 3.)],
                          [('front', 1, 1, 0.), ('front', 2, 2, 3.)], reverse=reverse)
            return self.feed(7, [sample(7, 8), sample(7, 5, 3.)],
                             [('right_pillar', 5, 5, 3.), ('right_pillar', 8, 8, 0.)],
                             reverse=reverse)
        a = run(False)
        self.assertEqual(a, run(True))
        self.assertEqual(a[1], [[8, 0], [5, 0]])

    def test_masks_do_not_invent_or_refresh_measurements(self):
        self.assertFalse(self.feed(0, [], [('back', 99, None, 0.)])[0])
        self.establish()
        for t in range(9, 14):
            rows, links, _ = self.feed(t, [], [('front', 2, None, 0.)])
            self.assertEqual(links, [None])
            self.assertEqual(rows[0][12:16], [1, 'stopped', 'predict', 8])
        for t in range(14, 36):
            rows, _, _ = self.feed(t, [], [])
        self.assertFalse(rows)
        self.assertFalse(self.feed(36, [], [('front', 2, None, 0.)])[0])

    def test_clock_and_packet_validation(self):
        self.establish()
        with self.assertRaises(ValueError):
            self.feed(8, [], [])
        with self.assertRaises(ValueError):
            self.feed(9, [sample(10, 1)], [])
        # A malformed packet must not consume its clock slot.
        self.feed(9, [sample(9, 1)], [('front', 2, 1, 0.)])
        with self.assertRaises(ValueError):
            self.feed(10, [sample(10, 5)], [], bodies={'5/0': body(11)})
        with self.assertRaises(ValueError):
            self.tracker.step(Ego(11), 0., [], {}, {}, {}, [])
        images, masks = self.packet([('front', 2, 3, 0.)])
        masks['front'][0]['box'] = [0, 1, 2, 3]
        with self.assertRaises(ValueError):
            image_evidence(images, masks)

    def test_velocity_uses_final_position_in_turn(self):
        class Turning(Ego):
            def relative(self, xy, velocity):
                return np.r_[xy, velocity + np.array([-xy[1], xy[0]]) * .2]

        def move(base, proposed, sizes):
            return [translated(proposed[0], np.array([.2, -.1]))]

        images, masks = self.packet([('front', 2, 1, 0.)])
        with patch('hw4_joint_matching.protect', side_effect=move):
            rows, _, _ = self.tracker.step(
                Turning(1), 0., [sample(1, 1)], images, masks, {'1/0': body(1)}, [])
        np.testing.assert_allclose(rows[0][10:12], [-3.98, .04], atol=1e-6)

    def test_inactive_tracks_leave_online_state(self):
        self.establish()
        self.feed(9, [sample(9, 8)], [('left_pillar', 13, 8, 0.)])
        self.feed(80, [], [])
        self.assertFalse(self.tracker.alias)
        self.assertFalse(self.tracker.bodies)
        self.assertFalse(self.tracker.states)
        self.assertFalse(self.tracker.last_input)

    def test_both_footprint_clocks(self):
        size = np.array(body(1)['size'])
        rows = [sample(1, 1), sample(1, 2, 2.1)]
        for exposure, display in ((1.4, 1.7), (1.7, 1.4), (1.4, 1.4)):
            trial = deepcopy(rows)
            trial[1][2], trial[1][5] = display, exposure
            trial[1][12] = 1
            saved = deepcopy(trial)
            adjusted = protect(rows, trial, [size, size])
            self.assertFalse(collides(adjusted[0], size, adjusted[1], size))
            self.assertEqual(trial, saved)
            self.assertLess(abs(adjusted[0][2]), .08)
            self.assertEqual(adjusted[1][7:], saved[1][7:])


if __name__ == '__main__':
    unittest.main()
