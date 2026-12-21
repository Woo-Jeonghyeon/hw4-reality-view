"""Regression tests for causal visibility, collisions and sky-edge sampling."""
import unittest

import numpy as np

from export_hw4_observed_sky import support_bytes, valid_sky_sample
from hw4_display_continuity import DisplayContinuity, protect_neighbours
from hw4_track_visibility import collides


class Ego:
    def __init__(self, seq):
        self.seq = seq

    def pose(self, delay=0.):
        return np.zeros(3)

    def relative(self, xy, velocity):
        return np.r_[xy, velocity]


def sample(stamp, vehicle=1, x=0.):
    return [vehicle, 0, x, 20., 0., x, 20., 0., 0., 0., 0., 0.,
            0, 'stopped', 'observe', stamp, .3, 'observed']


def observed(stamp, vehicle=1):
    return [vehicle, 0, stamp, .98, .1, .3, .93, 'observed']


def camera(vehicle):
    return {'front': [dict(id=7, track_id=vehicle, box=[280, 160, 360, 210])]}


class TestDisplay(unittest.TestCase):
    def setUp(self):
        self.gate = DisplayContinuity({})
        self.size = np.array([1.85, 4.6, 1.55])
        self.bodies = {f'{n}/0': {'size': self.size} for n in (1, 2)}
        self.conflict = [1, 0, 8, 0., .1, .3, 0., 'conflict']

    def feed(self, n, rows, decisions, images=None):
        return self.gate.step(Ego(n), 0., rows, decisions, images or {}, self.bodies)

    def establish(self, images=None):
        for n in range(1, 9):
            rows = [sample(n)]
            self.assertEqual(self.feed(n, rows, [observed(n)], images), rows)

    def test_bridge_never_refreshes_anchor(self):
        self.establish()
        result = self.feed(9, [], [self.conflict])
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0][12], result[0][15]), (1, 8))
        self.assertFalse(self.feed(18, [], [self.conflict]))
        self.assertFalse(self.feed(19, [], [self.conflict]))

    def test_unknown_or_stale_anchor(self):
        self.assertFalse(self.feed(1, [], [[1, 0, 0, 0., .1, .3, 0., 'conflict']]))
        self.feed(2, [sample(2)], [observed(2)])
        self.feed(3, [sample(3)], [observed(3)])
        self.assertFalse(self.feed(4, [], [[1, 0, 2, 0., .1, .3, 0., 'occupied']]))

    def test_same_image_track_cannot_support_two_vehicles(self):
        self.establish(camera(1))
        rows = [sample(9, 2, x=5.)]
        self.assertEqual(self.feed(9, rows, [self.conflict, observed(9, 2)], camera(2)), rows)

    def test_current_measurement_wins(self):
        self.establish()
        rows = [sample(9, 2)]
        self.assertEqual(self.feed(9, rows, [self.conflict, observed(9, 2)]), rows)
        self.assertEqual(self.gate.reasons[1, 0], 'overlap')

    def test_seam_needs_evidence(self):
        self.establish()
        row = sample(8)
        row[12], row[17] = 1, 'seam'
        self.feed(9, [row], [[1, 0, 8, .91, .1, .3, .61, 'seam']])
        result = self.feed(10, [], [[1, 0, 8, .86, .1, .3, .51, 'uncertain']])
        self.assertEqual(result[0][17], 'seam')
        self.assertFalse(self.feed(11, [], []))

    def test_ordinary_uncertainty_stays_hidden(self):
        self.establish()
        self.assertFalse(self.feed(9, [], [[1, 0, 8, .86, .1, .3, .51, 'uncertain']]))

    def test_clearance_needs_independent_sightings_and_small_displacement(self):
        self.establish()
        track = self.gate.live[1, 0]
        poses = (Ego(9).pose(),) * 2
        candidate = sample(8)
        neighbour = sample(9, 2, x=1.47)
        pair = [(neighbour, self.size)]
        self.assertIsNone(protect_neighbours(candidate, track, pair, set(), poses))
        adjusted, offset = protect_neighbours(candidate, track, pair, {(2, 0)}, poses)
        self.assertLess(np.linalg.norm(offset), .1 * self.size[0])
        self.assertFalse(collides(adjusted, self.size, neighbour, self.size))
        self.assertEqual(candidate, sample(8))
        pair = [(sample(9, 2, x=1.), self.size)]
        self.assertIsNone(protect_neighbours(candidate, track, pair, {(2, 0)}, poses))

    def test_invalid_clock(self):
        self.establish()
        with self.assertRaises(ValueError):
            self.feed(8, [], [])
        with self.assertRaises(ValueError):
            self.feed(9, [sample(10)], [observed(10)])


class TestSky(unittest.TestCase):
    def test_partial_border_samples(self):
        mask = np.ones((3, 3))
        grid = np.array([[[-.25, 1.], [0., 1.], [2., 2.], [2., 2.25]]], dtype='f')
        np.testing.assert_array_equal(valid_sky_sample(mask, grid), [[0, 1, 1, 0]])

    def test_empty_sky(self):
        frame = np.zeros((2, 4, 9, 4), dtype=np.uint8)
        self.assertEqual(support_bytes(frame, np.pi/3.), frame.tobytes())


if __name__ == '__main__':
    unittest.main()
