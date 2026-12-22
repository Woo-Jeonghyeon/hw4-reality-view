"""A crosswise initial heading needs support from independent parked bodies."""
import unittest
from math import pi
from types import SimpleNamespace

import numpy as np


def box(width):
    return SimpleNamespace(camera='side', box=np.array([40., 105., 80., 135.]),
                           projected=np.array([40., 105., 40.+width, 135.]), partial=False)


class RowAxisTest(unittest.TestCase):
    def setUp(self):
        from hw4_parking_axis import ParkingAxis
        self.row = ParkingAxis()

    def sample(self, key, x, y, vote=True, state='stopped', tick=1.):
        a, b = (box(83.), box(44.)) if vote else (box(44.), box(83.))
        self.row.remember(key, tick, state, [x, y], [a], [b])

    def decide(self, x=19., time=1.5, **kwargs):
        values = dict(eye=np.zeros(3), xy=np.array([x, 7.]), yaw=0., speed=.5,
                      length=4.6, current=[box(60.)], alternate=[box(50.)])
        return self.row.propose(time, **dict(values, **kwargs))

    def test_need_distinct_stopped_neighbours_and_persistent_shape_evidence(self):
        self.sample(1, 19., 0.)
        self.sample(2, 19., -5.)
        self.assertIsNone(self.decide())
        self.sample(1, 19., 0., tick=1.1)
        self.sample(3, 19., -4., state='moving')
        self.assertIsNone(self.decide())
        self.sample(2, 19., -5., tick=1.1)
        self.assertAlmostEqual(self.decide(), -pi/2)
        self.assertIsNone(self.decide(speed=8.))
        self.assertIsNone(self.decide(x=2.))
        self.assertIsNone(self.decide(time=5.))

    def test_mirrored_row_faces_the_road_and_respects_an_opposing_image(self):
        for t in (1., 1.1, 1.2):
            self.sample(1, -20., -5., tick=t)
            self.sample(2, -19., -1., tick=t)
        self.assertAlmostEqual(self.decide(x=-19.), pi/2)
        self.assertIsNone(self.decide(x=-19., current=[box(40.)], alternate=[box(82.)]))
        self.assertIsNone(self.decide(x=19.))
        self.sample(2, -19., -1., state='moving', tick=1.25)
        self.assertIsNone(self.decide(x=-19.))

    def test_slow_traffic_without_transverse_evidence_is_not_a_parking_lot(self):
        for t in (1., 1.1, 1.2):
            for i in range(4):
                self.sample(i, 14., 5.*i, False, tick=t)
        self.assertIsNone(self.decide(x=14.))

    def test_no_repeated_votes_from_one_stationary_car(self):
        for k in range(10):
            self.sample(1, 19., -3., tick=1.+k/30.)
        self.assertIsNone(self.decide())


if __name__ == '__main__':
    unittest.main()
