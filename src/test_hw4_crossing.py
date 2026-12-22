"""Synthetic direction regressions. No recording, identities or offsets required."""

import unittest
from math import pi
from types import SimpleNamespace

import numpy as np

from hw4_vehicle_motion import angle, local_pose, rot, world_pose
from hw4_crossing import DirectionBank
from hw4_pose_continuity import Transitions
from hw4_track_visibility import collides


LENS = np.array([580.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0])
DIM = np.array([1.86, 4.62, 1.55])


def ego_at(x=0.0, y=0.0, yaw=0.0, speed=0.0):
    def pose(dt=0.0):
        return np.array([x + dt * speed * np.sin(yaw), y + dt * speed * np.cos(yaw), yaw])

    def relative(point, velocity):
        r = rot(yaw)
        return np.r_[(point - pose()[:2]) @ r, velocity @ r - [0.0, speed]]

    return SimpleNamespace(pose=pose, relative=relative, speed=speed)


def packet(
    t,
    x,
    direction,
    ego=None,
    clipped=False,
    pred=False,
    yaw=0.0,
    key=73,
    delay=0.012,
    length=None,
    mask=True,
    score=0.92,
    speed=0.0,
    y=30.0,
    facing=True,
):
    ego = ego or ego_at()
    width = 4.55 if length is None else length
    point = np.array([x, y])
    p = local_pose(point, yaw, ego.pose())
    s = local_pose(point, yaw, ego.pose(delay))
    v = np.array([speed, 0.0])
    row = [key, 0, *s, *p, *v, *ego.relative(point, v)[2:], int(pred), "moving"]
    scale = LENS[0] / p[1]
    l = 319.5 + scale * (p[0] - width * 0.5)
    r = l + scale * width
    if clipped:
        r = 640
    a = 207.5
    b = a + scale * 1.56
    shape = [
        (0.0, 0.75),
        (0.02, 0.25),
        (0.18, 0.17),
        (0.33, 0.0),
        (0.61, 0.0),
        (0.75, 0.32),
        (0.98, 0.44),
        (1.0, 0.74),
        (0.92, 0.82),
        (0.88, 1.0),
        (0.75, 1.0),
        (0.70, 0.84),
        (0.29, 0.84),
        (0.22, 1.0),
        (0.11, 1.0),
        (0.09, 0.84),
    ]
    points = [[l + (r - l) * (u if direction > 0 else 1.0 - u), a + (b - a) * h] for u, h in shape]
    if not facing:
        points = [[l, a], [r, a], [r, b], [l, b]]
    m = dict(box=[l, a, r, b], score=score, poly=points if mask else [], cls=2)
    return t, ego, delay, [row], [[("cam", 9)]], {("cam", 9): m}, [DIM]


class DirectionTests(unittest.TestCase):
    def test_crossing_both_directions(self):
        for sign in (-1, 1):
            bank = DirectionBank({"cam": LENS})
            for k in range(33):
                t = k / 30.0
                args = packet(t, sign * (7.0 * t - 4.0), sign)
                out = bank.step(*args)[0]
                self.assertEqual(args[3][0][4], 0.0, "changed input")
                self.assertEqual(out[:2], args[3][0][:2])
            self.assertLess(abs(angle(out[7] - sign * pi / 2)), 0.36)
            self.assertLess(abs(angle(out[4] - out[7])), 0.03)

    def test_no_support_no_rotation(self):
        for args in (dict(length=1.85), dict(score=0.2), dict(clipped=True), dict(mask=False)):
            bank = DirectionBank({"cam": LENS})
            for k in range(30):
                msg = packet(k / 30.0, 0.16 * k, 1, **args)
                self.assertEqual(bank.step(*msg), msg[3])

    def test_head_on_or_symmetric_stationary_does_not_resolve_a_sign(self):
        bank = DirectionBank({"cam": LENS})
        for k in range(25):
            msg = packet(k / 30.0, 2.0, 1, facing=False)
            self.assertEqual(bank.step(*msg), msg[3])

    def test_prediction_without_a_mask_cannot_learn_or_jump(self):
        bank = DirectionBank({"cam": LENS})
        for k in range(32):
            msg = packet(k / 30.0, 0.21 * k, 1)
            old = bank.step(*msg)[0]
        for k in range(32, 38):
            t, ego, delay, rows, _, _, dims = packet(k / 30.0, 0.21 * k, 1, pred=True)
            nxt = bank.step(t, ego, delay, rows, [[]], {}, dims)[0]
            self.assertEqual(nxt[12:], rows[0][12:])
            self.assertLess(abs(angle(nxt[7] - old[7])), 0.05)
            old = nxt
        self.assertGreater(old[7], 1.0)

    def test_a_new_identity_does_not_inherit_a_turn(self):
        bank = DirectionBank({"cam": LENS})
        for k in range(31):
            bank.step(*packet(k / 30.0, 0.18 * k, 1))
        new = packet(1.05, 5.0, 1, key=74, mask=False)
        self.assertEqual(bank.step(*new), new[3])

    def test_malformed_order_rejected(self):
        bank = DirectionBank({"cam": LENS})
        bank.step(*packet(0.1, 0.0, 1))
        with self.assertRaises(ValueError):
            bank.step(*packet(0.1, 1.0, 1))


class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.b = Transitions({"cam": LENS})
        self.ego = ego_at()

    def frame(
        self,
        k,
        x,
        yaw=None,
        mode="own",
        sid=1,
        obstacle=False,
        key=5,
        delta=0.0,
        yaw0=0.0,
        stereo=False,
    ):
        t = k / 30.0
        rows = [packet(t, x, 1, key=key, yaw=yaw0)[3][0]]
        goal = [packet(t, x + delta, 1, key=key, yaw=yaw)[3][0]] if yaw is not None else list(rows)
        if obstacle:
            other = packet(t, x + float(obstacle), 1, key=8)[3][0]
            rows.append(other)
            goal.append(other)
        cameras = ["cam", "other"] if stereo else ["cam"]
        refs = [[(c, 11) for c in cameras] for _ in rows]
        masks = {(c, 11): dict(box=[0, 0, 36, 23], score=0.6) for c in cameras}
        obs = {} if yaw is None else {0: (sid, (41, 0), ("source", 2), 6, mode, 0.0, True)}
        snapshot = [tuple(r) for r in rows]
        result = self.b.apply(t, self.ego, 0.012, rows, [DIM] * len(rows), goal, obs, refs, masks)
        self.assertEqual([tuple(r) for r in rows], snapshot)
        self.assertEqual(result[0][:2], rows[0][:2])
        self.assertEqual(result[0][12:], rows[0][12:])
        if obstacle:
            self.assertFalse(collides(result[0], DIM, result[1], DIM))
        return result[0]

    def test_bad_range_innovation_without_a_heading(self):
        self.frame(0, 0.0)
        observed = self.frame(1, 1.6)
        self.assertLess(abs(observed[5]), 0.9)
        for k in range(2, 21):
            observed = self.frame(k, 1.6)
        self.assertAlmostEqual(observed[5], 1.6, places=2)

    def test_presentation_cannot_extrapolate_a_second_position_jump(self):
        self.frame(0, 0.0)
        r = packet(1 / 30.0, 0.71, 1, key=5)[3][0]
        r[2] = 1.07
        result = self.b.apply(1 / 30.0, self.ego, 0.012, [r], [DIM], [r], {}, [[]], {})[0]
        self.assertAlmostEqual(result[5], 0.71, places=4)
        self.assertAlmostEqual(result[2], result[5], places=4)

    def test_one_inconsistent_view_does_not_reset_orientation(self):
        self.frame(0, 0.0)
        for k in range(1, 31):
            prev = self.frame(k, 0.0, 1.45)
        wrong = self.frame(31, 0.0, -1.45, mode="join", sid=3)
        self.assertGreater(prev[7], 1.35)
        self.assertLess(abs(angle(wrong[7] - prev[7])), 0.05)

    def test_return_from_occlusion_is_gradual(self):
        prev = self.frame(0, 0.0)
        for k in range(1, 36):
            cur = self.frame(k, 0.0, 1.50, delta=3.0, stereo=True)
            self.assertLess(abs(angle(cur[4] - prev[4])), 0.14)
            self.assertLess(abs(cur[5] - prev[5]), 0.8)
            prev = cur
        self.assertGreater(cur[7], 1.40)
        self.assertGreater(cur[5], 2.7)

    def test_short_prediction_gap_preserves_confirmed_direction(self):
        for k in range(32):
            old = self.frame(k, 0.0, -1.50)
        for k in range(32, 35):
            cur = self.frame(k, 0.0)
        self.assertLess(abs(angle(cur[7] - old[7])), 0.06)
        self.assertLess(abs(self.frame(35, 0.0, key=10)[7]), 0.01)

    def test_wrap_shortest_way(self):
        self.frame(0, 0.0, yaw0=pi - 0.01)
        r = self.frame(1, 0.0, -pi + 0.04, yaw0=pi - 0.01)
        self.assertLess(abs(angle(r[7] - pi)), 0.06)

    def test_lost_proposal_cannot_restore_old_range_in_one_frame(self):
        for k in range(26):
            prev = self.frame(k, 0.0, 1.35, delta=8.1, stereo=True)
        self.assertGreater(prev[5], 6.0)
        nxt = self.frame(26, 0.0, obstacle=-3.0)
        self.assertLess(abs(prev[5] - nxt[5]), 0.8)

    def test_new_neighbour_cannot_reset_established_pose(self):
        for k in range(32):
            prev = self.frame(k, 0.0, 1.45, delta=6.0, stereo=True)
        nxt = self.frame(32, 0.0, 1.45, delta=6.0, obstacle=8.4, stereo=True)
        self.assertLess(abs(nxt[5] - prev[5]), 0.8)
        self.assertLess(abs(angle(nxt[7] - prev[7])), 0.1)

    def test_large_single_view_range_disagreement_is_discounted(self):
        # Even a consistent angular fit cannot establish a 20 m range offset.
        self.frame(0, 0.0)
        for k in range(1, 80):
            r = self.frame(k, 0.0, 1.4, delta=20.0)
        self.assertLess(abs(r[5]), 0.25)
        self.assertGreater(r[7], 1.3)

    def test_other_stationary_silhouette_cannot_reverse_the_hood(self):
        for k in range(25):
            self.frame(k, 0.0, 1.68)
        for k in range(25, 55):
            r = self.frame(k, 0.0, 1.68 - pi, mode="join", sid=5)
        self.assertLess(abs(angle(r[7] - 1.68)), 0.15)

    def test_new_silhouette_cannot_move_an_unobserved_parked_track(self):
        for k in range(4):
            t = k / 30.0
            row = packet(t, 1.0, 1, pred=bool(k))[3][0]
            row[13] = "stopped"
            other = packet(t, 2.0, 1, y=25, yaw=1.26, speed=1.4)[3][0]
            obs = {0: (7, (73, 0), ("cam", 4), 19, "own", 0.0, True)} if k else {}
            result = self.b.apply(
                t, self.ego, 0.012, [row], [DIM], [other] if k else [row], obs, [[]], {}
            )
            self.assertEqual(result, [row])

    def test_stationary_side_fit_cannot_drag_a_parked_car_along_the_ray(self):
        for k in range(32):
            t = k / 30.0
            ego = ego_at(y=t * 8, speed=8)
            row = packet(t, 1.0, 1, ego=ego)[3][0]
            row[13] = "unknown" if k < 10 else "stopped"
            proposal = packet(t, 1.0, 1, ego=ego, y=25, yaw=1.26)[3][0]
            obs = {0: (7, (73, 0), ("cam", 4), 19, "own", 0.0, True)} if k else {}
            result = self.b.apply(
                t,
                ego,
                0.012,
                [row],
                [DIM],
                [proposal] if k else [row],
                obs,
                [[("cam", 4)]],
                {("cam", 4): dict(box=[299, 155, 346, 178], score=0.90)},
            )[0]
            centre, yaw = world_pose(result[5:8], ego.pose())
            self.assertLess(np.linalg.norm(centre - [1.0, 30.0]), 0.45)
        self.assertGreater(yaw, 1.1)

    def test_separating_observations_share_a_large_range_correction(self):
        # The first estimates overlap. A second exposure separates them,
        # with most of the measured correction going to the latter vehicle.
        last = []
        for k, points in enumerate(((0.0, 0.48), (-0.18, 1.77), (-0.18, 1.77))):
            rows = [packet(k / 30.0, x, 1, key=j)[3][0] for j, x in enumerate(points)]
            refs = [[("cam", i)] for i in range(2)]
            masks = {("cam", i): dict(box=[0, 0, 36, 23], score=0.6) for i in range(2)}
            current = self.b.apply(k / 30.0, self.ego, 0.012, rows, [DIM, DIM], rows, {}, refs, masks)
            if k:
                self.assertFalse(collides(current[0], DIM, current[1], DIM))
                for before, after in zip(last, current):
                    self.assertLess(abs(after[5] - before[5]), 0.9)
            last = current


if __name__ == "__main__":
    unittest.main()
