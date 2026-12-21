"""Small synthetic tests for the paired causal world-motion pass."""
import math
import unittest

import numpy as np

from audit_hw4_world import evaluate
from hw4_frame_tracking import box_points, project
from hw4_track_visibility import collides
from hw4_vehicle_motion import angle, local_pose, rot, world_pose
from hw4_world_motion import Body, Parking, WorldMotionBank, admit, along_ray


SIZE = np.array([1.85, 4.6, 1.55])
MODELS = {"a": np.array([495., 0., 0., 0., 1.45, .49, 0., 0.]),
          "b": np.array([495., 7., 0., 0., 1.45, .49, .5, .2])}


class Ego:
    def __init__(self, t, rate=.07, speed=8.):
        self.t, self.rate, self.speed = t, rate, speed

    def pose(self, dt=0.):
        t = self.t + dt
        return np.array([.1*t, self.speed*t, self.rate*t])

    def relative(self, xy, velocity):
        p = self.pose()
        r = (xy - p[:2]) @ rot(p[2])
        v = (velocity - np.array([.1, self.speed])) @ rot(p[2])
        v += self.rate * np.array([-r[1], r[0]])
        return np.r_[r, v]


def packet(ego, xy=(4., 30.), yaw=0., velocity=(0., 0.), state="stopped",
           blind=False, uid=1, segment=0):
    p = local_pose(np.asarray(xy), yaw, ego.pose())
    return [uid, segment, *p, *p, *velocity, 0., 0., int(blind), state, 0, 0, 1., 2]


def advance(bank, ego, rows, delay=0., refs=None, boxes=None):
    return bank.step(ego.t, ego, delay, rows, refs or [[] for _ in rows],
                     boxes or {}, [SIZE for _ in rows])


class WorldTest(unittest.TestCase):
    def test_validation_leaves_missing_exposures_unobserved(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from validate_hw4_world_drive import CAMERAS, check_interval
        from export_hw4_aligned import exposures

        streams = {name: SimpleNamespace(mapping={10: 0, 11: 1, 12: 2}, read=Mock())
                   for name in CAMERAS}
        lags = dict.fromkeys(CAMERAS, 0)
        cam = 'right_pillar'
        streams[cam].mapping = {10: 0, 12: 1}
        check_interval(streams, [10, 11, 12], lags)
        images, stamps = exposures(streams, 11, lags)
        self.assertIsNone(stamps[cam])
        self.assertFalse(images[cam].any())
        streams[cam].read.assert_not_called()
        self.assertEqual(stamps['front'], 11)
        streams['front'].read.assert_called_once_with(11)
        with self.assertRaises(ValueError):
            check_interval(streams, [9, 10, 11], lags)
        with self.assertRaises(ValueError):
            check_interval(streams, [11], lags)

    def setUp(self):
        self.bank = WorldMotionBank(MODELS)

    def test_locked_world_with_ego_yaw_and_missing_observations(self):
        for k in range(32):
            ego = Ego(k / 30.)
            # A forecast from upstream must not displace the parked car.
            row = packet(ego, xy=(4. + 2.*k, 30. - k), blind=k > 0)
            a = advance(self.bank, ego, [row], .021)[0]
            for start, dt in ((2, .021), (5, 0.)):
                xy, yaw = world_pose(a[start:start+3], ego.pose(dt))
                np.testing.assert_allclose(xy, [4., 30.], atol=2.e-6)
                self.assertAlmostEqual(yaw, 0., places=5)
            self.assertEqual(a[8:10], [0., 0.])
            self.assertEqual(row[12:], a[12:])

    def test_range_noise_alone_does_not_move_anchor(self):
        for k in range(12):
            e = Ego(k/30., 0., 0.)
            p = e.pose()[:2]
            q = np.array([0., 32.])
            obs = p + (q-p) * (1. if k == 0 else 1. + .08 * (-1.)**k)
            r = advance(self.bank, e, [packet(e, xy=obs)])[0]
            np.testing.assert_allclose(world_pose(r[5:8], e.pose())[0], q, atol=1.e-6)

    def test_restart_and_blind_propagation(self):
        start = Ego(0.)
        advance(self.bank, start, [packet(start)])
        for k in range(1, 10):
            ego = Ego(k/30.)
            xy = [4., 30.+k/3.]
            r = packet(ego, xy=xy if k == 1 else [80., -10.], state="moving",
                       velocity=(0., 10. if k == 1 else -5.), blind=k != 1)
            p = advance(self.bank, ego, [r], .02)[0]
            observed = world_pose(p[5:8], ego.pose())[0]
            shown = world_pose(p[2:5], ego.pose(.02))[0]
            np.testing.assert_allclose(observed, xy, atol=2.e-6)
            np.testing.assert_allclose(shown, [4., xy[1]+.2], atol=2.e-6)

    def test_constant_turn_and_deceleration(self):
        body = Body(np.zeros(2), 0., np.array([0., 10.]), 0., "moving",
                    acceleration=-2., turn=.4)
        body.predict(.1)
        self.assertAlmostEqual(math.hypot(*body.velocity), 9.8)
        self.assertAlmostEqual(body.yaw, .04)
        self.assertGreater(body.xy[0], 0.)
        self.assertGreater(body.turn, 0.)
        self.assertLess(body.turn, .4)
        body.acceleration = -80.
        body.predict(.2)
        self.assertAlmostEqual(math.hypot(*body.velocity), 0.)

    def test_smooth_heading_across_pi(self):
        for k in range(12):
            e = Ego(k / 30.)
            yaw = (-1.)**k * (math.pi - .012)
            row = packet(e, xy=(2., 32.-k/3.), yaw=yaw,
                         state="moving", velocity=(0., -10.))
            out = advance(self.bank, e, [row])[0]
            self.assertLess(abs(angle(world_pose(out[5:8], e.pose())[1]-math.pi)), .025)

    def test_two_camera_handoff_keeps_one_world_state(self):
        key = (2, 0)
        for tick in range(18):
            e = Ego(tick / 30.)
            row = packet(e, uid=2)
            cams = ["a"] if tick < 7 else ["a", "b"] if tick == 7 else ["b"]
            refs = [(cam, i + 8) for i, cam in enumerate(cams)]
            boxes = {}
            for cam, ident in refs:
                corners = box_points(np.asarray(row[5:7]), rot(row[7]).T, *SIZE)
                uv, _ = project(MODELS[cam], corners)
                boxes[cam, ident] = dict(score=.9, box=[*uv.min(0), *uv.max(0)])
            original = list(row)
            result = advance(self.bank, e, [row], refs=[refs], boxes=boxes)
            self.assertEqual(len(result), 1)
            self.assertEqual(row, original)
            self.assertEqual(set(self.bank.tracks), {key})
        self.assertAlmostEqual(self.bank.tracks[key].age, 17./30.)
        self.assertTrue(self.bank.tracks[key].window)
        self.assertLess(math.dist(self.bank.tracks[key].xy, [4., 30.]), .1)

    def test_segment_and_clock_guards(self):
        e = Ego(0.)
        r = packet(e)
        with self.assertRaises(ValueError):
            advance(self.bank, e, [r, packet(e, segment=1)])
        with self.assertRaises(ValueError):
            advance(self.bank, e, [r], delay=-1.)
        with self.assertRaises(ValueError):
            advance(self.bank, e, [packet(e, xy=(float("nan"), 0.))])
        advance(self.bank, e, [r])
        with self.assertRaises(ValueError):
            advance(self.bank, e, [r])
        e = Ego(.1)
        xy = [-6., 42.]
        out = advance(self.bank, e, [packet(e, xy=xy, segment=1)])[0]
        np.testing.assert_allclose(world_pose(out[5:8], e.pose())[0], xy, atol=1.e-6)
        advance(self.bank, Ego(1.), [])
        self.assertFalse(self.bank.tracks)

    def test_arrival_does_not_push_a_parked_neighbour(self):
        e = Ego(0.)
        anchor = packet(e, blind=True)
        incoming = packet(e, uid=2, xy=(4., 23.), state="unknown")
        conflict = packet(e, uid=2, xy=(4., 29.), state="unknown")
        out = admit([anchor, incoming], [anchor, conflict], [SIZE, SIZE], [False, True])
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0], anchor)
        self.assertFalse(collides(out[0], SIZE, out[1], SIZE))
        for offset in along_ray(conflict, anchor, SIZE, SIZE, np.array([0., 1.])):
            self.assertAlmostEqual(offset[0], 0.)

    def test_parking_support_is_local_and_expires(self):
        r = Parking()
        e = Ego(0.).pose()
        q = np.array([22., 16.])
        for i in range(3):
            r.points[i] = (1., np.array([23., 10. + 4.*i]))
        self.assertIsNone(r.suggest(0, e, q, 1.))
        self.assertIsNone(r.suggest(4, e, q, 6.))
        self.assertAlmostEqual(r.suggest(4, e, q, 1.)[1], 1.)

    def test_display_time_is_not_feedback(self):
        ref = WorldMotionBank(MODELS)
        for k in range(30):
            e = Ego(k/30.)
            row = packet(e, xy=(2.+.07*math.sin(k), 30.+.27*k), velocity=(0., 8.),
                         state="moving")
            a = advance(self.bank, e, [row], .02)[0]
            b = advance(ref, e, [row])[0]
            self.assertEqual(a[5:], b[5:])

    def test_new_route_acquisition_is_rigid_transform_equivariant(self):
        from hw4_live_vehicles import DisplayPose

        # Moving the entire scene and changing its compass heading cannot
        # change a camera-relative birth direction.
        for offset in (-8., -.4, 7.):
            for h in (-2.7, 0., 1.4):
                origin = np.array([127., -33.])
                xy = origin + rot(h) @ np.array([offset, 18.])
                shell = DisplayPose(xy, 10, road_pose=(origin, h))
                target = h + (math.pi if offset < -1.9 else 0.)
                self.assertAlmostEqual(angle(shell.heading - target), 0.)

    def test_motion_has_no_dependency_on_later_observations(self):
        def run(tail):
            bank = WorldMotionBank(MODELS)
            out = []
            for k in range(46):
                s = k/30.
                e = Ego(s)
                x = 2. + (tail if k >= 20 else 0.)
                state = "moving" if k < 14 or k >= 24 else "stopped"
                row = packet(e, xy=(x, 19.+8.*s), velocity=(0., 8.), state=state)
                out.append(advance(bank, e, [row]))
            return out
        straight, shifted = run(0.), run(12.)
        self.assertEqual(straight[:20], shifted[:20])
        self.assertNotEqual(straight[-1], shifted[-1])

    def test_audit_resolves_world_displacement_after_ego_rotation(self):
        frames, changed, poses = [], [], []
        for k in range(16):
            e = Ego(k/30., rate=1.2)
            poses.append(e.pose())
            frames.append([packet(e, xy=(3. + .1*k, 50.))])
            changed.append([packet(e, xy=(3., 50.))])
        z = dict(seq=list(range(16)), rig="rig", bodies={"1/0": {"size": SIZE}},
                 assigned=[[[]] for _ in frames], beforeWorld=frames, frames=changed)
        db = dict(fps=30, seq=z["seq"], images=[{} for _ in frames], rig="rig")
        data = evaluate(db, z, MODELS, poses)["metrics"]
        np.testing.assert_allclose(data["stopped.distance_500ms_m"]["median"],
                                   [1.5, 0.], atol=1.e-6)

    def test_audit_ignores_gaps_and_state_boundaries(self):
        n = 24
        frames = [[packet(Ego(k / 30.), state="moving" if k < 4 else "stopped")]
                  if k != 7 else [] for k in range(n)]
        db = dict(fps=30, seq=list(range(n)), images=[{} for _ in frames], rig="rig")
        z = dict(seq=db["seq"], rig="rig", bodies={"1/0": {"size": SIZE}},
                 assigned=[[[] for _ in f] for f in frames], beforeWorld=frames,
                 frames=[[list(r) for r in group] for group in frames])
        poses = [Ego(k / 30.).pose() for k in range(n)]
        a = evaluate(db, z, MODELS, poses)
        self.assertEqual(a["metrics"]["stopped.distance_500ms_m"]["n"], 1)
        self.assertNotIn("moving.lateral_cm", a["metrics"])
        z["frames"][1][0][12] = 1
        with self.assertRaises(ValueError):
            evaluate(db, z, MODELS, poses)


if __name__ == "__main__":
    unittest.main()
