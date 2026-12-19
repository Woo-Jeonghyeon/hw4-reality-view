"""Data-independent regression tests for clock-aligned vehicle tracking."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from audit_hw4_aligned import Run, correspond, samples, shared_intervals
from hw4_ego_dynamics import Ego
from hw4_frame_tracking import box_points, fitted_center, project
from hw4_stationary_fit import sample, solve
from hw4_track_links import CameraTracks, Lens, Links, overlap_matrix
from hw4_track_visibility import Evidence, Visibility, collides, qualify
from hw4_trajectory import Fit, Trajectory, refine, update_motion
from hw4_tyre_contact import resolve, response
from hw4_vehicle_motion import rot, world_pose


SIZE = np.array([1.85, 4.6, 1.55])
MODEL = np.array([365., 0., .06, 0., 1.4, .08, 0., 0.])
BODIES = {f'{i}/0': dict(size=SIZE, shape='car', lock=0) for i in (1, 2)}


def ego(s, speed=0., rate=0.):
    return Ego(s, 0., s*speed/36, 0., speed, rate, 0., 0., 0., 0., 0.)


def vehicle(s, i=1, xy=(0., 18.), speed=(0., 0.), status='moving'):
    p = [*xy, 0.]
    return [i, 0, *p, *p, *speed, 0., 0., 0, status, 'update', s, 1.]


def rectangle(x):
    return {'box': [x, 30, x+30, 72], 'poly': [[x, 30], [x+30, 30],
                                            [x+30, 72], [x, 72]]}


class TestLinks(TestCase):
    def test_dark_wheel_contact_and_uninformative_patch(self):
        import cv2
        gray = np.full((90,160), 170, np.uint8)
        self.assertEqual(response(gray, 80, 50, 10)[2], 0.)
        cv2.circle(gray, (80,40), 10, 23, -1)
        cv2.circle(gray, (80,40), 5, 146, -1)
        x,y,score = response(gray, 76, 49, 10)
        self.assertGreater(score, 25.)
        self.assertLessEqual(abs(x-80), 2.)
        self.assertLessEqual(abs(y-50), 2.)

    def test_ignore_third_lobe_without_a_visible_tyre(self):
        import cv2
        gray = np.full((98,188), 173, np.uint8)
        peaks = np.array([[26,72],[65,72],[147,72]])
        polygon = [[12,19],[166,19],[166,62],[151,72],[141,72],[126,61],
                   [79,61],[69,72],[61,72],[51,61],[26,72],[12,62]]
        box = [12,19,166,73]
        predicted = np.array([[59,72],[143,72]])
        self.assertIsNone(resolve(gray, peaks, polygon, box, predicted))
        for center in [(65,62),(147,62)]:
            cv2.circle(gray, center, 10, 17, -1)
            cv2.circle(gray, center, 5, 120, -1)
        pair = resolve(gray, peaks, polygon, box, predicted)
        self.assertIsNotNone(pair)
        np.testing.assert_allclose(pair[1], [106.,72.], atol=2.)
        self.assertIsNone(resolve(gray, peaks[:2], polygon, box, predicted))

    def test_assignment_can_leave_both_ends_unmatched(self):
        tracks = CameraTracks()
        self.assertEqual(tracks.step(1, [rectangle(10), rectangle(110)]), [1, 2])
        self.assertEqual(tracks.step(2, [rectangle(108), rectangle(540)]), [2, 3])
        self.assertEqual(tracks.step(3, []), [])
        self.assertEqual(tracks.step(5, [rectangle(102)]), [2])
        self.assertEqual(tracks.step(14, [rectangle(102)]), [4])

    def test_co_visible_id_is_not_a_handoff(self):
        links = Links({})
        links.remember('left', 3, [17, 21])
        track = dict(seen={('left', 17): 3})
        self.assertTrue(links.distinct(track, ('left', 21), 4))
        self.assertFalse(links.distinct(track, ('left', 17), 4))
        self.assertFalse(links.distinct(track, ('right', 21), 4))
        links.remember('left', 13, [21])
        self.assertFalse(links.distinct(track, ('left', 21), 13))
        links.reset()
        self.assertFalse(links.history)

    def test_clipped_overlap(self):
        iou, cover = overlap_matrix(np.array([[-10,0,10,10], [20,30,40,50]]),
                                    np.array([[0,0,10,10], [0,0,5,5]]))
        np.testing.assert_allclose(iou, [[1.,.25],[0.,0.]])
        np.testing.assert_allclose(cover, [[1.,1.],[0.,0.]])

    def test_batch_silhouette_matches_single_projection(self):
        lens = Lens(MODEL)
        for angle in (.0, .46, -1.27):
            orient = rot(angle).T
            corners = box_points([3.,17.], orient, *SIZE)
            uv, depth = project(MODEL, corners)
            self.assertTrue((depth > 0).all())
            expected = np.r_[uv.min(0), uv.max(0)]
            np.testing.assert_allclose(lens.bounds(corners), expected)
            p = lens.fit(expected, orient, SIZE)
            np.testing.assert_allclose(p, fitted_center(MODEL, expected, orient, SIZE),
                                       atol=1e-8)
            np.testing.assert_allclose(p, [3.,17.], atol=.04)
            self.assertIs(p, lens.fit(expected, orient, SIZE))

    def test_feature_vote_ignores_detection_order(self):
        image = np.random.default_rng(103).integers(0,256,(100,150),dtype=np.uint8)
        moved = np.roll(image, 2, 1)
        before = samples(image, [rectangle(16), rectangle(92)])
        after = samples(moved, [rectangle(94), rectangle(18)])
        ids = [(a,b) for a,b,count in correspond(image,moved,before,after)]
        self.assertEqual(ids, [(0,1),(1,0)])
        self.assertEqual(correspond(image, moved, before, samples(moved, [])), [])


class TestVisibility(TestCase):
    def test_evidence_policy(self):
        t = SimpleNamespace(count=4)
        self.assertEqual(qualify(t, 2, Evidence()), 'motion')
        self.assertIsNone(qualify(t, 3, Evidence()))
        self.assertEqual(qualify(t, 6, Evidence(mask=('front',5),same=True)), 'mask')
        self.assertEqual(qualify(t, 5, Evidence(appearance=.95)), 'patch')
        self.assertIsNone(qualify(t, 6, Evidence(appearance=.81)))
        self.assertIsNone(qualify(t, 7, Evidence(mask=('front',5),same=True)))
        self.assertIsNone(qualify(t, 1, Evidence(appearance=1.,conflict=True)))
        t.count = 1
        self.assertIsNone(qualify(t, 1, Evidence()))

    def test_observation_time_is_never_extended_by_predictions(self):
        gate = Visibility({})
        for k in range(3):
            gate.step(ego(k), .0, [vehicle(k)], BODIES, {}, {})
        with patch('hw4_track_visibility.observe', return_value=Evidence(appearance=.95)):
            for k in (3,4,6,7,8):
                row, = gate.step(ego(k), .0, [], BODIES, {}, {})
                self.assertEqual((row[12], row[15], row[17]), (1,2,'patch'))
            self.assertEqual(gate.step(ego(9), .0, [], BODIES, {}, {}), [])
        self.assertFalse(gate.tracks[1].live)

    def test_conflict_cannot_reappear_without_a_real_measurement(self):
        gate = Visibility({})
        for k in range(3):
            gate.step(ego(k), .0, [vehicle(k)], BODIES, {}, {})
        with patch('hw4_track_visibility.observe', return_value=Evidence(conflict=True)):
            self.assertEqual(gate.step(ego(3), .0, [], BODIES, {}, {}), [])
        with patch('hw4_track_visibility.observe', return_value=Evidence(appearance=.95)):
            self.assertEqual(gate.step(ego(4), .0, [], BODIES, {}, {}), [])
        row, = gate.step(ego(5), .0, [vehicle(5)], BODIES, {}, {})
        self.assertEqual(row[17], 'observed')

    def test_measurement_wins_at_both_sample_times(self):
        a, b = vehicle(2), vehicle(2, 2, (9.,18.))
        self.assertFalse(collides(a, SIZE, b, SIZE))
        for index in (2,5):
            c = b.copy()
            c[index] = .1
            self.assertTrue(collides(a, SIZE, c, SIZE))
        gate = Visibility({})
        for k in range(3):
            gate.step(ego(k), 0., [vehicle(k)], BODIES, {}, {})
        out = gate.step(ego(3), 0., [vehicle(3, 2)], BODIES, {}, {})
        self.assertEqual([row[0] for row in out], [2])

    def test_one_image_mask_cannot_recover_two_cars(self):
        gate = Visibility({})
        for k in range(3):
            obs = [vehicle(k), vehicle(k, 2, (7.,18.))]
            gate.step(ego(k), 0., obs, BODIES, {}, {})
        same = Evidence(mask=('front',4), same=True)
        with patch('hw4_track_visibility.observe', return_value=same):
            self.assertEqual(len(gate.step(ego(3), 0., [], BODIES, {}, {})), 1)

    def test_previous_world_motion_and_ego_displacement(self):
        gate = Visibility({})
        for k in range(3):
            r = vehicle(k, xy=(0., 18.-6.*k/36), speed=(0., 4.))
            gate.step(ego(k, 10.), 0., [r], BODIES, {}, {})
        e, dt = ego(4, 10., .07), .012
        row, = gate.step(e, dt, [], BODIES, {}, {})
        at_source, _ = world_pose(row[5:8], e.pose())
        at_display, _ = world_pose(row[2:5], e.pose(dt))
        np.testing.assert_allclose(at_source, [0., 18.+4.*4/36], atol=1e-7)
        np.testing.assert_allclose(at_display, at_source+[0., 4.*dt], atol=1e-7)
        with self.assertRaises(ValueError):
            gate.step(e, dt, [], BODIES, {}, {})


class TestMotion(TestCase):
    def test_count_shared_intervals_once_across_cameras(self):
        def run(i, absent):
            return SimpleNamespace(db={'seq':[10,11,12,13,14,15,22,23]},
                                   frames=[{} if k in absent else {i:[i,1]} for k in range(8)])
        matches = {(k,(3,1),(7,1),c):None for k in (0,2,4,7)
                   for c in ('front','left')}
        # The last pair is too far apart to test short interruptions.
        result = shared_intervals(run(3,{1,5}),run(7,{3,6}),matches)
        self.assertEqual(result, dict(intervals=2, interior=2, before_missing=1,
                                      after_missing=1, recovered=1, lost=1))

    def test_world_state_consistency_and_covariance(self):
        last = None
        for k in range(80):
            x, cov = update_motion(last, 1/36., np.array([0.,15.+k/3.]),
                                   0., np.diag([.1,1.]), np.array([0.,12.]))
            np.testing.assert_allclose(x, [0.,15.+k/3.,0.,12.], atol=1e-7)
            np.testing.assert_allclose(cov, cov.T, atol=1e-9)
            self.assertGreater(np.linalg.eigvalsh(cov).min(), 0.)
            last = SimpleNamespace(x=x, cov=cov)

    def test_motion_rejects_duplicate_and_stale_measurements(self):
        r = vehicle(2)
        tr = Trajectory({})
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            tr.step(ego(2), 0., [r, r], BODIES, {})
        with self.assertRaisesRegex(ValueError, 'advance'):
            tr.step(ego(2), 0., [], BODIES, {})
        tr.fit = lambda *_: [Fit(np.array([0.,18.]), np.eye(2), True)]
        with self.assertRaisesRegex(ValueError, 'clock mismatch'):
            tr.step(ego(3), 0., [r], BODIES, {})
        tr = Trajectory({})
        r[12] = 1
        self.assertEqual(tr.step(ego(4), 0., [r], BODIES, {}), [])
        self.assertEqual(tr.tracks, {})

    def test_stopped_car_has_no_world_velocity(self):
        r = vehicle(2, speed=(1.,3.), status='stopped')
        fit = Fit(np.array([0.,18.]), np.eye(2), True)
        e = ego(2, 9., .2)
        _, v = refine(None, r, fit, e, .015)
        np.testing.assert_allclose(v[8:10], [0.,0.])
        self.assertNotAlmostEqual(v[3], v[6])
        np.testing.assert_allclose(world_pose(v[2:5], e.pose(.015))[0],
                                   world_pose(v[5:8], e.pose())[0], atol=1e-7)

    def test_offline_fit_needs_parallax_and_respects_tangents(self):
        self.assertIsNone(sample(MODEL,[0.,12.,30.,60.],np.zeros(3),[0.,6.,0.],0))
        origin = np.array([1.,18.])
        axis = .28
        samples = []
        for t,x in enumerate(np.linspace(-8.,9.,28)):
            eye = np.array([x,0.])
            p = box_points(origin-eye,rot(axis).T,*SIZE)[:4,:2]
            corners = (origin-eye) + .938*(p-(origin-eye))
            edge = np.arctan2(corners[:,0],corners[:,1])
            samples.append([t,*origin,axis,*eye,min(edge),max(edge),
                            .02,-.09,1.4,70.,45.])
        data = np.array(samples)
        self.assertIsNone(solve(data[:4], SIZE))
        self.assertIsNone(solve(np.repeat(data[:1], 15, 0), SIZE))
        solution = solve(data, SIZE)
        np.testing.assert_allclose(solution.point, origin, atol=.01)
        self.assertAlmostEqual(np.sin(solution.axis-axis), 0., places=6)

    def test_audit_refuses_unanchored_or_long_predictions(self):
        a = vehicle(4)+['observed']
        b = vehicle(4)+['motion']
        b[12] = 1
        db = dict(seq=[4,6], frames=[[a],[b]], bodies=BODIES, timing='front', fps=30)
        Run(db, [ego(4), ego(6)])
        for change, stamp in [({'frames':[[],[b]]},6), ({'seq':[4,7]},7),
                              ({'frames':[[a],[b,b]]},6)]:
            with self.assertRaises(ValueError):
                Run(dict(db, **change), [ego(4), ego(stamp)])


class SimulatedOutages(TestCase):
    def test_agreement_uses_mask_indices_and_rejects_ambiguous_ids(self):
        from stress_hw4_tracking import measured, unambiguous
        rows = [vehicle(2), vehicle(2)]
        rows[1][0] = 2
        rows[1][12] = 1
        refs = measured(rows, {'front': [{'track_id':1}, {'track_id':2}]})
        self.assertEqual(refs, {('front',0):(1,0)})
        other = {('front',0):(9,1), ('left',0):(8,0)}
        self.assertEqual(unambiguous(refs, other), {((1,0),(9,1))})
        refs['left',0] = (1,0)
        self.assertFalse(unambiguous(refs,other))
        self.assertFalse(unambiguous(other,refs))

    def test_redetection_and_visibility_are_distinct(self):
        from collections import Counter
        from stress_hw4_tracking import record
        result = Counter()
        a,b = (21,0),(7,1)
        reference = [{('front',0):a},{('front',0):b}]
        restored = [{('front',0):(21,1)},{('front',0):b}]
        record(result, {(a,b)}, reference, [{a},set()], restored)
        self.assertEqual(result['vehicles'], 1)
        self.assertEqual(result['previous_visible'], 1)
        self.assertEqual(result['previous_return'], 0)
        self.assertEqual(result['aligned_visible'], 0)
        self.assertEqual(result['aligned_return'], 1)
        self.assertEqual(result['aligned_both']+result['previous_both'], 0)


if __name__ == '__main__':
    main()
