"""Offline fixtures for confidence-based display decisions. No camera files required."""
from unittest import TestCase, main
import numpy as np

from hw4_track_visibility import Visibility
from test_hw4_aligned import MODEL, BODIES, ego, vehicle


def covariance(v=1., pos=.14):
    return np.diag([pos**2, pos**2, v*v, v*v])


def sequence(n=8, noise=None, *, visible=True, fixed=False, stopped=False):
    gate = Visibility({'front': MODEL}) if fixed else Visibility({'front': MODEL}, adaptive=True)
    image = np.zeros((416, 640), np.uint8)
    obj = dict(id=20, track_id=1, box=[282, 180, 339, 242], score=.9)
    for k in range(n):
        row = vehicle(k, status='stopped' if stopped else 'moving')
        images = {'front': [obj]} if visible else {'front': []}
        args = () if fixed else ({(1, 0): covariance() if noise is None else noise},)
        gate.step(ego(k), 0., [row], BODIES, images, {'front':image}, *args)
    records = []
    for k in range(n, n+60):
        images = {'front': [dict(obj, track_id=None)] if visible else []}
        args = () if fixed else ({},)
        out = gate.step(ego(k), 0., [], BODIES, images, {'front':image}, *args)
        if not out:
            break
        records.append(out[0])
    return records


class TestAdaptiveDisplay(TestCase):
    def test_same_mask_different_velocity_variance(self):
        accurate = sequence(noise=covariance(.6))
        uncertain = sequence(noise=covariance(9.))
        self.assertGreater(len(accurate), len(uncertain))
        self.assertGreater(len(accurate), 6)
        self.assertLess(len(accurate), 60)
        self.assertTrue(all(r[15] == 7 and r[12] and r[17]=='mask' for r in accurate))

    def test_support_and_history_both_matter(self):
        confirmed = sequence(visible=False)
        self.assertGreater(len(confirmed), len(sequence(2, visible=False)))
        self.assertGreater(len(sequence()), len(confirmed))
        self.assertFalse(sequence(1, visible=False))

    def test_reference_still_uses_original_bounds(self):
        self.assertEqual(len(sequence(fixed=True)), 6)
        self.assertEqual(len(sequence(fixed=True,visible=False)), 2)

    def test_filter_confidence_and_existence_are_separate(self):
        gate = Visibility({}, adaptive=True)
        for k in range(5):
            rows = [vehicle(k, 1),vehicle(k, 2, (7.,18.))]
            cov = {(1,0): covariance(.3), (2,0): covariance(15.)}
            gate.step(ego(k), 0., rows, BODIES, {}, {}, cov)
        prev = {r[0]: r for r in gate.decisions}
        gate.step(ego(6), 0., [], BODIES, {}, {}, {})
        now = {r[0]: r for r in gate.decisions}
        self.assertAlmostEqual(now[1][3], now[2][3])
        self.assertLess(now[1][3], prev[1][3])
        self.assertGreater(now[1][6], now[2][6])
        self.assertEqual(now[1][2], 4)

    def test_missing_or_invalid_covariance_is_rejected(self):
        for cov in [None, {}, {(1,0):np.diag([1.,1.,-1.,1.])},
                    {(1,0):np.full((4,4), np.nan)}, {(1,0):np.eye(2)}]:
            with self.subTest(cov=cov),self.assertRaises(ValueError):
                Visibility({},adaptive=True).step(ego(0),0.,[vehicle(0)],BODIES,{},{},cov)

    def test_segment_change_resets_evidence(self):
        gate = Visibility({}, adaptive=True)
        for k in range(8):
            gate.step(ego(k), 0., [vehicle(k)], BODIES, {}, {}, {(1,0):covariance()})
        first = gate.decisions[0][3]
        r = vehicle(8)
        r[1] = 1
        bodies = {**BODIES,'1/1':BODIES['1/0']}
        gate.step(ego(8), 0., [r], bodies, {}, {}, {(1,1):covariance()})
        self.assertLess(gate.decisions[0][3], first)
        self.assertEqual(gate.step(ego(9),0.,[],bodies,{},{},{}), [])

    def test_measurement_wins_and_suppressed_car_cannot_reappear(self):
        gate = Visibility({}, adaptive=True)
        for k in range(9):
            gate.step(ego(k), 0., [vehicle(k)], BODIES, {}, {}, {(1,0):covariance()})
        result = gate.step(ego(9), 0., [vehicle(9,2)], BODIES, {}, {}, {(2,0):covariance()})
        self.assertEqual([r[0] for r in result], [2])
        self.assertFalse(gate.step(ego(10),0.,[],BODIES,{},{},{}))

    def test_conflict_ends_hold_but_new_measurement_restores_prior(self):
        gate = Visibility({'front':MODEL}, adaptive=True)
        obs = dict(id=8, track_id=1, box=[300,180,337,229], score=.9)
        grey = {'front':np.zeros((416,640),np.uint8)}
        for s in (0,1,2):
            gate.step(ego(s),0.,[vehicle(s)],BODIES,{'front':[obs]},grey,{(1,0):covariance()})
        gate.step(ego(3),0.,[vehicle(3,2,xy=(8.,18.))],BODIES,
                  {'front':[dict(obs,track_id=2)]},grey,{(2,0):covariance()})
        self.assertEqual(next(d[-1] for d in gate.decisions if d[0]==1),'conflict')
        for s in (4,5,6):
            gate.step(ego(s),0.,[vehicle(s)],BODIES,{'front':[obs]},grey,{(1,0):covariance()})
        self.assertGreater(gate.decisions[0][3],.8)

    def test_an_uncertain_first_depth_can_have_a_reliable_next_image(self):
        # Depth can be poorly constrained at range even on a clear image.
        frames = sequence(1, noise=np.diag([.21, 16., 10., 10.]))
        self.assertGreater(len(frames), 0)
        self.assertLess(len(frames), len(sequence(8)))

    def test_shorter_hold_after_unstable_measured_speed(self):
        durations = []
        for change in (0., 1.):
            gate = Visibility({'front':MODEL}, adaptive=True)
            obs = dict(id=8, track_id=1, box=[300,180,337,229], score=.9)
            grey = {'front':np.zeros((416,640),np.uint8)}
            for s in range(12):
                v = change if s%2==0 else 0.
                gate.step(ego(s),0.,[vehicle(s,speed=(v,0.))],BODIES,
                          {'front':[obs]},grey,{(1,0):covariance()})
            for t in range(12,45):
                if not gate.step(ego(t),0.,[],BODIES,
                                 {'front':[dict(obs,track_id=None)]},grey,{}):
                    break
            durations.append(t-12)
        self.assertGreater(durations[0], durations[1])

    def test_stopped_track_eventually_expires_despite_duplicate_masks(self):
        n = len(sequence(stopped=True, noise=covariance(.1)))
        self.assertGreater(n, 6)
        self.assertLess(n, 60)


class TestExport(TestCase):
    def sample(self):
        measured = vehicle(10)+['observed']
        predicted = vehicle(10)+['mask']
        predicted[12] = 1
        return dict(seq=[10,12,14,16,18],frames=[[measured]]+[[predicted] for _ in range(4)],
                    bodies=BODIES,timing='front',fps=30,
                    hold=dict(minimum=.58, decisions=[[[1,0,10,.95,.2,.5,.81,r]]
                        for r in ['observed']+['mask']*4]))

    def test_longer_prediction_requires_confidence_and_exact_anchor(self):
        from audit_hw4_aligned import Run
        db = self.sample()
        egos = [ego(s) for s in db['seq']]
        Run(db, egos)
        for j,value in [(2,11),(3,.3),(4,-.1),(5,float('nan')),(6,.4),(7,'conflict')]:
            bad = self.sample()
            bad['hold']['decisions'][-1][0][j] = value
            with self.subTest(j=j), self.assertRaises(ValueError):
                Run(bad,egos)
        db['frames'][2] = []
        with self.assertRaises(ValueError):
            Run(db,egos)

    def test_same_measurement_audit_separates_returns_from_open_tails(self):
        from audit_hw4_aligned import matched_hold_intervals
        rows = [vehicle(10), vehicle(20)]
        first, last = [[*r, 'observed'] for r in rows]
        def pred(stamp):
            p = [*vehicle(stamp), 'motion']
            p[12] = 1
            return p
        a = dict(seq=[10,12,15,18,20,22], fps=30, bodies=BODIES,
                 frames=[[first], [pred(10)], [], [], [last], []])
        b = {**a, 'frames':[[first], [pred(10)], [pred(10)], [pred(10)], [last], [pred(20)]]}
        metrics = matched_hold_intervals(a,b)
        self.assertEqual(metrics['recovered'], 1)
        self.assertEqual(metrics['added_after_final'], 1)
        self.assertEqual(metrics['max_age_ticks'], 8)
        self.assertEqual(matched_hold_intervals(b,a)['lost'], 1)
        self.assertEqual(matched_hold_intervals(b,a)['removed_after_final'], 1)
        changed = {**a, 'frames':[[], *a['frames'][1:]]}
        with self.assertRaises(ValueError):
            matched_hold_intervals(changed,b)
        with self.assertRaises(ValueError):
            matched_hold_intervals({**a, 'bodies':{}}, b)

    def test_drop_trial_changes_only_one_stage(self):
        from stress_hw4_tracking import check_pair
        aligned = dict(control=False)
        adaptive = dict(control=False, hold={})
        legacy = dict(control=True)
        check_pair(legacy, aligned)
        check_pair(aligned, adaptive)
        for left,right in ((adaptive,aligned),(legacy,adaptive),(aligned,aligned)):
            with self.assertRaises(ValueError):
                check_pair(left,right)

    def test_adaptive_mode_keeps_legacy_comparison_independent(self):
        from export_hw4_aligned import AlignedVehicles
        with self.assertRaises(ValueError):
            AlignedVehicles({},control=True,adaptive=True)
        run = AlignedVehicles({},adaptive=True)
        pl = dict(seq=1, objects=[], image_tracks={})
        self.assertEqual(run.step(pl,{}, {},ego(1),0.),[])
        self.assertEqual(run.original,[])
        self.assertEqual(run.visibility.decisions,[])


if __name__=='__main__':
    main()
