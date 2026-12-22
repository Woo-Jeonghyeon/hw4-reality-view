"""The viewer and the numerical report must compare the same two stages."""
from copy import deepcopy
import unittest

import numpy as np

from audit_hw4_world import evaluate
from test_hw4_world_motion import Ego, packet


class ReplayTest(unittest.TestCase):
    def setUp(self):
        n = 16
        self.db = dict(fps=30, seq=list(range(n)), rig='test', images=[{} for _ in range(n)])
        self.models = {}
        self.eye = np.zeros((n, 3))
        ego = Ego(0.)
        stages = [[[packet(ego, xy=(j*.02*speed, 20.))] for j in range(n)]
                  for speed in (4., 1., 0.)]
        rows = [[ [.95, .04, .01, .07, 0., 1, 0, 0] ] for _ in range(n)]
        self.data = dict(seq=self.db['seq'], rig='test', beforeWorld=stages[0],
                         beforeIMM=stages[1], frames=stages[2], imm=rows,
                         assigned=[[[]] for _ in range(n)],
                         bodies={'1/0': dict(size=[1.8, 4.6, 1.55])})

    def report(self, data):
        return evaluate(self.db, data, self.models, self.eye)

    def test_baseline_is_the_last_world_estimate(self):
        result = self.report(self.data)
        pair = result['metrics']['stopped.distance_500ms_m']['median']
        np.testing.assert_allclose(pair, [.30, 0.], atol=.00001)
        self.assertEqual(result['comparison'], 'world_to_imm')
        self.assertEqual(result['modes']['stationary'], 16)

    def test_compare_reacquisition_at_the_capture_clock(self):
        from audit_hw4_world import acquisition
        refs = self.data['assigned']
        for k, camera in enumerate(('a', None, 'b', 'b', 'a')):
            if camera:
                refs[k][0] = [(camera, k)]
        # A previous prediction can still retain a 2-D association.
        refs[1][0] = [('b', 1)]
        for key in ('beforeIMM', 'frames'):
            self.data[key][1][0][12] = 1
        # An altered display position must not affect the capture score.
        self.data['frames'][2][0][2] = 100.
        stats = acquisition(self.data, self.eye, 36.)
        self.assertEqual(stats['reacquired_cm']['n'], 1)
        self.assertEqual(stats['changed_camera_cm']['n'], 2)
        np.testing.assert_allclose(stats['changed_camera_cm']['p95'], [2., 0.])
        self.data['frames'][2][0][1] = 1
        self.data['beforeIMM'][2][0][1] = 1
        stats = acquisition(self.data, self.eye, 36.)
        self.assertEqual(stats['changed_camera_cm']['n'], 1)
        self.assertNotIn('reacquired_cm', stats)

    def test_refuses_incomplete_or_unphysical_mixtures(self):
        for vals in ([], [[.0, .2, .2, .1, 0., 1, 0, 0]],
                     [[1., 0., 0., -.1, 0., 1, 0, 0]],
                     [[.4, -.1, .7, .1, 0., 1, 0, 0]]):
            data = deepcopy(self.data)
            data['imm'][5] = vals
            with self.assertRaises(ValueError):
                self.report(data)
        for key in ['beforeIMM', 'imm']:
            data = deepcopy(self.data)
            del data[key]
            with self.assertRaises(ValueError):
                self.report(data)

    def test_direction_comparison_uses_imm_and_wraps_world_heading(self):
        data = deepcopy(self.data)
        data['beforeHeading'] = deepcopy(data['frames'])
        data['beforeHeading'][1][0][5] += 2.0
        data['frames'][0][0][7] = np.deg2rad(179)
        data['frames'][1][0][7] = np.deg2rad(-179)
        data['frames'][2][0][7] = np.deg2rad(-179)
        self.assertEqual(self.report(data)['comparison'], 'imm_to_heading')
        from audit_hw4_world import acquisition
        metrics = acquisition(data, self.eye, 36.)
        self.assertEqual(metrics['heading_step_deg']['above'], [0, 1])
        self.assertEqual(metrics['innovation_m']['above'], [2, 0])
        self.assertEqual(metrics['innovation_m']['n'], 15)
        del data['imm'], data['beforeIMM']
        with self.assertRaises(ValueError):
            self.report(data)

    def test_legacy_replay_uses_previous_pair(self):
        data = deepcopy(self.data)
        del data['beforeIMM'], data['imm']
        pair = self.report(data)['metrics']['stopped.distance_500ms_m']['median']
        np.testing.assert_allclose(pair, [1.2, 0.], atol=.00001)


if __name__ == '__main__':
    unittest.main()
