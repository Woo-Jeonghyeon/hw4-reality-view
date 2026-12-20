"""Check the one-pass profiler and optional saved-pose verification."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bench_hw4_stream import timing, verify_poses


class TestProfile(TestCase):
    def test_report_excludes_initialization_only_from_percentiles(self):
        a = timing([[1, 0, 0, 0, 0, 1], [0.01, 0.04, 0, 0, 0, 0.05],
                    [0.02, 0.01, 0, 0, 0, 0.03]], 1)
        self.assertEqual((a['ticks'], a['cold_ms'], a['processing_s']), (3, 1000, 1.08))
        self.assertEqual(a['p50_ms']['detect'], 25)
        self.assertEqual(a['p50_ms']['total'], 40)
        self.assertEqual(a['p95_ms']['total'], 49)

    def test_invalid_timing(self):
        for rows, warmup in (([], 0), ([[1] * 6], 1), ([[1] * 4], 0),
                             ([[float('nan')] * 6], 0), ([[-1] * 6], 0)):
            with self.assertRaises(ValueError):
                timing(rows, warmup)

    def test_pose_reference_fails_closed_on_mismatch(self):
        doc = dict(seq=[4, 5, 6], fit=dict(frames=[[], [[2, 0, 3]], [[4, 0, 3]]]))
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'check.js'
            path.write_text('window.hw4MotionFit=' + json.dumps(doc) + ';', encoding='ascii')
            self.assertEqual(verify_poses(path, [4, 5], [[], [[2, 0, 3]]]), 2)
            with self.assertRaisesRegex(ValueError, 'tick 1'):
                verify_poses(path, [4, 5], [[], [[2, 0, 4]]])
            with self.assertRaisesRegex(ValueError, 'timestamps'):
                verify_poses(path, [4, 6], [[], [[2, 0, 3]]])
            path.write_text('window.otherData=[];', encoding='ascii')
            with self.assertRaisesRegex(ValueError, 'export'):
                verify_poses(path, [4], [[]])
