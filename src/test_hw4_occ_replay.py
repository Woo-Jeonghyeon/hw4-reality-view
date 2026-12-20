"""Ray aggregation, time alignment and display invariants without private inputs."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

import numpy as np

from export_hw4_occ import decoded
from export_hw4_occupancy_view import pack
from hw4_camera_clock import CAMERAS
from hw4_occ_report import categorize, reading
from hw4_occ_rig import PackedRunner, Rig
from hw4_occupancy_eval import disagreement, matched_views
from test_hw4_occupancy import rig


class Projection(TestCase):
    @skipUnless(find_spec('torch'), 'PyTorch is an optional export dependency')
    def test_static_pool_matches_sparse_pool_including_camera_losses(self):
        import torch
        from hw4_occ_packed import Pool

        rs = Rig(rig(), 'mixed')
        pool = Pool(rs)
        random = np.random.default_rng(2026)
        depth = random.random((6, 44, 16, 44), dtype=np.float32) / 44
        features = random.standard_normal((6, 64, 16, 44), dtype=np.float32)
        for state in (np.ones(6), np.arange(6) % 2, np.zeros(6)):
            enabled = np.float32(state)
            sparse = rs.pool(depth * enabled[:, None, None, None], features)
            bucketed = pool(*map(torch.from_numpy, (depth, features, enabled)))
            np.testing.assert_allclose(bucketed.numpy(), sparse, rtol=2e-5, atol=1e-6)

    def test_cached_pool_detects_calibration_and_sampling_changes(self):
        old = Rig(rig(), 'mixed')
        updated = rig()
        updated['front'][6] += .001
        meta = dict(hw4_pool=old.signature(), hw4_precision='fp16')
        net = SimpleNamespace(get_modelmeta=lambda: SimpleNamespace(custom_metadata_map=meta))
        with patch('hw4_occ_rig.session', return_value=net):
            self.assertEqual(PackedRunner('', 0, old).precision, 'fp16')
            for other in (Rig(updated, 'mixed'), Rig(rig(), 'scaled')):
                with self.assertRaisesRegex(ValueError, 'different camera rig'):
                    PackedRunner('', 0, other)


class Alignment(TestCase):
    def test_concurrent_readers_do_not_prefetch_future_observations(self):
        offsets = dict(zip(CAMERAS, (0, 0, 0, -1, 17, -1)))
        record = dict(seq=[100, 101], offsets=offsets)
        calls = {c: [] for c in CAMERAS}

        def packet(name, time):
            calls[name].append(time)
            return np.full((416, 640, 3), time, dtype=np.uint8)

        readers = {c: SimpleNamespace(mapping=range(200), read=lambda t, c=c: packet(c, t))
                   for c in CAMERAS}
        readers['right_pillar'].mapping = [101]
        data = decoded(readers, record, workers=3)
        try:
            a = next(data)
            self.assertEqual(a[:, 0, 0, 0].tolist(), [100, 100, 0, 99, 117, 99])
            for c in CAMERAS:
                self.assertEqual(calls[c], [] if c == 'right_pillar' else [100 + offsets[c]])
            b = next(data)
            self.assertEqual(b[:, 0, 0, 0].tolist(), [101, 101, 101, 100, 118, 100])
        finally:
            data.close()

    def test_missing_view_is_skipped_only_on_an_exact_match(self):
        offsets = dict(zip(CAMERAS, (0, 0, 0, -1, 17, -1)))
        record = dict(seq=[120], offsets=offsets, digests=['packet'])
        stamps = {k: 120 + t for k, t in offsets.items()}
        stamps['right_pillar'] = None
        active = np.ones((1, 6), bool)
        group = [120, stamps, 'packet']
        with self.assertRaisesRegex(ValueError, 'right_pillar'):
            matched_views(record, active, 0, group)
        active[0, CAMERAS.index('right_pillar')] = False
        self.assertEqual(matched_views(record, active, 0, group).sum(), 5)
        for rejected in ([121, stamps, 'packet'], [120, stamps, 'stale'],
                         [120, dict(stamps, back=136), 'packet']):
            with self.assertRaises(ValueError):
                matched_views(record, active, 0, rejected)

    def test_unmatched_is_a_review_flag_and_never_changes_occupancy(self):
        cars = np.zeros((6, 6), bool)
        cars[1, 1:3] = True
        cars[4, 2:4] = True
        known = cars.copy()
        rays = np.full((6, 20, 22), -1, int)
        rays[0, 1:9, 1:9] = 7
        rays[2, 2, 2] = 8
        rays[1, 1:8, 10:17] = 26
        observed = np.zeros_like(rays, bool)
        self.assertEqual(disagreement(cars, rays, observed), [1, [[0, 0, 65, [7, 8]]]])
        # One incidental hit cannot validate the entire component.
        observed[2, 3, 3] = True
        self.assertEqual(disagreement(cars, rays, observed), [1, [[0, 1, 65, [7, 8]]]])
        # The first camera now supports a row along its outside edge.
        observed[0, 0, 1:9] = True
        self.assertEqual(disagreement(cars, rays, observed), [1, []])
        np.testing.assert_array_equal(cars, known)

    def test_opposite_velocities_do_not_vote_for_stopped(self):
        pixels = np.float32([[-8, 0, 1], [8, 0, 1], [0, 9, 1], [0, -9, 1]])
        self.assertEqual(categorize(reading(pixels, slice(None))), 'other')
        pixels[2, 2] = .02
        self.assertEqual(categorize(reading(pixels, slice(None))), 'unknown')

    def test_occupancy_persists_when_flow_is_unknown(self):
        labels = np.full((200, 200, 16), 17, np.uint8)
        support = np.ones((200, 200), bool)
        support[0] = False
        cars = np.zeros_like(support)
        cars[12, 12:18] = True
        labels[cars, 0] = 4
        a = np.zeros((200, 200, 3), np.float32)
        b = np.zeros_like(a)
        a[cars] = (3.5, 0, .5)
        b[12, 12:16] = (0, 0, .3)
        grid, vectors, counts = pack(labels, support, cars, a, b)
        self.assertTrue((grid[0] == 0).all())
        np.testing.assert_array_equal(grid[cars], [13, 13, 13, 13, 12, 12])
        self.assertEqual(counts, [[0, 0, 6], [2, 4, 0]])
        self.assertEqual(list(map(len, vectors)), [1, 0])
        a[12, 12:15, 0] *= -1
        self.assertEqual(pack(labels, support, cars, a, b)[1][0], [])


if __name__ == '__main__':
    main()
