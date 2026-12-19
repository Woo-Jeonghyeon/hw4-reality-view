"""Synthetic checks for camera timing and per-exposure cache integrity."""
from dataclasses import asdict
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from hw4_camera_clock import CAMERAS, estimate, fingerprint, offsets, verify
from export_hw4_aligned import Segmenter, encode, exposures, image_hash


class Camera:
    def __init__(self):
        self.mapping = {tick: tick for tick in range(100)}

    def read(self, stamp):
        return np.full((2, 2, 3), self.mapping[stamp], np.uint8)


class TestClock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lags = dict(zip(CAMERAS, (-2, 0, 3, -9, 17, 0)))
        rng = np.random.default_rng(908)
        reference = rng.normal(size=(400, 3)) * .002
        motion = np.stack([np.roll(reference, d, axis=0)
                           for d in cls.lags.values()], axis=1)
        motion[45:60, 4] = np.nan
        motion += rng.normal(size=motion.shape)*.00012
        cls.motion = motion
        cls.result = estimate(motion, blocks=4)

    def test_recover_signed_lags_with_dropouts(self):
        self.assertEqual(offsets(self.result), self.lags)
        self.assertGreater(self.result['back'].after, .98)

    def test_abstain_on_still_periodic_changing_or_limit_peak(self):
        x = self.motion.copy()
        x[:, 0] = 0.
        x[:, 2] = np.tile([[.01, .01, 0.], [-.01, -.01, 0.]], (200, 1))
        x[200:, 3] = np.roll(x[200:, 1], 4, axis=0)
        x[:, 4] = np.roll(x[:, 1], 25, axis=0)
        scores = estimate(x, blocks=4)
        for i in (0, 2, 3, 4):
            self.assertFalse(scores[CAMERAS[i]].accepted)
        with self.assertRaises(ValueError):
            offsets(scores)
        with self.assertRaises(ValueError):
            estimate(x[:20])
        with self.assertRaises(ValueError):
            estimate(x, cameras=['front']*6)

    def test_recording_pre_roll_and_rig_bound_to_offsets(self):
        report = dict(reference='front', start=1, stop=400, hz=36, offsets=self.lags,
                      evidence={c: asdict(v) for c,v in self.result.items()},
                      rig_sha256='r', capture_sha256='a')
        self.assertEqual(verify(report, 'r', 'a', 400), self.lags)
        for change in [dict(hz=30), dict(rig_sha256='b'), dict(capture_sha256='c'),
                       dict(offsets=dict(self.lags, back=1)), dict(stop=401)]:
            with self.assertRaises(ValueError):
                verify(dict(report, **change), 'r', 'a', 400)
        report['evidence']['back']['windows'] = (1, -1)
        with self.assertRaises(ValueError):
            verify(report, 'r', 'a', 400)

    def test_read_exact_exposure_only(self):
        streams = {c: Camera() for c in CAMERAS}
        key = fingerprint(streams, 0, 40)
        del streams['front'].mapping[16]
        self.assertNotEqual(fingerprint(streams, 0, 40), key)
        images, stamps = exposures(streams, 16, self.lags)
        self.assertIsNone(stamps['front'])
        self.assertFalse(images['front'].any())
        for c in set(CAMERAS)-{'front'}:
            self.assertEqual(stamps[c], 16+self.lags[c])
            self.assertTrue((images[c] == stamps[c]).all())

    def test_cache_refuses_other_images_ticks_and_settings(self):
        images, stamps = exposures({c: Camera() for c in CAMERAS}, 32, self.lags)
        masks = {c: [] for c in CAMERAS}
        with TemporaryDirectory() as d:
            cache = Path(d)/'masks.gz'
            cfg = {'detector': 'example'}
            with gzip.open(cache, 'wt', encoding='ascii') as log:
                log.write(encode(cfg)+'\n')
                log.write(encode([[32, stamps, image_hash(images)], masks])+'\n')
            with Segmenter(cache, cfg, None) as detector:
                self.assertEqual(detector.masks(32, stamps, images), masks)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                with Segmenter(cache, {}, None):
                    self.fail('invalid model accepted')
            with self.assertRaisesRegex(ValueError, 'trailing'):
                with Segmenter(cache, cfg, None):
                    pass
            for tick, stamps_now, image in [(31, stamps, images), (32, dict(stamps, front=7), images),
                                            (32, stamps, dict(images, front=images['front']+1))]:
                with self.assertRaisesRegex(ValueError, 'exposure mismatch'):
                    with Segmenter(cache, cfg, None) as detector:
                        detector.masks(tick, stamps_now, image)

    def test_numeric_export(self):
        self.assertEqual(encode([np.int32(5), np.float64(.25)]), '[5,0.25]')
        with self.assertRaises(ValueError):
            encode([np.nan])


if __name__ == '__main__':
    unittest.main()
