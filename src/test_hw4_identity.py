"""Small deterministic tests with no recordings or learned weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from hw4_ego_dynamics import Ego
from hw4_identity import IdentityBank, distance, extract, mask_iou
from hw4_motion_guard import MotionGuard
from hw4_shared_views import SharedViews

SIZE = np.array([1.85, 4.6, 1.55])
MODELS = {
    c: np.array([600.0, 0.0, 3.0, 0.0, 1.5, 0.22, 0.0, 0.0])
    for c in ("front", "left_repeater", "back")
}


def host(k):
    return Ego(k, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def row(k, ident=1, x=0.0, y=26.0, hidden=False):
    return [
        ident,
        0,
        x,
        y,
        0.0,
        x,
        y,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        int(hidden),
        "unknown",
        "predict" if hidden else "observe",
        k - int(hidden),
        0.9,
        "observed",
    ]


def mask(color, x=300, number=9):
    ref = ("front", number)
    poly = [[x, 218], [x + 39, 218], [x + 39, 247], [x, 247]]
    item = {"score": 0.8, "box": [x, 218, x + 40, 248], "poly": poly}
    return extract(MODELS, {ref: item}, {ref: np.full((30, 40, 3), color, np.uint8)})


def simulate(frames):
    bank = IdentityBank(MODELS)
    guard = MotionGuard(MODELS)
    seen = []
    for k, (items, obs) in enumerate(frames):
        refs = [[("front", 9)] if not r[12] else [] for r in items]
        owners = bank.step(k / 30, host(k), 0.0, items, refs, obs, [SIZE] * len(items))
        result = guard.step(k / 30, host(k), 0.0, owners, obs, bank.actions)
        seen.append([(r, v) for r, v, _ in result])
    return seen


class OnlineTracking(unittest.TestCase):
    def test_mask_warp_and_chroma(self):
        a, b, c = [
            next(iter(obs.values()))
            for obs in (
                mask((205, 60, 40)),
                mask((205, 60, 40), 345),
                mask((40, 60, 205)),
            )
        ]
        self.assertEqual(mask_iou(a, b), 0)
        self.assertGreater(mask_iou(a, b, 45), 0.99)
        self.assertLess(distance(a.signature, b.signature), 0.01)
        self.assertGreater(distance(a.signature, c.signature), 40)

    def test_prediction_needs_a_measurement(self):
        self.assertEqual(simulate([([row(0, hidden=True)], {})]), [[]])

    def test_ambiguous_ownership_does_not_duplicate(self):
        own = IdentityBank(MODELS)
        proposals = {
            (1, 0): (row(0), [("back", 1)], SIZE),
            (2, 0): (row(0, 2), [("left_repeater", 2)], SIZE),
            (3, 0): (row(0, 3), [("left_repeater", 3)], SIZE),
        }
        samples = {
            q: SimpleNamespace(
                signature=np.zeros(12),
                score=0.9,
                rect=(300, 218, 340, 248),
                ref=q,
                width=40,
                height=30,
                clipped=False,
            )
            for _, refs, _ in proposals.values()
            for q in refs
        }
        own.shared.rig.envelopes = Mock(
            return_value=(np.array([[300, 218, 340, 248]] * 2), None, [9, 9])
        )
        kept = own.shared.step(0.0, np.zeros(3), proposals, samples, distance)
        self.assertEqual(len(kept), 3)
        del proposals[3, 0]
        single = SharedViews(MODELS)
        single.rig.envelopes = Mock(
            return_value=(np.array([[300, 218, 340, 248]]), None, [9])
        )
        one = single.step(0.1, np.zeros(3), proposals, samples, distance)
        self.assertEqual(list(one), [(2, 0)])
        self.assertEqual(set(one[2, 0][1]), set([("back", 1), ("left_repeater", 2)]))
        proposals[1, 0][1].append(("left_repeater", 3))
        self.assertEqual(
            len(single.step(0.2, np.zeros(3), proposals, samples, distance)), 2
        )

    def test_held_track_never_takes_occluder_colour(self):
        history = [([row(k)], mask((150, 60, 20))) for k in range(19)]
        folded = history + [
            ([row(19)], mask((210, 213, 218))),
            ([row(20, 2)], mask((150, 60, 20))),
        ]
        a = simulate(folded)
        self.assertEqual(a[:19], simulate(history))
        self.assertEqual(len(a[19]), 1)
        self.assertTrue(a[19][0][0][12])
        self.assertEqual(a[19][0][0][15], 18)
        self.assertFalse(a[19][0][1])
        self.assertEqual(a[20][0][0][0], 1)
        self.assertEqual(a[20][0][0][15], 20)
        self.assertEqual(a[20][0][1], [("front", 9)])

    def test_cutoff_and_clock(self):
        frames = [([row(k, x=0.03 * k)], mask((72, 73, 70))) for k in range(20)]
        full = simulate(frames)
        for cut in (1, 6, 12, 17):
            self.assertEqual(full[:cut], simulate(frames[:cut]))
        tracker = IdentityBank(MODELS)
        tracker.step(0.0, host(0), 0.0, [], [], {}, [])
        with self.assertRaises(ValueError):
            tracker.step(0.0, host(0), 0.0, [], [], {}, [])

    def test_brief_dropout_does_not_generate_a_fresh_measurement(self):
        good = mask((150, 60, 20))
        samples = [([row(k)], good) for k in range(6)]
        output = simulate(samples + [([], {})] * 7 + [([], good)])
        held, assignments = output[6][0]
        self.assertEqual(held[12], 1)
        self.assertEqual(held[15], 5)
        self.assertEqual(assignments, [])
        self.assertFalse(output[-2])
        self.assertFalse(output[-1])

    def test_short_history_cannot_coast_through_unobserved_space(self):
        samples = [([row(k)], mask((160, 51, 18))) for k in range(2)]
        self.assertFalse(simulate(samples + [([], {})])[-1])

    def test_gap_expires_without_visual_support(self):
        history = [([row(k)], mask((150, 60, 20))) for k in range(18)]
        frames = history + [([], mask((210, 213, 218)))] + [([], {}) for _ in range(46)]
        self.assertFalse(simulate(frames)[-1])


if __name__ == "__main__":
    unittest.main()
