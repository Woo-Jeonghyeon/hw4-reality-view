"""Small deterministic tests for box matching and 3-frame motion checks."""
import unittest
from hw4_detection_audit import np
from hw4_detection_score import match, size
from hw4_detection_motion_check import steps, summarize, level


class DetectionReview(unittest.TestCase):
    def test_box_sizes(self):
        self.assertTrue(size([5,5,37,21]))
        self.assertFalse(size([0,1,32,16]))

    def test_one_to_one(self):
        a=[0,0,10,10]
        b=[4,0,14,10]
        _,pairs=match([a,b],[[1,0,11,10],[0,0,7,10]])
        self.assertEqual(pairs,{0:1,1:0})
        self.assertEqual(len(match([a,b],[a])[1]),1)
        self.assertEqual(match([a],[])[1],{})
        self.assertEqual(match([],[])[1],{})

    def test_half_iou(self):
        self.assertEqual(match([[0,0,10,10]],[[0,0,5,10]])[1],{0:0})

    def test_bands(self):
        self.assertEqual([level(a) for a in [20,20.1,40,40.1]],['0-20','20-40','20-40','40+'])

    def test_three_frames(self):
        def row(x,segment=0,seen=True):
            return {(10,segment):dict(world=np.array([0.,x]),radius=x,speed=3.,seen=seen)}
        series=[row(24),row(25),row(26),row(27.5,seen=False),row(28,1)]
        errors=steps(series)
        self.assertEqual([r['step_error_m'] for r in errors],[0.,.5])
        self.assertEqual([r['observed'] for r in errors],[1,0])
        self.assertEqual(summarize(errors)['jumps25'],1)


if __name__=='__main__':unittest.main()
