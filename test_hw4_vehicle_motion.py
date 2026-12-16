"""Synthetic checks for the motion layer. No masks, recordings or GPU needed."""
import unittest
from math import pi
import numpy as np

from hw4_vehicle_motion import (
    BodySizes, Observation, VehicleFilter, angle, bundle_images,
    local_pose, smooth_history, world_pose,
)


def sample(seq, track=1, xy=(0., 10.), edge=False, yaw=0.):
    return Observation(seq, track, np.array(xy), np.eye(2)*.04, yaw,
                       ('front',), edge, .85, 10., (1.8,4.6,1.6), False, edge)


class TestVehicleMotion(unittest.TestCase):
    def test_source_display_transform(self):
        pose = [2., -3., .9]
        for yaw in [0., 1., -2.6, 3.14]:
            camera = [-419., 12., yaw]
            world = world_pose(pose,camera)
            np.testing.assert_allclose(local_pose(*world,camera), pose, atol=1e-10)

    def test_prefix_and_nonuniform_ticks(self):
        def run(last):
            engine = VehicleFilter()
            return [engine.update(t,{1:sample(t,xy=(.2, v))}) for t,v in
                    [(0,10.),(1,10.2),(3,10.6),(4,10.8),(5,last)]]
        a,b = run(11.),run(11.7)
        for x,y in zip(a[:-1],b[:-1]):
            np.testing.assert_array_equal(x[1].x,y[1].x)
        backup = [z[1].x.copy() for z in a]
        first,second = smooth_history(a),smooth_history(b)
        self.assertGreater(abs(first[2][1].x[1]-second[2][1].x[1]),.001)
        for x,y in zip(a,backup):
            np.testing.assert_array_equal(x[1].x,y)
        self.assertEqual(a[2][1].F[1,3],2/36.)

    def test_warmup_and_reacquisition(self):
        f = VehicleFilter()
        states = [f.update(k,{1:sample(k,edge=True)}) for k in range(6)]
        gap = f.update(6,{})
        self.assertTrue(gap[1].show and gap[1].coast)
        self.assertEqual(gap[1].observed_seq,5)
        self.assertNotIn(1,smooth_history(states+[gap])[-1])
        seen = f.update(7,{1:sample(7)})
        self.assertTrue(smooth_history(states+[gap,seen])[-2][1].show)
        self.assertEqual(seen[1].count,7)
        self.assertFalse(f.update(8,{})[1].show)
        self.assertNotIn(1,f.update(18,{}))

    def test_suppress_duplicate_prediction(self):
        f = VehicleFilter()
        for k in range(6):
            f.update(k,{1:sample(k,edge=True)})
        out=f.update(6,{2:sample(6,track=2)})
        self.assertFalse(out[1].show)
        self.assertTrue(out[2].show)

    def test_clock_and_ids(self):
        f=VehicleFilter()
        f.update(4,{1:sample(4)})
        for t in [4,3]:
            with self.assertRaises(ValueError):
                f.update(t,{1:sample(t)})
        with self.assertRaises(ValueError):
            f.update(5,{2:sample(5)})
        self.assertFalse(bundle_images({'front':[{'track_id':None}]}))

    def test_yaw_wrap_and_covariance(self):
        f=VehicleFilter()
        rng=np.random.default_rng(43)
        for k in range(1,41):
            z=sample(k,xy=np.array([2.,10.-.2*k])+rng.normal(0,.04,2),
                     yaw=(pi-.015)*(-1)**k)
            s=f.update(k,{1:z})[1]
            self.assertLess(abs(angle(s.yaw-pi)),.15)
            self.assertGreater(np.linalg.eigvalsh(s.p).min(),0.)
        self.assertAlmostEqual(s.x[3],-7.2,delta=1.)

    def test_body_dimensions(self):
        sizes=BodySizes()
        def size(shape,d):
            row={'id':7,'body':{'shape':shape,'size':d}}
            return sizes.align([row])[0]['body']
        first=size(None,[1.85,4.6,1.55])
        for _ in range(2):
            a=size('cargo',[2.48,7.4,3.2])
            self.assertIsNone(a['shape'])
            np.testing.assert_array_equal(first['size'],a['size'])
        b=size('cargo',[2.48,7.4,3.2])
        self.assertEqual(b['shape'],'cargo')
        self.assertTrue(np.all(b['size']<=first['size']*1.01))


if __name__ == '__main__':
    unittest.main()
