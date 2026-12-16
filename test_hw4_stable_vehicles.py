"""Small in-memory checks. No recordings or model weights required."""
import unittest
import numpy as np
from hw4_vehicle_motion import Observation
from hw4_ego_dynamics import Ego
from hw4_stable_vehicles import BodyLedger, MotionEvidence, Stabilizer

def obs(t, y=10., cam='front', std=.12, border=True):
    return Observation(t,17,np.array([0.,y]),np.eye(2)*std**2,0.,(cam,),
                       False,.95,abs(y),(1.85,4.6,1.55),False,border)

def ego(t):
    return Ego(t,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.)

def point(z,segment=0,height=1.55):
    return {z.tid:dict(obs=z,segment=segment,body=dict(size=(1.85,4.6,height)))}

class BodyTests(unittest.TestCase):
    def vote(self,l,t,kind=2,shape=None,cam='a',key=(17,0)):
        item=dict(id=5,cls=kind,box=[5,75,130,203],score=.9)
        l.update_images(dict(seq=t,image_tracks={cam:[item]}))
        return l.choose(key,t,dict(body=dict(shape=shape,paint=[.1,.3,.4]),cls=kind),[(cam,item,None)],[])

    def test_shape_is_immutable_after_confirmation(self):
        l=BodyLedger()
        self.assertIsNone(self.vote(l,0))
        body=self.vote(l,1)
        self.assertEqual(body['shape'],'round')
        self.assertEqual(body['lock'],1)
        for t in range(2,9):
            self.assertIs(self.vote(l,t,7,'cargo','side'),body)
        self.assertEqual(body['size'],[1.85,4.6,1.55])
        self.assertEqual(body['cls'],2)

    def test_pending_and_confirmed_pickup(self):
        l=BodyLedger()
        for t in range(3):self.assertIsNone(self.vote(l,t,7))
        p=self.vote(l,3,7,'pickup')
        self.assertEqual(p['shape'],'pickup')
        self.assertIs(self.vote(l,4,7,'cargo'),p)

    def test_no_prior_from_expired_box_track(self):
        l=BodyLedger()
        self.vote(l,3,7,'pickup')
        self.assertIsNone(self.vote(l,24,2,key=(19,0)))

class EvidenceTests(unittest.TestCase):
    def test_uncertain_is_not_stopped(self):
        f=MotionEvidence()
        for t in range(35):f.observe(obs(t,68.,std=4.),np.zeros(2))
        self.assertEqual(f.label,'unknown')

    def test_stationary_then_restart(self):
        f=MotionEvidence()
        for t in range(35):f.observe(obs(t),np.zeros(2))
        self.assertEqual(f.label,'stopped')
        for t in range(35,52):f.observe(obs(t,10.+.2*(t-34)),np.array([0.,7.2]))
        self.assertEqual(f.label,'moving')
        self.assertIsNone(f.anchor)

class TrackerTests(unittest.TestCase):
    def test_gap_bridged_without_inventing_an_observation(self):
        f=Stabilizer()
        for t in range(16):a=f.step(ego(t),point(obs(t,10.+.1*t)))[17]
        b=f.step(ego(16),{})[17]
        self.assertEqual(b.event,'predict')
        self.assertEqual(b.state.observed_seq,15)
        self.assertIs(a.body,b.body)
        np.testing.assert_allclose(b.state.x[:2],a.state.x[:2]+a.state.x[2:]/36.)
        self.assertEqual(len(f.motion[17].history),16)
        c=f.step(ego(17),point(obs(17,11.7,'pillar')))[17]
        self.assertEqual(c.event,'handoff')
        self.assertIs(c.body,a.body)
        self.assertEqual(c.state.observed_seq,17)
        for t in range(18,28):end=f.step(ego(t),{})
        self.assertFalse(end)

    def test_no_prediction_away_from_edge(self):
        f=Stabilizer()
        for t in range(9):f.step(ego(t),point(obs(t,border=False)))
        self.assertNotIn(17,f.step(ego(9),{}))

    def test_changing_shell_rejected_unless_new_segment(self):
        f=Stabilizer()
        f.step(ego(0),point(obs(0)))
        with self.assertRaises(ValueError):f.step(ego(1),point(obs(1),height=2.8))
        new=f.step(ego(2),point(obs(2),segment=1,height=2.8))[17]
        self.assertEqual(new.segment,1)
        self.assertEqual(new.body['size'][-1],2.8)

    def test_time_guard(self):
        f=Stabilizer()
        f.step(ego(1),point(obs(1)))
        with self.assertRaises(ValueError):f.step(ego(1),point(obs(1)))
        with self.assertRaises(ValueError):f.step(ego(2),point(obs(3)))

    def test_published_prefix_unchanged_by_later_motion(self):
        f=Stabilizer()
        first=[]
        for t in range(12):first.append(f.step(ego(t),point(obs(t,8.+t*.2)))[17])
        frozen=[p.state.x.copy() for p in first]
        for t in range(12,50):f.step(ego(t),point(obs(t,12.,'side')))
        np.testing.assert_array_equal([p.state.x for p in first],frozen)

    def test_no_range_cutoff_and_smaller_depth_gain(self):
        def gain(y,s):
            f=Stabilizer()
            for t in range(7):o=f.step(ego(t),point(obs(t,y,std=s)))[17]
            return o.gain
        self.assertLess(gain(72.,3.),gain(9.,.1))

if __name__=='__main__':
    unittest.main()
