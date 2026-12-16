"""Causal synchronization, handedness and guardrail tests for the HW4 observer."""
from math import radians, pi, sin, cos
import unittest
import numpy as np

from hw4_vehicle_motion import Observation, local_pose
from hw4_ego_dynamics import (
    Packet, EgoClock, Ego, Observer, DynamicsFilter, curvature_gain, relative_output
)


def sample(n,x=1.,cam='a',yaw=0.,contact=False):
    return Observation(n,7,np.array([x,10.]),np.eye(2)*.03,yaw,(cam,),False,.98,
                       10.,(1.8,4.6,1.55),contact,True)


class TestEgo(unittest.TestCase):
    def test_curvature_prefix_and_low_excitation(self):
        k=1./38.
        h=[Packet(j,10.,-.5,3.18-5.*k*j/36.,-50*k,0.) for j in range(100)]
        self.assertAlmostEqual(curvature_gain(h,90),k)
        h[90:]=[Packet(j,12.,0.,.6,0.,-.3) for j in range(90,100)]
        self.assertAlmostEqual(curvature_gain(h,90),k)
        self.assertEqual(curvature_gain(h[:5],5),.027)

    def test_consume_intermediate_and_no_lookahead(self):
        consumed=[]
        def packets():
            for n in range(12):
                consumed.append(n)
                yield Packet(n,12.,-.6,-.2,.1,1.)
        obs=EgoClock(packets(),4)
        self.assertEqual(consumed,list(range(5)))
        self.assertEqual(obs.advance(4).seq,4)
        a=obs.advance(6)
        self.assertIs(obs.advance(6),a)
        self.assertEqual(consumed,list(range(7)))
        self.assertRaises(ValueError,obs.advance,4)
        gap=EgoClock([Packet(n,0.,0.,0.,0.,0.) for n in (2,4)],2)
        gap.advance(2)
        self.assertRaises(ValueError,gap.advance,4)

    def test_stopped_steer_missing_acc_and_wrap(self):
        f=Observer(.026)
        for n,h in enumerate([pi-.01,-pi+.01,-pi+.02]):
            state=f.step(Packet(n,0.,1.,h,np.nan,0.))
            self.assertAlmostEqual(state.rate,0.)
            self.assertTrue(abs(state.yaw-pi)<.03)
            self.assertAlmostEqual(state.pose(.12)[1],0.)
        self.assertRaises(ValueError,state.pose,-.01)
        self.assertRaises(ValueError,f.step,Packet(3,float('nan'),0.,0.,0.,0.))

    def test_steering_and_acceleration_are_active(self):
        def step(steer=0.,side=0.,long=0.,**flags):
            f=Observer(.027,**flags)
            for j in range(6):
                s=f.step(Packet(j,10.,steer,0.,side,long))
            return s
        self.assertLess(step(steer=-.2).pose(.2)[0],0.)
        self.assertGreater(step(side=.5).pose(.2)[0],0.)
        self.assertGreater(step(long=1.).pose(.2)[1],step().pose(.2)[1])
        self.assertAlmostEqual(step(steer=-.2,steering=False).rate,0.)
        self.assertAlmostEqual(step(side=.5,acceleration=False).rate,0.)
        self.assertAlmostEqual(step(long=1.,acceleration=False).speed,10.)

    def test_small_steering_offset_does_not_invent_a_turn(self):
        observer=Observer(.027)
        for k in range(10):
            e=observer.step(Packet(k,12.,radians(.75),0.,.10,0.))
        self.assertAlmostEqual(e.rate,0.)
        self.assertAlmostEqual(e.pose(.2)[2],0.)
        e=observer.step(Packet(10,12.,radians(30.),0.,1.,.5))
        self.assertGreater(e.rate,0.)

    def test_yaw_rate_sign_and_velocity_derivative(self):
        e=Ego(0,12.,-7.,.3,13.,-.25,.7,0.,0.,-.3,-2.)
        p=np.array([8.,19.])
        v=np.array([.4,-.5])
        x0=local_pose(p,0.,e.pose())
        x1=local_pose(p+v*1e-6,0.,e.pose(1e-6))
        actual=np.subtract(x1[:2],x0[:2])/1e-6
        np.testing.assert_allclose(e.relative(p,v)[2:],actual,atol=.00001)

    def test_published_positions_are_bounded_and_do_not_change_the_filter(self):
        f,reference=DynamicsFilter(),DynamicsFilter(stabilize=False)
        changed=False
        for k,x in enumerate([1.,1.,1.,1.8,1.3,1.7,2.6,1.8,1.9]):
            z={7:sample(k,x)}
            a=f.correct(k,z,{})[7]
            b=reference.correct(k,z,{})[7]
            np.testing.assert_array_equal(f.active[7].x,b.x)
            np.testing.assert_array_equal(a.x[2:],b.x[2:])
            np.testing.assert_array_equal(a.p,b.p)
            distance=np.linalg.norm(a.x[:2]-b.x[:2])
            self.assertLessEqual(distance,.150000001)
            changed|=distance>.001
        self.assertTrue(changed)
        z={7:sample(23,20.)}
        np.testing.assert_array_equal(f.correct(23,z,{})[7].x,z[7].xy.tolist()+[0.,0.])

    def test_reject_motion_and_colour_together(self):
        def replay(dx,col,cam='b'):
            f=DynamicsFilter()
            for n in range(9):
                f.correct(n,{7:sample(n)},{7:[[15.,24.,35.]]})
            saved=f.correct(10,{}, {})
            f.correct(12,{7:sample(12,1.+dx,cam)},{7:[col]})
            self.assertIn(7,saved)
            return f
        bright=[135.,146.,120.]
        rejected=replay(9.,bright)
        self.assertEqual(rejected.segments[7],1)
        self.assertEqual(rejected.active[7].count,1)
        self.assertEqual(len(rejected.breaks),1)
        self.assertFalse(replay(.05,bright).breaks)
        self.assertFalse(replay(9.,[16.,25.,35.]).breaks)
        self.assertFalse(replay(9.,bright,'a').breaks)

    def test_motion_projection_and_clock(self):
        f=DynamicsFilter()
        g=Observer(.027)
        for n in range(32):
            e=g.step(Packet(n,10.,0.,0.,0.,0.))
            s=f.correct(n,{7:sample(n,1.+.15*n)}, {})[7]
            self.assertGreater(np.linalg.eigvalsh(s.p).min(),0.)
        display,exposure,dv=relative_output(s,e,.02)
        self.assertAlmostEqual(display[1]-exposure[1],dv[1]*.02,places=7)
        self.assertRaises(ValueError,f.step,{'seq':33},e,{})


if __name__=='__main__':
    unittest.main()
