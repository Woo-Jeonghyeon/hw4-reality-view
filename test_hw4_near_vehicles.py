"""Geometry checks with synthetic cars. No recordings or wheel annotations."""
import unittest
import numpy as np
from hw4_frame_tracking import box_points,project
from hw4_vehicle_motion import rot,wheels,angle
from hw4_near_vehicles import fit_box,fit_axles,NearTracker

SIZE=(1.85,4.6,1.55)
CAM=np.array([236.,-179.,33.,-1.,.85,.57,-.05,-2.44])

class PoseChecks(unittest.TestCase):
    def test_wide_lens_box_across_optical_plane(self):
        centre=np.array([-12.,-5.])
        yaw=np.pi
        uv,d=project(CAM,box_points(centre,rot(yaw).T,*SIZE))
        self.assertLess(d.min(),.3)
        box=np.r_[uv.min(0),uv.max(0)]
        self.assertLess(box[2],637)
        seed=np.array([-18.,-4.])
        xy=fit_box(seed,yaw,SIZE,[(CAM,box,.9)])
        self.assertLess(np.linalg.norm(xy-centre),1.)

    def test_degenerate_box_not_used(self):
        p=np.array([-4.,-10.])
        for b in ([1,150,60,201],[100,150,102,151],[0,0,639,414]):
            self.assertIsNone(fit_box(p,0.,SIZE,[(CAM,b,.8)]))

    def test_two_partial_views_can_establish_the_axis(self):
        left=np.array([475.,-74.,5.,0.,1.5,.48,-.7,-.4])
        other=np.array([338.,-132.,10.,0.,1.0,.42,-.8,1.3])
        centre=np.array([-5.,-1.])
        yaw=np.radians(179)
        items=[]
        for j,camera in enumerate([left,other]):
            xy=wheels(centre,rot(yaw).T,SIZE,camera)[j]
            p=project(camera,np.array([*xy,0.]))[0]
            items.append((camera,np.array([p])))
        self.assertIsNone(fit_axles(centre,yaw,SIZE,'round',items[:1]))
        pose=fit_axles(centre+.04,-np.pi+.04,SIZE,'round',items)
        self.assertLess(abs(angle(pose[2]-yaw)),.01)
        np.testing.assert_allclose(pose[:2],centre,atol=.02)

    def test_lamp_hypothesis_needs_repeated_evidence(self):
        from evaluate_hw4_near import reverse_keys
        cases={(1,0):[-.8,-.9],(2,0):[-.8]*6,(3,0):[.9]*9,
               (4,0):[-.9,-.9,-.9,.8],(5,0):[-.1]*6}
        self.assertEqual(reverse_keys(cases),{(2,0)})

    def test_stopped_or_missing_does_not_invent_motion(self):
        from test_hw4_stable_vehicles import obs,ego,point,Stabilizer
        a=Stabilizer()
        b=NearTracker()
        for k in range(36):
            m=point(obs(k,10.))
            out=a.step(ego(k),m)
            prev=b.step(ego(k),m,out,{})
            self.assertEqual(prev.keys(),out.keys())
            np.testing.assert_allclose(prev[17].state.x,out[17].state.x)
        self.assertEqual(prev[17].status,'stopped')
        for k in range(36,49):
            out=a.step(ego(k),{})
            q=b.step(ego(k),{},out,{})
            self.assertEqual(q.keys(),out.keys())
            if q:np.testing.assert_allclose(q[17].state.x,prev[17].state.x)
        self.assertFalse(q)

    def test_new_segment_does_not_inherit_prior(self):
        from test_hw4_stable_vehicles import obs,ego,point,Stabilizer
        a=Stabilizer()
        b=NearTracker()
        for k in range(9):
            m=point(obs(k,10.+k*.2))
            out=a.step(ego(k),m)
            prior=b.step(ego(k),m,out,{})
        before=prior[17].state.x.copy()
        m=point(obs(9,21.),segment=1,height=2.1)
        q=b.step(ego(9),m,a.step(ego(9),m),{})
        np.testing.assert_allclose(q[17].state.x,[0,21,0,0])
        np.testing.assert_array_equal(prior[17].state.x,before)
        self.assertEqual(q[17].segment,1)

    def test_reprojection_skips_full_dual_view(self):
        from hw4_near_vehicles import adjusted
        from test_hw4_stable_vehicles import obs
        z=obs(1,14.)
        m=dict(obs=z,views=[('side',[15,20,175,110],.8),('back',[331,80,410,115],.7)])
        self.assertIs(adjusted(m,(np.ones(2),None)),m)
