"""Regression tests for the photo path of fixed-size vehicle tracks."""
import unittest
import numpy as np
from hw4_vehicle_appearance import observed_surface
from evaluate_hw4_stability import pack_surfaces

class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.cam=[400.,0.,0.,0.,1.5,.1,0.,0.]
        image=np.full((416,640,3),102,np.uint8)
        det={'box':[288,150,350,231],'poly':[[288,150],[350,150],[350,231],[288,231]]}
        self.size=[1.8,4.6,1.55]
        self.photo=observed_surface(image,det,self.cam,np.array([0.,12.]),np.eye(2),self.size)
        self.src=dict(id=13,body=dict(photo=self.photo))
        self.cars=dict(id=7,body=dict(photo=self.photo))
        self.row=[7,0,0.,12.,0.,0.,12.,0.,0.,0.,0.,0.,0,'moving','observe',1,.95]
    def pack(self,ref=None):
        return pack_surfaces([self.row],[self.cars],[self.src] if ref is None else ref,{'7/0':dict(size=self.size)},{'front':self.cam})
    def test_different_ids_same_exposure_identical_patch_can_be_reused(self):
        patch=self.pack()[0]
        self.assertEqual(patch['ref'],13)
        self.assertNotIn('rgba',patch)
        np.testing.assert_allclose(patch['eye'],[0.,-12.,1.5])
        np.testing.assert_allclose(patch['affine'],self.photo['affine'])
    def test_same_id_different_pixels_never_reuses_another_car(self):
        other=dict(id=7,body=dict(photo={**self.photo,'rgba':'different'}))
        patch=self.pack([other])[0]
        self.assertNotIn('ref',patch)
        self.assertEqual(patch['rgba'],self.photo['rgba'])
    def test_use_capture_pose_instead_of_chase_pose(self):
        self.row[5]=1.5
        p=self.pack()[0]
        np.testing.assert_allclose(p['eye'],[-1.5,-12.,1.5])
    def test_predicted_frame_does_not_acquire_another_surface(self):
        self.row[12]=1
        self.assertEqual(self.pack(),[None])
    def test_missing_or_invalid_surface_is_safe(self):
        self.cars['body']['photo']=None
        self.assertEqual(self.pack(),[None])
        self.cars['body']['photo']=self.photo
        self.row[6]=-40.
        self.assertEqual(self.pack(),[None])

if __name__=='__main__':unittest.main()
