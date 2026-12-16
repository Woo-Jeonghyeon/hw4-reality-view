"""Project the approved road registration and the physical camera rig."""
import numpy as np
from clip import CAMS, SEQ, MODELS, to_ego, to_world
from refit_hw4_public import ground
from hw4_approved_road import ground_from_camera


class RegisteredFloor:
    def __init__(self,*,legacy_ground=False):
        from render_hw4_fixed_scene import source_drive
        self.drive=source_drive(legacy_ground=legacy_ground)
        self.front_model=self.drive.road_models['front']

    def close(self):
        self.drive.close()

    def from_front(self,j,uv):
        raw=np.atleast_2d(uv)
        xy=ground(self.front_model,raw)
        if not self.drive.legacy_ground:
            xy=ground_from_camera('front',xy)
        return to_world(j,np.c_[xy,np.zeros(len(xy))])

    def per_metre(self,j,flat):
        m=MODELS['front']
        origin=to_world(j,m[[6,7,4]])
        return (origin-flat)/origin[2]

    def project(self,k,cam,xyz):
        # A 2-D ground warp is not a measured extrinsic. Preserve exactly its
        # z=0 mapping, then extend along rays from the frozen physical camera.
        q=to_ego(k,np.atleast_2d(xyz))
        m=MODELS[cam]
        centre=m[[6,7,4]]
        xy=centre[:2]+(q[:,:2]-centre[:2])*centre[2]/(centre[2]-q[:,2,None])
        return self.drive.floor_uv(cam,int(SEQ[k]),xy)

    def verify(self):
        for k in (0,255,540):
            uv=np.array([[220.,300.],[450.,340.]])
            flat=self.from_front(k,uv)
            np.testing.assert_allclose(self.project(k,'front',flat),uv,atol=1e-5)
            for cam in CAMS:
                xy=to_ego(k,flat)[:,:2]
                np.testing.assert_allclose(self.project(k,cam,flat),self.drive.floor_uv(cam,int(SEQ[k]),xy),atol=1e-6)
