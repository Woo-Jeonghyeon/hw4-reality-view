"""Frozen clip_00 physical rig and approved ground-plane registration."""
import json
from pathlib import Path
import numpy as np

PROFILE_PATH=Path(__file__).resolve().parent/"tesla_hw4/calibration/fixed_20s.json"
PROFILE=json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
ROAD=PROFILE["road"]
RIG_PATH=PROFILE_PATH.parent/PROFILE["rig_models"]

def physical_models():
    return {c:np.array(v,float) for c,v in json.loads(RIG_PATH.read_text())["models"].items()}

def inverse_screen_registration(cam):
    """Map pinned chase-view pixels to the camera's original ground projection."""
    dx,dy=ROAD["offset_px"][cam]
    shear=ROAD.get("horizontal_shear",{}).get(cam)
    slope=0.
    if shear:
        slope=shear["dx_per_row"]
        dx+=shear["shift_at_anchor_px"]-slope*shear["anchor_y_px"]
    return np.array([[1.,-slope,-dx],[0.,1.,-dy],[0.,0.,1.]])

def road_transforms():
    w,h=ROAD["canvas_wh"]
    f=ROAD["focal_px"]
    eye=np.asarray(ROAD["eye_m"])
    k=np.array([[f,0,(w-1)/2],[0,-f,(h-1)/2],[0,0,1]])
    plane=np.column_stack((np.eye(3)[:,:2],-eye))
    project=k@np.array(ROAD["view_rows"])@plane
    transforms={}
    for cam in ROAD["offset_px"]:
        transforms[cam]=np.linalg.solve(project,inverse_screen_registration(cam)@project)
    return transforms

_TRANSFORMS=road_transforms()

def original_floor_xy(cam,xy):
    """Inverse texture lookup, expressed in ego ground metres in any render view."""
    if not any(ROAD["offset_px"][cam]) and cam not in ROAD.get("horizontal_shear",{}):
        return xy
    t=_TRANSFORMS[cam]
    q=xy@t[:,:2].T+t[:,2]
    # A parallel ground ray lies at infinity. Keep it outside source support.
    w=q[...,2:]
    w=np.where(abs(w)<1e-9,np.where(w<0,-1.e-9,1.e-9),w)
    return q[...,:2]/w
