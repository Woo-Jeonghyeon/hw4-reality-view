"""Fit one pickup track from visible wheel centers in the two left HW4 cameras."""
from functools import lru_cache
import json
import cv2
import numpy as np
from hw4_frame_tracking import project
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from calibrate_hw4_road import basis
import fit_hw4_gaussians as gs

OUT = gs.ROOT / "pickup"
CAMERAS = {c: np.array(v["model"]) for c, v in json.loads(
    (gs.ROOT / "calibration/public_overlap_refit.json").read_text())["cameras"].items()}
POSES = gs.trajectory()
# Manually marked centers of the driver's front/rear wheels on 360x234 previews.
MARKS = {
 "left_pillar": [
 (372,351,135,0,0),(378,343,139,0,0),(384,329,147,0,0),
 (390,306,157,338,143),(396,268,170,325,147),(402,192,177,307,149),
 (408,87,188,277,149),(414,0,0,227,154),(420,0,0,146,169),
 (426,0,0,56,175)],
 "left_repeater": [
 (404,322,159,0,0),(410,228,151,0,0),(416,170,140,0,0),
 (422,142,133,310,151),(428,122,128,235,144),(434,107,124,182,135),
 (440,94,121,148,129),(448,85,119,117,126),(458,76,116,95,122),
 (474,64,114,78,118)]}
# Source regions around the target; separate white pickup across the junction is excluded.
BOXES = {
 "left_pillar": [(372,302,82,359,149),(378,286,81,359,155),(384,257,78,353,166),
 (390,217,76,345,179),(396,156,72,338,195),(402,88,68,323,210),
 (408,-10,60,302,220),(414,-10,54,269,193),(420,-10,58,214,204),
 (426,-10,93,132,207),(432,-10,97,44,161),(436,-10,99,0,157)],
 "left_repeater":[(398,359,73,361,130),(402,291,65,361,202),(404,253,52,361,202),
 (410,193,43,361,189),(416,147,43,361,180),(422,120,47,361,183),
 (428,107,57,321,171),(434,95,69,274,152),(440,86,76,230,143),
 (448,79,83,183,137),(458,70,88,145,131),(474,58,92,104,124),
 (490,47,96,84,122),(512,37,98,65,120),(550,23,100,43,118)]}
def frame_axes(yaw):
    a=np.deg2rad(yaw)
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])

def pose(param,s):
    # Short pass modeled as straight driving with fitted longitudinal acceleration.
    x,y,yaw,v,acc, *_=param
    t=(s-402)/36
    axes=frame_axes(yaw)
    center=np.array([x,y])+(v*t+.5*acc*t*t)*axes[1]
    ego,rot=POSES[s]
    return (center-ego)@rot,axes@rot

def fit():
    data=[(c,s,axis,np.array([x,y])) for c,rows in MARKS.items() for s,fx,fy,rx,ry in rows
          for axis,x,y in [(1,fx,fy),(-1,rx,ry)] if x]
    def residual(param, records):
        diffs=[]
        for c,s,axis,uv in records:
            xy,orient=pose(param,s)
            track, wheelbase, hub_height=param[5:8]
            point=np.r_[xy+np.array([-track/2,axis*wheelbase/2])@orient,hub_height]
            model=CAMERAS[c].copy()
            j=8 if c=="left_pillar" else 10
            model[1:3]+=param[j:j+2]
            pred=project(model,point)[0]
            diffs.extend((pred+.5)*.5625-.5-uv)
        return np.array(diffs)
    def solve(train):
        def fun(p):
            return np.r_[residual(p,train),(p[5]-1.74)/.065,(p[6]-3.69)/.12,(p[7]-.4)/.8, p[4]/1.7, p[8:]/1.5]
        return least_squares(fun,[-11,2,116,0,0,1.74,3.69,.1,0,0,0,0],
            bounds=([-30,-10,60,-9,-7,1.55,3.4,-1.2,-10,-8,-10,-8],[15,30,220,17,7,1.98,4.1,.7,10,8,10,8]),loss="soft_l1",f_scale=2.).x
    check=[d for d in data if d[1] in (390,414,416,434,458)]
    training=[d for d in data if d[1] not in (390,414,416,434,458)]
    err=np.linalg.norm(residual(solve(training),check).reshape(-1,2),axis=1)
    p=solve(data)
    return p,{"parameters":p.tolist(),"held_out_wheel_centers":len(check),
              "held_out_median_px_at_360":float(np.median(err)),"held_out_max_px_at_360":float(max(err)),
              "all_median_px_at_360":float(np.median(np.linalg.norm(residual(p,data).reshape(-1,2),axis=1)))}

@lru_cache(256)
def source_mask(cam,seq):
    mask=np.zeros((416,640),np.uint8)
    if cam not in BOXES:return mask
    boxes=np.array(BOXES[cam])
    if seq<boxes[0,0] or seq>boxes[-1,0]:return mask
    l,t,r,b=np.round(PchipInterpolator(boxes[:,0],boxes[:,1:])(seq)/.5625).astype(int)
    # Target parts extending beyond the image are kept inside the foreground crop.
    l,t=max(0,l-3),max(0,t-4);r,b=min(639,r+3),min(415,b+2)
    if r<=l or b<=t:return mask
    image=gs.picture(cam,seq)
    label=np.zeros_like(mask)
    label[t:b+1,l:r+1]=cv2.GC_PR_FGD
    cv2.grabCut(image,label,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),3,cv2.GC_INIT_WITH_MASK)
    chosen=np.uint8(label%2)
    if chosen.sum()<.28*(b-t)*(r-l):
        chosen[t:b+1,l:r+1]=1
    return cv2.dilate(chosen,np.ones((7,7),np.uint8))

if __name__=="__main__":
    p,stats=fit()
    print(stats)
    OUT.mkdir(exist_ok=True)
    (OUT/"track.json").write_text(json.dumps(stats,indent=2))
