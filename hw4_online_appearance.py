"""Incremental road-vehicle pose, roof profile and paint from camera masks."""
from hw4_vehicle_appearance import Appearance, make_mesh

import cv2
import numpy as np

from hw4_traffic_tracks import ImageTracker, fitted_center
from hw4_vehicle_tracks20 import axes, box_points, project
from refit_hw4_public import ground
from render_hw4_surface_locked import EYE, VIEW, screen


class OnlineVehicles:
    def __init__(self,models,road_axes):
        self.models=models
        self.road_axes=road_axes
        self.trackers={cam:ImageTracker() for cam in models}
        self.states={}
        self.displayed={}

    def step(self,seq,pose,images,detections,exclude):
        origin,rot=pose
        candidates=[]
        for cam,items in detections.items():
            tracker=self.trackers[cam]
            ids=tracker.step(seq,items)
            model=self.models[cam]
            for k,(identity,det) in enumerate(zip(ids,items)):
                l,t,r,b=det['box']
                if k==exclude.get(cam) or r-l<13 or b-t<11 or b>412:
                    continue
                foot=ground(model,np.array([.5*(l+r),b-1]))
                if not np.isfinite(foot).all() or np.linalg.norm(foot)>100:
                    continue
                lateral=(foot@rot.T+origin)@self.road_axes[1]
                if not -29<lateral<19:
                    continue
                orient=axes(self.road_axes[0]@rot*(-1 if lateral<1 else 1))
                key=(cam,identity)
                state=self.states.get(key)
                if state is None:
                    state=Appearance()
                xy=fitted_center(model,np.array(det['box']),orient,state.dimensions)
                if xy is None or np.linalg.norm(xy)>70:
                    continue
                world=xy@rot.T+origin
                if not -26<world@self.road_axes[1]<17:
                    continue
                delta=seq-state.last
                if state.world is not None and 0<delta<=8:
                    predicted=state.world+delta*state.velocity
                    residual=world-predicted
                    if np.linalg.norm(residual)>4.5:
                        continue
                    world=predicted+.58*residual
                    state.velocity+=.13*residual/delta
                self.states[key]=state
                state.world,state.last=world,seq
                center=(world-origin)@rot
                state.observe(images[cam],det,model,center,orient)
                # A confidently detected vehicle entering a side image is only
                # partly visible. Its box width is not a confirmation counter.
                entering=(cam.endswith('pillar') and (l<=2 or r>=638) and
                          r-l>=24 and b-t>=28 and det['score']>=.65)
                if state.samples<3 and not entering and key not in self.displayed:
                    continue
                box=box_points(center,orient,*state.dimensions)
                if np.min(((box-EYE)@VIEW.T)[:,2])<1.5:
                    continue
                uv=screen(box)
                if uv[:,0].max()<0 or uv[:,0].min()>639 or uv[:,1].min()>359:
                    continue
                candidates.append((cam,identity,k,center,orient))
        self.states={k:v for k,v in self.states.items() if seq-v.last<=8}
        selected=[]
        for obs in candidates:
            if all(np.linalg.norm(obs[3]-other[3])>3.6 for other in selected):
                selected.append(obs)
        # Bridge at most two missing output frames. A current observation
        # always takes precedence; never feed predictions back into measurement.
        measured={(c,i) for c,i,*_ in selected}
        for key,world_axes in self.displayed.items():
            state=self.states.get(key)
            if state is None or key in measured or not 0<seq-state.last<=4:
                continue
            xy=(state.world+(seq-state.last)*state.velocity-origin)@rot
            orient=world_axes@rot
            box=box_points(xy,orient,*state.dimensions)
            if ((box-EYE)@VIEW.T)[:,2].min()<=1.5:
                continue
            uv=screen(box)
            if uv[:,0].max()<0 or uv[:,0].min()>639 or uv[:,1].min()>359:
                continue
            if all(np.linalg.norm(xy-other[3])>4.5 for other in selected):
                selected.append((*key,None,xy,orient))
        self.displayed={(c,i):ori@rot.T for c,i,_,_,ori in selected}
        return selected,candidates
