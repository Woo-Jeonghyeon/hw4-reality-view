"""Fit short rigid traffic tracks only where camera silhouettes constrain a road vehicle."""
from collections import defaultdict

import numpy as np
from hw4_frame_tracking import ImageTracker, fitted_center
from scipy.ndimage import gaussian_filter1d, median_filter

from hw4_vehicle_tracks20 import BOXES, DOOR_SEARCH, POSES, SEQUENCES, axes, box_points, project
from refit_hw4_public import ground
from render_hw4_road_pass import AX
from render_hw4_surface_locked import EYE, VIEW, screen


def masks_for_known(cam,s,items):
    if cam=='front':
        key=DOOR_SEARCH
        cx,cy,w=[np.interp(s,key[:,0],col) for col in key[:,1:].T]
        anchor=np.array([cx-w*.39,cy-w*.30,cx+w*.39,cy+w*.29])
    elif cam in BOXES and BOXES[cam][0][0]<=s<=BOXES[cam][-1][0]:
        key=np.array(BOXES[cam])
        anchor=np.array([np.interp(s,key[:,0],col) for col in key[:,1:].T])/.5625
    else:
        return None
    if not items:
        return None
    bb=np.array([d['box'] for d in items])
    overlap=np.maximum(0,np.minimum(bb[:,2:],anchor[2:])-np.maximum(bb[:,:2],anchor[:2])).prod(1)
    union=np.prod(bb[:,2:]-bb[:,:2],1)+np.prod(anchor[2:]-anchor[:2])-overlap
    i=np.argmax(overlap/np.maximum(union,1))
    return int(i) if overlap[i]/max(1,union[i])>.13 else None


def image_tracks(items):
    tracker=ImageTracker()
    paths=defaultdict(list)
    for seq in SEQUENCES:
        det=items[int(seq)]
        for k,i in enumerate(tracker.step(seq,det)):
            paths[i].append((int(seq),k,np.array(det[k]['box'],float)))
    return paths


def traffic_tracks(data,models,profiles=None):
    known={cam:{int(s):masks_for_known(cam,int(s),items) for s,items in rows.items() if s>=372}
           for cam,rows in data.items()}
    by_seq=defaultdict(list)
    for cam in ('left_pillar','front','right_pillar'):
        for local_id,track in image_tracks(data[cam]).items():
            dims=(profiles or {}).get((cam,local_id),(1.85,4.65,1.55))
            if len(track)<5 or sum(known[cam][s]==k for s,k,_ in track)>len(track)*.20:
                continue
            obs=[]
            for s,k,bb in track:
                l,t,r,b=bb
                if r-l<13 or b-t<11 or b>412 or known[cam][s]==k:
                    continue
                pos,rot=POSES[s]
                foot=ground(models[cam],np.array([.5*(l+r),b-1]))
                if not np.isfinite(foot).all() or np.linalg.norm(foot)>110:
                    continue
                side=(foot@rot.T+pos)@AX[1]
                sign=-1 if side<1 else 1
                orient=axes(sign*AX[0]@rot)
                xy=fitted_center(models[cam],bb,orient,dims)
                if xy is None:
                    continue
                wl=(xy@rot.T+pos)@AX.T
                # The four to six travel lanes only. Dealership inventory and
                # distant parking lots have no measurable ground position here.
                if not -26<wl[1]<17 or np.linalg.norm(xy)>72:
                    continue
                obs.append((s,k,xy@rot.T+pos,sign))
            if len(obs)<5:
                continue
            # Split long detection gaps so that unrelated appearances cannot bridge them.
            starts=np.r_[0,np.where(np.diff([v[0] for v in obs])>8)[0]+1,len(obs)]
            for a,b in zip(starts[:-1],starts[1:]):
                part=obs[a:b]
                if len(part)<5:
                    continue
                if profiles:
                    # A clipped side silhouette biases the estimated range as it
                    # exits. Validate against full observations before smoothing.
                    good=[v for v in part if data[cam][v[0]][v[1]]['box'][0]>2
                          and data[cam][v[0]][v[1]]['box'][2]<638]
                    if len(good)>=4:
                        lateral_center=np.median([v[2]@AX[1] for v in good])
                        part=[v for v in part if abs(v[2]@AX[1]-lateral_center)<2.8]
                    if len(part)<5:
                        continue
                sign=np.sign(np.median([v[3] for v in part]))
                if sign==0:
                    continue
                times=np.array([v[0] for v in part])
                world=np.array([v[2] for v in part])
                direction=AX[0]*sign
                # Suppress adjacent roadside objects with a fit inconsistent with
                # a road-parallel trajectory.
                lateral=world@AX[1]
                if np.percentile(lateral,90)-np.percentile(lateral,10)>4.0:
                    continue
                stamps=np.arange(times[0],times[-1]+1,2)
                xy=np.column_stack([np.interp(stamps,times,col) for col in world.T])
                xy=gaussian_filter1d(median_filter(xy,size=(3,1),mode='nearest'),1.5,axis=0,mode='nearest')
                lookup={s:k for s,k,_,_ in part}
                for s,p in zip(stamps,xy):
                    o,rot=POSES[s]
                    center=(p-o)@rot
                    ori=axes(direction@rot)
                    box=box_points(center,ori,*dims)
                    if ((box-EYE)@VIEW.T)[:,2].min()<1.5:
                        continue
                    uv=screen(box)
                    if uv[:,0].max()<0 or uv[:,0].min()>639 or uv[:,1].min()>359:
                        continue
                    by_seq[int(s)].append((cam,local_id,lookup.get(s),center,ori))
    # A road participant may be observed simultaneously by two cameras.
    selected={}
    for s in SEQUENCES:
        merged=[]
        for obj in by_seq[s]:
            if all(np.linalg.norm(obj[3]-other[3])>3.6 for other in merged):
                merged.append(obj)
        selected[int(s)]=merged
    return selected,known,by_seq
