"""Export timing-matched replay layers without duplicating the vehicle textures.

Input: unlinked automatic tracker packets and their synchronized mask cache.
The output contains poses and references to already observed bodies only.
"""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from hw4_fixed_calibration import RIG_PATH
from hw4_vehicle_motion import VehicleFilter, local_pose, smooth_history


VIEW = Path(__file__).resolve().parent / "tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view"
TARGET = VIEW / "fixed_calibration/joint_fit/vehicle_motion_data.js"


def js(path):
    return json.loads(path.read_text(encoding="utf8").split("=", 1)[1].strip().rstrip(";"))


def load_replay(view):
    db = json.loads(gzip.decompress(base64.b64decode(js(view/"recorded_vehicles.js"))))
    tl = js(view/"fixed_calibration/playback_30.js")
    if tl["sourceSeq"] != db["seq"] or len(db["frames"]) != len(db["seq"]):
        raise ValueError("replay timeline mismatch")
    if hashlib.sha256(RIG_PATH.read_bytes()).hexdigest() != db["rig_sha256"]:
        raise ValueError("incompatible camera calibration")
    digest = hashlib.sha256(json.dumps(db["frames"], separators=(",",":"),
                                       allow_nan=False).encode()).hexdigest()
    if digest != db["track_key"]:
        raise ValueError("incompatible automatic tracks")
    models = {cam:np.asarray(m) for cam,m in json.loads(RIG_PATH.read_text())["models"].items()}
    return db, tl, models


def forward_pass(db, tl, models, mask_file):
    times = []
    history = []
    tracker = VehicleFilter()
    with gzip.open(mask_file, "rt", encoding="utf8") as stream:
        header = json.loads(next(stream))
        for k, seq in enumerate(db["seq"]):
            index, observations = json.loads(next(stream))
            if index != seq:
                raise ValueError("mask timestamp mismatch")
            packet = dict(seq=seq, objects=db["frames"][k], image_tracks=db["image_tracks"][k])
            start = perf_counter()
            history.append(tracker.step(packet, tl["sourcePoses"][k], models, observations))
            times.append((perf_counter()-start)*1000.)
    return history, times, header


def pack_motion(history, tl, frequency=36.):
    indices = {seq:k for k,seq in enumerate(tl["sourceSeq"])}
    result = []
    for k, states in enumerate(history):
        pose = tl["poses"][k]
        frame = []
        for tid,s in states.items():
            if not s.show:
                continue
            capture = indices[s.observed_seq]
            dt = k/tl["fps"]-(s.seq-tl["sourceSeq"][0])/frequency
            if capture > k or not (-1e-6 <= dt < 1/frequency+1e-6):
                raise ValueError("non-causal playback clock")
            xy, yaw = s.at_time()
            # Both positions use the viewer's nominal ego transform. For
            # matching-camera views use exposure time. Chase uses display time.
            a = local_pose(xy, yaw, pose)
            b = local_pose(*s.at_time(max(0., dt)), pose)
            frame.append([tid, capture, *[round(float(v),6) for v in (*b,*a[:2],*s.x[2:])]])
        result.append(frame)
    return result



def old_extrapolation(poses, seq, j, dt, rate=36.):
    """Reference forecast only. The previous replay had no ego forecaster."""
    from hw4_vehicle_motion import angle, rot
    start=max(0,j-3)
    pose=np.asarray(poses[j])
    if start==j:
        return pose
    diff=pose-np.asarray(poses[start])
    span=(seq[j]-seq[start])/rate
    speed=np.linalg.norm(diff[:2])/span
    turn=angle(diff[2])*dt/span
    return pose+np.r_[rot(pose[2]+turn*.5)[:,1]*speed*dt,turn]


def check_forecasts(k, seq, poses, old, history, views, models, rate=36.):
    """Retrospective check at k, with only states at j used to predict.

    Six ticks of the 30 fps replay correspond to 7 or 8 actual exposures.
    This is diagnostic data only. Never pass target boxes to the filter.
    """
    from hw4_vehicle_motion import rot
    from hw4_frame_tracking import project, box_points
    if k<6:
        return []
    j=k-6
    dt=(seq[k]-seq[j])/rate
    if dt<=0. or dt>.5:
        return []
    first,ego,old_segments=history[j%7]
    current,_,segments=history[k%7]
    baseline=old_extrapolation(poses,seq,j,dt,rate)
    future=ego.pose(dt)
    def prediction(s,pose,cam):
        p=local_pose(*s.at_time(dt),pose)
        corners=box_points(p[:2],rot(p[2]).T,*s.observation.size)
        uv,z=project(models[cam],corners)
        if z.min()<=.3:
            return None
        return np.array([.5*(uv[:,0].min()+uv[:,0].max()),uv[:,1].max()])
    scores=[]
    for cam,items in views.items():
        for obs in items:
            i=obs['track_id']
            if i not in first or i not in current or i not in old[j]:
                continue
            if first[i].coast or current[i].coast or old[j][i].coast:
                continue
            if old_segments.get(i,0)!=segments.get(i,0):
                continue
            l,t,r,b=obs["box"]
            if min(l,640-r,416-b)<=3:
                continue
            center=np.array([.5*(l+r),b])
            left=prediction(old[j][i],baseline,cam)
            right=prediction(first[i],future,cam)
            if left is None or right is None:
                continue
            scores.append([i,cam,round(float(np.linalg.norm(left-center)),3),
                           round(float(np.linalg.norm(right-center)),3)])
    return scores


def dynamics_pass(db,tl,models,mask_file,telemetry_file,previous=None):
    """Same detections and associations, independently integrated ego motion."""
    from hw4_ego_dynamics import DynamicsFilter, EgoClock, relative_output
    track=DynamicsFilter()
    feed=EgoClock.recording(db["seq"],telemetry_file)
    ids={}
    estimates=[]
    sensors=[]
    timing=[]
    recent=[None]*7
    review=[]
    with gzip.open(mask_file,"rt",encoding="utf8") as stream:
        next(stream)
        for k,seq in enumerate(db["seq"]):
            index,observations=json.loads(next(stream))
            if index!=seq:
                raise ValueError("telemetry-mask timestamp mismatch")
            packet=dict(seq=seq,objects=db["frames"][k],image_tracks=db["image_tracks"][k])
            start=perf_counter()
            ego=feed.advance(seq)
            states=track.step(packet,ego,models,observations)
            timing.append((perf_counter()-start)*1000.)
            if previous is not None:
                recent[k%7]=(states,ego,dict(track.segments))
                review.append(check_forecasts(k,db['seq'],tl['sourcePoses'],previous,
                                              recent,packet['image_tracks'],models))
            dt=k/tl['fps']-(seq-db["seq"][0])/feed.observer.hz
            if not (-1e-6<=dt<1/feed.observer.hz+1e-6):
                raise ValueError("invalid sensor clock")
            ids[seq]=k
            frames=[]
            for i,state in states.items():
                if not state.show:
                    continue
                shown,cam,relative=relative_output(state,ego,max(0.,dt))
                # A distinct yaw is needed at display time and at exposure time.
                values=[*shown,*cam[:2],*state.x[2:],cam[2],*relative]
                frames.append([i,ids[state.observed_seq],
                               *[round(float(x),6) for x in values],track.segments.get(i,0)])
            estimates.append(frames)
            sensors.append([round(float(v),6) if np.isfinite(v) else None for v in
                            (ego.speed,np.degrees(ego.steer),np.degrees(ego.rate),ego.accel,ego.lateral)])
    print("Dynamics ms/frame p50, p95",np.round(np.percentile(timing,[50,95]),3),
          "temporal breaks",len(track.breaks))
    return dict(dynamics=estimates,egoSignals=sensors,forecastCheck=review,
                dynamicsMeta=dict(gain=feed.gain,prior=feed.used,breaks=track.breaks))


def export(db, tl, history, target, dynamics=None):
    start = perf_counter()
    smoothed = smooth_history(history)
    sec = perf_counter()-start
    output = dict(schema=1, source=db["track_key"], rig=db["rig_sha256"],
                  seq=tl["sourceSeq"], fps=tl["fps"],
                  poses=tl["poses"], sourcePoses=tl["sourcePoses"],
                  causal=pack_motion(history, tl), offline=pack_motion(smoothed, tl))
    if dynamics is not None:
        output.update(dynamics)
    raw = json.dumps(output, allow_nan=False, separators=(",",":"))
    tmp = target.with_suffix(".tmp")
    tmp.write_text("window.roadVehicleMotion="+raw+";", encoding="ascii")
    tmp.replace(target)
    print("RTS pass (s)",round(sec,3),"rows",
          {key:sum(map(len,output[key])) for key in ("causal","offline")})
    return smoothed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask_file",type=Path,help="gzip JSONL from the same detector run")
    parser.add_argument("--target",type=Path,default=TARGET)
    from hw4_ego_dynamics import DATA
    parser.add_argument("--telemetry",type=Path,default=DATA,
                        help="Frame-synchronized telemetry parquet. Omit file for legacy data.")
    args = parser.parse_args()
    record, clock, cameras = load_replay(VIEW)
    filtered, ms, metadata = forward_pass(record, clock, cameras, args.mask_file)
    print("Motion only, ms/frame p50, p95",np.round(np.percentile(ms,[50,95]),3))
    if args.telemetry.exists():
        dynamics = dynamics_pass(record, clock, cameras, args.mask_file, args.telemetry,filtered)
    elif args.telemetry != DATA:
        parser.error("telemetry file not found")
    else:
        print("Telemetry missing. Exporting legacy layers only.")
        dynamics = None
    export(record, clock, filtered, args.target, dynamics)
