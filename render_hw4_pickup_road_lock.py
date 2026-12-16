"""Place the pickup in the existing chase road coordinates through exposure 416."""
import csv
import json
from contextlib import ExitStack

import cv2
import numpy as np
from scipy.optimize import least_squares

from hw4_vehicle_tracks20 import axes, box_points
from pickup_contacts import CONTACTS, FRAMES
from refit_hw4_public import ground
from render_hw4_vehicle_review20 import (
    CAMERAS, DEST, EYE, PICKUP, POSES, ROOT, SEQUENCES, SIDE, VIEW,
    PickupRenderer, RoadPlate, door_observation, door_texture, pickup_track,
    readers, rear_projection, road, screen, source_mask, truck_mask, truck_model, writer,
)


ANCHOR = 416
HELD_OUT = (414, 418)
# Midpoint of the two sides of the mesh tire tread, and its lowest vertex.
TREAD_X = -(.77 + 1.008) / 2
TREAD_Z = .414 - .407
OUTPUT = DEST / 'hw4_chase_road_locked_20s.mp4'


def road_contacts():
    pillar = np.array(json.loads((ROOT/'road_pass/side_road_projection.json').read_text())
                      ['left_pillar']['model'])
    alignment = json.loads((road.DST/'left_yellow_alignment.json').read_text())
    def repeater_uv(xy):
        point = np.r_[xy,0.].reshape(1,1,3)
        return rear_projection('left_repeater',point,550,alignment,None)[0].ravel()
    points = {}
    for seq in FRAMES:
        front_uv = CONTACTS['left_repeater'][seq][0]
        rear_uv = CONTACTS['left_pillar'][seq][1]
        front = least_squares(lambda xy: repeater_uv(xy)-front_uv,
                              ground(CAMERAS['left_repeater'],front_uv)).x
        if np.linalg.norm(repeater_uv(front)-front_uv) > .01:
            raise ValueError(f'Repeater road projection failed at {seq}')
        points[seq] = np.vstack((front,ground(pillar,rear_uv)))
    return points


def pixels(xy, z=0.):
    return screen(np.column_stack((xy,np.full(len(xy),z))))


def treads(center, orientation, wheelbase):
    return np.array([[TREAD_X,wheelbase/2],[TREAD_X,-wheelbase/2]]) @ orientation + center


def rotation(degrees):
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])


class RoadTrack:
    def __init__(self, targets):
        front,rear = targets[ANCHOR]
        self.wheelbase = np.linalg.norm(front-rear)
        orient = axes((front-rear)/self.wheelbase)
        target_center = (front+rear)/2 - TREAD_X*orient[0]
        center,old_axes,_ = pickup_track(ANCHOR)
        origin,self.anchor_rot = POSES[ANCHOR]
        self.old_origin = center@self.anchor_rot.T + origin
        self.new_origin = target_center@self.anchor_rot.T + origin
        self.turn = self.anchor_rot @ old_axes.T @ orient @ self.anchor_rot.T

        def residual(motion):
            values = []
            for seq in FRAMES:
                if seq in HELD_OUT or seq == ANCHOR:
                    continue
                center,orient = self.pose(seq,motion)
                difference = pixels(treads(center,orient,self.wheelbase))-pixels(targets[seq])
                values.extend(difference.ravel()/(1+((seq-ANCHOR)/8)**2))
            return np.r_[values,motion[2]/2]
        # One velocity correction and one bounded yaw rate for the entire handoff.
        self.motion = least_squares(residual,np.zeros(3),bounds=([-4,-4,-20],[4,4,20])).x

    def pose(self,seq,motion=None):
        if motion is None:
            motion = self.motion
        center,orient,_ = pickup_track(seq)
        origin,rot = POSES[seq]
        world = center@rot.T + origin
        dt = (seq-ANCHOR)/36
        # Continue the fitted velocity at the two ends, gradually bringing the
        # correction to rest where wheel contact annotations run out.
        edge = np.clip(seq,FRAMES[0],FRAMES[-1])
        if seq != edge:
            dt = (edge-ANCHOR)/36 + .18*np.tanh((seq-edge)/(36*.18))
        new_world = (world-self.old_origin)@self.turn+self.new_origin
        new_world += motion[:2]*dt @ self.anchor_rot.T
        w = np.clip(min((seq-372)/(FRAMES[0]-372),(474-seq)/(474-FRAMES[-1])),0,1)
        w = w**3*(10+w*(-15+6*w))
        angle = np.rad2deg(np.arctan2(self.turn[1,0],self.turn[0,0]))+motion[2]*dt
        return center + w*(new_world-world)@rot, orient@rotation(w*angle)


def compare_tiles(before,after,seq,target,old,new):
    rows = []
    for name,frame,contacts in [('Previous',before,old),('Road aligned',after,new)]:
        tile = frame.copy()
        for ref,mesh in zip(pixels(target),contacts):
            a,b = np.rint([ref,mesh]).astype('int32')
            cv2.line(tile,a,b,(245,240,233),1,cv2.LINE_AA)
            cv2.circle(tile,a,5,(55,213,253),1,cv2.LINE_AA)
            cv2.drawMarker(tile,b,(224,252,87),cv2.MARKER_CROSS,9,1,cv2.LINE_AA)
        crop = cv2.resize(tile[150:360,:290],(435,315))
        header = np.full((30,435,3),28,'uint8')
        cv2.putText(header,f'{name}    {(seq-372)/36:.2f} s    #{seq}',(10,21),0,
                    .53,(237,239,236),1,cv2.LINE_AA)
        rows.append(np.vstack((header,crop)))
    return np.hstack(rows)


def render(track=None, output=OUTPUT):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(17)
    targets = road_contacts()
    road_fit = track is None
    if road_fit:
        track = RoadTrack(targets)
    params = PICKUP.copy()
    params[6] = track.wheelbase
    mesh = PickupRenderer(params)
    plate = RoadPlate()
    with (DEST/'tracks.csv').open() as f:
        budget = {int(r['seq']):r for r in csv.DictReader(f) if r['vehicle']=='budget'}
    temp = output.with_suffix('.partial.mp4')
    checks = []
    stills = []
    world_centers = []
    headings = []
    with ExitStack() as stack:
        streams = readers()
        for r in streams.values(): stack.callback(r.cap.release)
        base = cv2.VideoCapture(str(ROOT/'hw4_chase_ego_wheel_fixed_20s.mp4'))
        old = cv2.VideoCapture(str(DEST/'hw4_chase_vehicles_20s.mp4'))
        for cap in (base,old): stack.callback(cap.release)
        enc = stack.enter_context(writer(temp,'640x360'))
        stack.callback(enc.stdin.close)
        for seq in SEQUENCES:
            ok,previous = old.read()
            if not ok: raise EOFError(seq)
            if seq > 474:
                enc.stdin.write(previous.tobytes())
                continue
            ok,chase = base.read()
            if not ok: raise EOFError(seq)
            images = {cam:r.read(seq) for cam,r in streams.items()}
            obs,_ = door_observation(images['front'],seq)
            if seq == SEQUENCES[0]:
                texture = door_texture(images['front'],obs)
            row = budget[seq]
            yaw = np.deg2rad(float(row['yaw_right_deg']))
            truck_axes = axes(np.array([np.sin(yaw),np.cos(yaw)]))
            truck_xy = np.array([float(row['rig_right_m']),float(row['rig_forward_m'])])
            truck = truck_xy,truck_axes,box_points(truck_xy,truck_axes,2.48,7.4,3.2)
            masks = {cam:source_mask(cam,int(seq)) for cam in SIDE}
            masks['front'] = truck_mask(images['front'],truck[2],obs)
            plate.recover(chase,seq,images,{c:cv2.dilate(m,np.ones((9,9),np.uint8))
                                             for c,m in masks.items()})
            truck_model(chase,truck,texture)
            center,orient = track.pose(seq)
            origin,rot = POSES[seq]
            world_centers.append(center@rot.T+origin)
            headings.append(np.arctan2(*(orient[1]@rot.T)))
            rgba = mesh.draw(np.r_[center,-TREAD_Z],orient,EYE,VIEW,int(seq))
            rgba = cv2.resize(rgba,(640,360),interpolation=cv2.INTER_AREA)
            frame = np.clip(chase*(1-rgba[:,:,3:]/255.)+rgba[:,:,2::-1],0,255).astype('uint8')
            enc.stdin.write(frame.tobytes())
            if road_fit and seq in targets:
                predicted = pixels(treads(center,orient,track.wheelbase))
                old_xy,old_axes,_ = pickup_track(seq)
                old_uv = pixels(treads(old_xy,old_axes,PICKUP[6]),TREAD_Z)
                measured = pixels(targets[seq])
                checks.append(dict(seq=int(seq),road_uv=measured.tolist(),mesh_uv=predicted.tolist(),
                                   previous_px=np.linalg.norm(old_uv-measured,axis=1).tolist(),
                                   aligned_px=np.linalg.norm(predicted-measured,axis=1).tolist()))
                if seq in (*HELD_OUT,ANCHOR):
                    stills.append(compare_tiles(previous,frame,seq,targets[seq],old_uv,predicted))
            if seq in (372,416,474): print('exposure',seq,flush=True)
        if old.grab(): raise ValueError('Long source sequence')
    if enc.returncode: raise RuntimeError('Video encoding failed')
    temp.replace(output)
    if not road_fit:
        return
    if not cv2.imwrite(str(DEST/'road_lock_416_comparison.jpg'),np.vstack(stills)):
        raise OSError('Comparison image write failed')
    metrics = dict(wheelbase_m=track.wheelbase,contacts=checks,
                   max_heading_step_deg=float(np.max(np.abs(np.diff(np.rad2deg(np.unwrap(headings)))))),
                   max_position_step_m=float(np.max(np.linalg.norm(np.diff(world_centers,axis=0),axis=1))))
    (DEST/'road_lock_416_checks.json').write_text(json.dumps(metrics,indent=2))


if __name__=='__main__': render()
