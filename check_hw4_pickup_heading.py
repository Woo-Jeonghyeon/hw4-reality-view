"""Compare the pickup heading in the original cameras with the chase road mapping."""
import json

import cv2
import numpy as np
from scipy.optimize import least_squares

from hw4_vehicle_tracks20 import OBJECT_CAM, axes
from pickup_contacts import CONTACTS, FRAMES
from pickup_track import project
from refit_hw4_public import ground
from render_hw4_pickup_road_lock import (
    DEST, PICKUP, POSES, ROOT, SIDE, TREAD_X, RoadTrack, pickup_track, writer,
    pixels, render, road_contacts, treads,
)


HELD_OUT = (416,426)


def bearing(vector):
    return float(np.rad2deg(np.arctan2(*vector)))


def source_image(cam,seq):
    image=cv2.imread(str(ROOT/'side_reconstruction/observations'/cam/f'{seq}.jpg'))
    if image is None: raise FileNotFoundError((cam,seq))
    return cv2.resize(image,(640,416),interpolation=cv2.INTER_AREA)


def board_direction(cam):
    # Visible underside of the side step, between the wheel arches at exposure 416.
    x0,y0,x1,y1 = (60,315,240,300) if cam==SIDE[0] else (480,262,615,273)
    gray=cv2.cvtColor(source_image(cam,416),cv2.COLOR_BGR2GRAY).astype(float)
    gray=cv2.GaussianBlur(gray,(3,3),.65)
    x=np.arange(x0,x1+1,2)
    y=np.rint(np.interp(x,[x0,x1],[y0,y1])).astype(int)[:,None]+np.arange(-5,6)
    contrast=gray[y+2,x[:,None]]-gray[y-2,x[:,None]]
    peak=contrast.argmax(axis=1)
    keep=contrast.max(axis=1)>12
    uv=np.column_stack((x,y[np.arange(len(x)),peak]))[keep]
    # For a horizontal edge its azimuth is independent of the assumed plane height.
    xy=ground(OBJECT_CAM[cam],uv)
    for _ in range(3):
        mean=xy.mean(axis=0)
        _,_,v=np.linalg.svd(xy-mean,full_matrices=False)
        err=np.abs((xy-mean)@v[1])
        keep=err<max(.011,2.8*np.median(err))
        xy,uv=xy[keep],uv[keep]
    if len(xy)<20: raise ValueError(f'Insufficient side-step edge in {cam}')
    _,_,v=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)
    direction=v[0]*np.sign((xy[0]-xy[-1])@v[0])
    return bearing(direction@POSES[416][1].T),uv


class SourceHeadingTrack:
    def __init__(self):
        self.wheelbase=float(PICKUP[6])
        self.wheel_bearings={}
        per_camera=[]
        for cam in SIDE:
            values={}
            for seq,pair in CONTACTS[cam].items():
                if not all(pair): continue
                front,rear=ground(OBJECT_CAM[cam],np.array(pair))
                values[seq]=bearing((front-rear)@POSES[seq][1].T)
            self.wheel_bearings[cam]=values
            per_camera.append(np.median([v for s,v in values.items() if s not in HELD_OUT]))
        self.heading=float(np.mean(per_camera))
        yaw=np.deg2rad(self.heading)
        self.world_axes=axes(np.array([np.sin(yaw),np.cos(yaw)]))

        # Fit only translation and its first two time derivatives, with yaw and dimensions frozen.
        samples=[]
        for seq in FRAMES:
            if seq in HELD_OUT: continue
            org,r=POSES[seq]
            for cam in SIDE:
                for axle,uv in zip((1,-1),CONTACTS[cam][seq]):
                    if uv is None: continue
                    off=np.array([TREAD_X,axle*self.wheelbase/2])@self.world_axes
                    source_xy=ground(OBJECT_CAM[cam],uv)@r.T+org
                    samples.append((seq,cam,np.array(uv),off,source_xy))
        def residual(p):
            terms=[]
            for seq,cam,uv,off,xy in samples:
                org,r=POSES[seq]
                point=self.world_center(seq,p)+off
                projected=project(OBJECT_CAM[cam],np.r_[(point-org)@r,0])[0]
                terms.extend(((projected-uv)/4,(point-xy)/.06))
            terms.append(p[4:]/3)
            return np.concatenate(terms)
        self.params=least_squares(residual,np.r_[samples[0][4]-samples[0][3],0,0,0,0],
                                  loss='soft_l1',f_scale=1.5).x

    @staticmethod
    def world_center(seq,p):
        t=(seq-416)/36
        return p[:2]+p[2:4]*t+.5*p[4:]*t*t

    def pose(self,seq):
        org,r=POSES[seq]
        center=(self.world_center(seq,self.params)-org)@r
        if seq<FRAMES[0] or seq>FRAMES[-1]:
            w=np.clip(min((seq-372)/(FRAMES[0]-372),(474-seq)/(474-FRAMES[-1])),0,1)
            old=pickup_track(seq)[0]
            center=old+w**3*(10+w*(-15+6*w))*(center-old)
        return center,self.world_axes@r


def check(track):
    targets=road_contacts()
    former=RoadTrack(targets)
    board={cam:board_direction(cam) for cam in SIDE}
    checks=[]
    for seq in FRAMES:
        org,r=POSES[seq]
        center,orientation=track.pose(seq)
        tread=treads(center,orientation,track.wheelbase)
        road_xy=targets[seq]
        # Even the best planar translation leaves half the axle-vector mismatch at each wheel.
        floor=.5*np.linalg.norm((road_xy[0]-road_xy[1])-(tread[0]-tread[1]))
        errors={}
        for cam in SIDE:
            pred=project(OBJECT_CAM[cam],np.column_stack((tread,np.zeros(2))))[0]
            errors[cam]=[None if uv is None else float(np.linalg.norm(uv-pt))
                         for uv,pt in zip(CONTACTS[cam][seq],pred)]
        front,rear,predicted_rear=pinned_front_test(track,seq)
        checks.append(dict(seq=seq,time_s=(seq-372)/36,source_errors_px=errors,
            road_errors_px=np.linalg.norm(pixels(tread)-pixels(road_xy),axis=1).tolist(),
            road_errors_m=np.linalg.norm(tread-road_xy,axis=1).tolist(),
            smallest_possible_max_error_m=float(floor),heading_ego_deg=bearing(orientation[1]),
            previous_heading_ego_deg=bearing(former.pose(seq)[1][1]),
            observed_minus_front_pinned_rear_m=(rear-predicted_rear).tolist(),
            observed_axle_minus_locked_deg=bearing((front-rear)@r.T)-track.heading))
    result=dict(wheel_world_deg=track.wheel_bearings,world_heading_deg=track.heading,
                side_step_world_deg={c:v[0] for c,v in board.items()},
                wheelbase_m=track.wheelbase,held_out=list(HELD_OUT),frames=checks)
    (DEST/'source_heading_checks.json').write_text(json.dumps(result,indent=2))
    return result


def pinned_front_test(track,seq):
    front=ground(OBJECT_CAM['left_repeater'],CONTACTS['left_repeater'][seq][0])
    rear=ground(OBJECT_CAM['left_pillar'],CONTACTS['left_pillar'][seq][1])
    predicted_rear=front-track.wheelbase*(track.world_axes@POSES[seq][1])[1]
    return front,rear,predicted_rear


def source_review(track,result):
    """Play every observed exposure at quarter speed, including offscreen contacts in plan view."""
    amber=(56,211,255)
    cyan=(229,234,65)
    def label(image,message,xy,color=(237,240,240),size=.50):
        cv2.putText(image,message,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    targets=road_contacts()
    old_track=RoadTrack(targets)
    cap=cv2.VideoCapture(str(DEST/'hw4_chase_source_heading_20s.mp4'))
    cap.set(cv2.CAP_PROP_POS_FRAMES,(FRAMES[0]-372)//2)
    output=DEST/'pickup_source_heading_review.mp4'
    temporary=output.with_suffix('.partial.mp4')
    try:
        with writer(temporary,'960x740') as enc:
            try:
                for seq,record in zip(FRAMES,result['frames']):
                    ok,chase=cap.read()
                    if not ok: raise EOFError(seq)
                    panel=np.full((740,960,3),(31,33,34),'uint8')
                    center,orient=track.pose(seq)
                    xy=treads(center,orient,track.wheelbase)
                    xyz=np.column_stack((xy,np.zeros(2)))
                    for k,cam in enumerate(SIDE):
                        raw=source_image(cam,seq)
                        pair=CONTACTS[cam][seq]
                        if all(pair): cv2.arrowedLine(raw,pair[1],pair[0],amber,2,cv2.LINE_AA,tipLength=.045)
                        predicted=project(OBJECT_CAM[cam],xyz)[0]
                        for uv,ref in zip(predicted,pair):
                            if ref is None: continue
                            cv2.circle(raw,ref,6,amber,2,cv2.LINE_AA)
                            cv2.drawMarker(raw,np.rint(uv).astype(int),cyan,cv2.MARKER_CROSS,11,2,cv2.LINE_AA)
                        if seq==416:
                            _,edge=board_direction(cam)
                            cv2.polylines(raw,[edge.astype('int32')],False,(112,244,136),2,cv2.LINE_AA)
                        if cam=='left_pillar':
                            pinned=pinned_front_test(track,seq)[2]
                            pin_uv=project(OBJECT_CAM[cam],np.r_[pinned,0])[0]
                            cv2.drawMarker(raw,np.rint(pin_uv).astype(int),(255,255,255),
                                           cv2.MARKER_DIAMOND,14,1,cv2.LINE_AA)
                        panel[33:345,480*k:480*(k+1)]=cv2.resize(raw,(480,312),interpolation=cv2.INTER_AREA)
                        label(panel,cam.upper().replace('_',' '),(12+480*k,23))
                    label(panel,'Diamond: rear from fixed front',(178,23),size=.43)
                    label(panel,'O marked    + mesh',(769,23),size=.43)
                    label(panel,f'CHASE   /   {(seq-372)/36:.2f} s    #{seq}    0.25x',(12,371))
                    label(panel,'GROUND CONTACTS   /   EGO FRAME',(647,371))
                    panel[380:740,:640]=chase
                    plan=panel[380:740,640:]
                    def px(local):
                        return np.rint([270.,100.]+np.asarray(local)*[34.,-34.]).astype('int32')
                    for m in range(-8,2):
                        a,b=px([m,3]),px([m,-8])
                        cv2.line(plan,a,b,(56,57,58),1)
                    for m in range(-8,4):
                        a,b=px([-8,m]),px([2,m])
                        cv2.line(plan,a,b,(56,57,58),1)
                    ego=np.array([[-.96,2.35],[.96,2.35],[.96,-2.35],[-.96,-2.35]])+[-.42,0]
                    cv2.fillConvexPoly(plan,px(ego),(102,107,109))
                    label(plan,'EGO',tuple(px([-.9,0])),size=.4)
                    old_orientation=old_track.pose(seq)[1][1]
                    cv2.arrowedLine(plan,px(center),px(center+2.8*old_orientation),
                                    (192,117,231),2,cv2.LINE_AA,tipLength=.14)
                    cv2.arrowedLine(plan,px(center),px(center+2.8*orient[1]),
                                    cyan,2,cv2.LINE_AA,tipLength=.14)
                    for actual,wheel in zip(targets[seq],xy):
                        a,b=px(actual),px(wheel)
                        cv2.line(plan,a,b,(198,201,199),1)
                        cv2.circle(plan,a,6,amber,2,cv2.LINE_AA)
                        cv2.drawMarker(plan,b,cyan,cv2.MARKER_CROSS,11,2)
                    dx=record['observed_minus_front_pinned_rear_m'][0]*100
                    side='left' if dx<0 else 'right'
                    label(plan,f'Fixed front: rear {abs(dx):.0f} cm {side}',(10,282),size=.45)
                    label(plan,'Source heading',(10,307),cyan,.45)
                    label(plan,'Previous heading',(157,307),(192,117,231),.45)
                    err=record['road_errors_m']
                    label(plan,f'Front {err[0]:.2f} m     Rear {err[1]:.2f} m',(10,338))
                    for _ in range(4): enc.stdin.write(panel.tobytes())
            finally:
                enc.stdin.close()
        if enc.returncode: raise RuntimeError('Heading review encoding failed')
        temporary.replace(output)
    finally:
        cap.release()


if __name__=='__main__':
    track=SourceHeadingTrack()
    result=check(track)
    render(track,DEST/'hw4_chase_source_heading_20s.mp4')
    source_review(track,result)
