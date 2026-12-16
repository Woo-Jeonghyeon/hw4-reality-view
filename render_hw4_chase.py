"""Fast approximate chase view for clip_00, shared sequence numbers 372..551."""
import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent / "tesla_hw4"
W, H = 960, 540
TILT = np.deg2rad(22)
F = 580.
# Hand-set proxy rig: x right, y forward, z up, in metres; yaw rightward.
# Last three values are approximate focal length, horizon and horizontal center
# at a 480 x 311 reference resolution. These are not factory calibration.
RIG = {
    "front": (0., 1.4, 1.45, 0, 312, 155, 240),
    "left_pillar": (-.9, 0., 1.24, -79, 185, 145, 240),
    "right_pillar": (.9, 0., 1.24, 79, 185, 145, 240),
    "left_repeater": (-.91, 1.05, .85, -137, 213, 145, 240),
    "right_repeater": (.91, 1.05, .85, 137, 213, 145, 240),
    "back": (0., -2.2, .92, 180, 160, 65, 240),
}
EYE_Y, EYE_Z = -8.5, 5.2


def ground_pixel(x, y):
    dy = y - EYE_Y
    depth = dy*np.cos(TILT) + EYE_Z*np.sin(TILT)
    down = -dy*np.sin(TILT) + EYE_Z*np.cos(TILT)
    return (round(W/2+F*x/depth), round(H/2+F*down/depth))


def maps():
    v, u = np.indices((H, W), dtype=np.float32)
    down = (v-H/2)/F
    dy = np.cos(TILT) - down*np.sin(TILT)
    dz = -np.sin(TILT) - down*np.cos(TILT)
    # A vertical far surface keeps skyline and lead vehicle upright.
    dist = np.minimum((18.-EYE_Y)/dy, EYE_Z/np.maximum(-dz, .001))
    x, y, z = (u-W/2)*dist/F, EYE_Y+dy*dist, EYE_Z+dz*dist
    result = {}
    for name,(px, py, pz, yaw, focal, horizon, cx) in RIG.items():
        a = np.deg2rad(yaw)
        dx, dy_cam = x-px, y-py
        depth = dx*np.sin(a) + dy_cam*np.cos(a)
        side = dx*np.cos(a) - dy_cam*np.sin(a)
        sx = cx+focal*side/np.maximum(depth,.01)
        sy = horizon+focal*(pz-z)/np.maximum(depth,.01)
        edge = np.minimum.reduce((sx, 479-sx, sy, 310-sy))
        weight = np.clip(edge/30,0,1)**2 * (depth>.1)
        weight *= 1/(1+(side/np.maximum(depth,.01))**2)
        if name == "front":
            weight *= 3.
        valid = np.nonzero(weight>.001)
        if not len(valid[0]):
            continue
        sl = (slice(valid[0].min(),valid[0].max()+1),slice(valid[1].min(),valid[1].max()+1))
        mx,my = cv2.convertMaps((2*sx[sl]).astype('f'),(2*sy[sl]).astype('f'),cv2.CV_16SC2)
        result[name] = sl,mx,my,weight[sl][...,None]
    return result, x, y, z


def road_history():
    with (ROOT/"chase_motion.csv").open() as f:
        rows=list(csv.DictReader(f))
    cap=cv2.VideoCapture(str(ROOT/"videos/clip_00/front.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(rows[0]["frame_index"]))
    poses, images = {}, {}
    pos=np.zeros(2)
    last=None
    for row in rows:
        seq=int(row["frame_seq_no"])
        yaw=np.deg2rad(float(row["heading_change_deg"]))
        forward=np.array([np.sin(yaw),np.cos(yaw)])
        if last is not None:
            pos+=forward*float(row["vehicle_speed_mps"])*(seq-last)/36
        poses[seq]=(pos.copy(),yaw)
        last=seq
        if not cap.grab():
            raise EOFError("front history")
        if seq%6==0:
            ok,frame=cap.retrieve()
            if not ok:
                raise EOFError("front history")
            images[seq]=cv2.resize(frame,(720,466))
    cap.release()
    return poses, images


def fill_road(acc, den, x, y, z, seq, poses, hist):
    # Prefer concurrent camera pixels; reuse earlier observations on nearby
    # ground only. Turning motion is integrated from shared-clock telemetry.
    yy,xx=np.nonzero((den[:,:,0]<.35)&(z<.01)&(y<10))
    if not len(yy):
        return
    p,a=poses[seq]
    gx=p[0]+np.cos(a)*x[yy,xx]+np.sin(a)*y[yy,xx]
    gy=p[1]-np.sin(a)*x[yy,xx]+np.cos(a)*y[yy,xx]
    for lag in (18,36,54,72):
        key=((seq-lag)//6)*6
        if key not in hist:
            continue
        p,a=poses[key]
        dx,dy=gx-p[0],gy-p[1]
        side=np.cos(a)*dx-np.sin(a)*dy
        depth=np.sin(a)*dx+np.cos(a)*dy-1.4
        u=240+312*side/np.maximum(depth,.01)
        v=155+312*1.45/np.maximum(depth,.01)
        weight=np.clip((.35-den[yy,xx,0])/.35,0,1)*np.clip((235-abs(u-240))/28,0,1)
        valid=(depth>0)&(v<305)&(weight>.001)
        iy,ix=yy[valid],xx[valid]
        w=weight[valid,None]
        acc[iy,ix]+=hist[key][(v[valid]*466/311).astype(int),(u[valid]*1.5).astype(int)]*w
        den[iy,ix]+=w


def main():
    lookup = {}
    with (ROOT/"chase_frame_map.csv").open() as f:
        for r in csv.DictReader(f):
            lookup[int(r["frame_seq_no"]),r["camera"]] = int(r["frame_index"])
    mapping, x, y, z = maps()
    poses, hist = road_history()
    caps = {k:cv2.VideoCapture(str(ROOT/"videos/clip_00"/(k+".mp4"))) for k in mapping}
    path = ROOT/"hw4_chase_5s.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),18,(W,H))
    if not out.isOpened():
        raise RuntimeError("Cannot open video encoder")
    pos = {k:-1 for k in mapping}
    ego = np.array([ground_pixel(x,y) for x,y in [
        (-.96,-1.8),(-.82,-2.35),(.82,-2.35),(.96,-1.8),(.96,1.65),(.7,2.35),(-.7,2.35),(-.96,1.65)]],np.int32)
    try:
        for seq in range(372,552,2):
            acc = np.zeros((H,W,3),np.float32)
            den = np.zeros((H,W,1),np.float32)
            for name,(sl,mx,my,weight) in mapping.items():
                target = lookup.get((seq,name))
                if target is None:
                    continue
                cap = caps[name]
                if pos[name]<0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,target)
                    pos[name]=target
                while pos[name]<target:
                    if not cap.grab():
                        raise EOFError(name)
                    pos[name]+=1
                ok,frame = cap.read()
                if not ok:
                    raise EOFError(name)
                pos[name]+=1
                frame=cv2.resize(frame,(960,622),interpolation=cv2.INTER_LINEAR)
                acc[sl] += cv2.remap(frame,mx,my,cv2.INTER_LINEAR)*weight
                den[sl] += weight
            fill_road(acc,den,x,y,z,seq,poses,hist)
            img = np.where(den>.001,acc/np.maximum(den,.001),[45,45,45]).astype('uint8')
            cv2.fillConvexPoly(img,ego,(63,60,58),cv2.LINE_AA)
            cv2.polylines(img,[ego],True,(191,198,201),2,cv2.LINE_AA)
            px,py=ground_pixel(0,0)
            cv2.putText(img,"EGO",(px-17,py+4),cv2.FONT_HERSHEY_SIMPLEX,.55,(223,228,230),1,cv2.LINE_AA)
            out.write(img)
            if seq==462:
                cv2.imwrite(str(ROOT/"hw4_chase_preview.jpg"),img)
    finally:
        out.release()
        for cap in caps.values():
            cap.release()


if __name__=="__main__":
    main()
