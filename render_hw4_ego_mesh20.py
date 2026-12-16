"""Composite the existing ego mesh into the continuous, calibrated chase view."""
import os
import subprocess
from pathlib import Path

import cv2
import duckdb
import moderngl
import numpy as np
from scipy.ndimage import gaussian_filter1d

from chase_car import Vehicle
from extend_hw4_straight_chase import OUTPUT as SOURCE, SEQUENCES
from pickup_track import project
from render_hw4_chase_ego_left42 import FFMPEG, H, SHIFT, W, footprint_mask, outlines
from render_hw4_road_pass import FRONT
from render_hw4_surface_locked import EYE, FOCAL, ROOT, VIEW, screen, screen_surface


def observed_road(wheels):
    # Pixels outside the mesh but inside the old diagnostic outline used to
    # be painted dark grey. Recover them from an earlier front observation.
    outline = footprint_mask(outlines()[1])
    # The source composite also has an unobserved strip behind the old bumper.
    # Extend the same road lookup to the frame edge under the rear wheels.
    rear_strip = np.array([[-.96,-2.35,0],[.96,-2.35,0],
                           [.96,-2.8,0],[-.96,-2.8,0]]) + [SHIFT,0,0]
    cv2.fillConvexPoly(outline,np.rint(screen(rear_strip)).astype('int32'),255,cv2.LINE_AA)
    distance = cv2.distanceTransform((outline == 0).astype('uint8'),cv2.DIST_L2,5)
    region = distance < 10
    y, x = np.where(region)
    local = screen_surface()[0][y, x, :2]
    feather = np.clip((10 - distance[y,x]) / 7,0,1)[:,None]
    rim = distance[y,x] > 5
    shadow = .48*np.exp(-((local[:,0]-SHIFT)/.96)**4 - (local[:,1]/2.35)**6)
    for hub in wheels.values():
        dx = local[:,0]-SHIFT-hub[0]
        dy = local[:,1]-hub[1]
        contact = .68*np.exp(-(dx/.18)**2-(dy/.34)**2)
        shadow += (1-shadow)*contact
    end = int(SEQUENCES[-1])
    query = """
        select t.frame_seq_no, t.vehicle_speed_mps, t.heading_change_deg, f.frame_index,
               t.linear_acceleration_mps2_x, t.linear_acceleration_mps2_y
        from read_parquet(?) t join read_parquet(?) f using (clip_id, frame_seq_no)
        where t.clip_id='clip_00' and f.camera='front' and t.frame_seq_no between 192 and ?
        order by t.frame_seq_no
    """
    rows = duckdb.connect().execute(query, [str(ROOT/'data/telemetry.parquet'),
                         str(ROOT/'data/camera_frames.parquet'), end]).fetchall()
    seq, speed, heading, indices, lateral_accel, rearward_accel = np.asarray(rows).T
    if not np.array_equal(seq, np.arange(192, end + 1)):
        raise ValueError("Front camera timestamps do not cover the render.")
    c, s = np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))
    rot = np.stack([c,s,-s,c], axis=1).reshape(-1,2,2)
    station = np.cumsum(speed / 36)
    yaw_rate = gaussian_filter1d(np.gradient(np.unwrap(np.deg2rad(heading)))*36,2)
    wheelbase = wheels['WheelFrontL'][1]-wheels['WheelRearL'][1]
    steer = np.arctan2(wheelbase*yaw_rate, np.maximum(speed,.1))
    # Illustrative sprung-body response about a low roll center, in rad/(m/s²).
    roll = np.clip(gaussian_filter1d(lateral_accel,5)*.012,-.065,.065)
    pitch = np.clip(-gaussian_filter1d(rearward_accel,5)*.009,-.04,.04)
    pos = np.cumsum(rot[:,:,1] * speed[:,None] / 36, axis=0)
    cap = cv2.VideoCapture(str(ROOT/'videos/clip_00/front.mp4'))
    last = -1
    try:
        for key in SEQUENCES:
            i = int(key - seq[0])
            j = int(np.searchsorted(station, station[i] - 12.0))
            index = int(indices[j])
            if index != last:
                if last < 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                else:
                    for _ in range(last + 1, index):
                        if not cap.grab():
                            raise EOFError(index)
                ok, front = cap.read()
                if not ok:
                    raise EOFError(index)
                front = cv2.resize(front, (640,416), interpolation=cv2.INTER_AREA)
                last = index
            xy = (local @ rot[i].T + pos[i] - pos[j]) @ rot[j]
            uv, depth = project(FRONT, np.column_stack([xy,np.zeros(len(xy))]))
            if not np.all((depth > 0) & (uv[:,0] >= 1) & (uv[:,0] < 639)
                          & (uv[:,1] >= 1) & (uv[:,1] < 415)):
                raise ValueError(f"Missing front road coverage at exposure {key}")
            colors = cv2.remap(front, uv.astype('f').reshape(-1,1,2), None, cv2.INTER_LINEAR)
            motion = (station[i]-station[int(SEQUENCES[0]-seq[0])],steer[i],roll[i],pitch[i])
            yield y, x, colors[:,0], feather, rim, shadow[:,None], motion, speed[i]
    finally:
        cap.release()


def run(output=ROOT/'hw4_chase_ego_wheel_fixed_20s.mp4', build_car=None, overlay=None,
        car_credit='Car Concept: Eric Chadwick, Darmstadt Graphics Group GmbH (2024), CC BY 4.0.',
        output_size=(W,H), overlay_with_ego_mask=False):
    temp = output.with_suffix('.partial.mp4')
    cap = cv2.VideoCapture(str(SOURCE))
    ctx = moderngl.create_standalone_context()
    size = (2*W, 2*H)
    fb = ctx.simple_framebuffer(size, components=4)
    car = (build_car(ctx) if build_car else
           Vehicle(ctx, ROOT/'models/CarConcept.glb',neutral_steering=True))
    eye = EYE - [SHIFT,0,0]
    cmd = [FFMPEG,'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{output_size[0]}x{output_size[1]}',
           '-r','18','-i','-','-an','-c:v','libx264','-profile:v','baseline','-pix_fmt','yuv420p',
           '-crf','16','-movflags','+faststart','-metadata',
           f'comment=Footage: cfahlgren1/tesla-fsd-drive-5min (CC BY 4.0). {car_credit} Modified shading and chase view.',
           str(temp)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            try:
                for seq, (y,x,road,feather,rim,shadow,motion,speed) in zip(
                        SEQUENCES, observed_road(car.wheels), strict=True):
                    ok, frame = cap.read()
                    if not ok:
                        raise EOFError(SOURCE)
                    car.environment(frame[:H//2])
                    fb.use()
                    samples=[]
                    for dt in (-1/180,0,1/180):
                        fb.clear(0,0,0,0,depth=1)
                        car.draw(VIEW.astype('f'), eye, FOCAL * 1152 / W,
                                 motion[0]+speed*dt,*motion[1:])
                        raw = np.frombuffer(fb.read(components=4,alignment=1), np.uint8)
                        samples.append(cv2.resize(raw.reshape(size[1],size[0],4)[::-1],(W,H),
                                                  interpolation=cv2.INTER_AREA))
                    rgba = np.mean(samples,axis=0,dtype=np.float32)
                    delta = np.median(frame[y[rim],x[rim]].astype('f')-road[rim],axis=0)
                    matched = np.clip(road + delta,0,255) * (1 - shadow)
                    frame[y,x] = np.rint(frame[y,x]*(1-feather) + matched*feather)
                    alpha = rgba[:,:,3:] / 255
                    composite = np.clip(frame*(1-alpha) + rgba[:,:,2::-1],0,255)
                    frame = np.rint(composite).astype('uint8')
                    if overlay:
                        frame = overlay(seq, frame, alpha[:,:,0]) if overlay_with_ego_mask else overlay(seq,frame)
                    if frame.shape!=(output_size[1],output_size[0],3):
                        raise ValueError(f'Unexpected output shape at {seq}: {frame.shape}')
                    enc.stdin.write(frame.tobytes())
                if cap.grab():
                    raise ValueError("Unexpected extra source frame")
            finally:
                enc.stdin.close()
            if enc.wait():
                raise RuntimeError("Video encoding failed")
        os.replace(temp, output)
    finally:
        cap.release()
        ctx.release()
        if temp.exists():
            Path(temp).unlink()


if __name__ == '__main__':
    run()
