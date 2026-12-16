"""Run the original six-camera road pipeline continuously for 20 seconds.

Each stage has the same exposure sequence. Only the frame interval, available
source recordings, and the length of the world-coordinate search grid grow.
The 5 s camera and repeater alignment reference frames stay fixed.
"""
import csv
from functools import lru_cache, partial
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

import calibrate_hw4_road as calibration
import check_hw4_road_pixels as road
import render_hw4_full_overlap as cameras
import render_hw4_road_history as atlas
import render_hw4_registered_history as registration
import refine_hw4_history_seams as seams
import render_hw4_surface_locked as surface
import render_hw4_chase_ego_left42 as ego
import render_hw4_yellow_plan as stripe
import render_hw4_chase_yellow_join as join
import render_hw4_straight_paint as paint
from validate_hw4_next20_yellow import read_metadata

ROOT=paint.ROOT
OUTPUT=ROOT/'hw4_chase_continuous_20s.mp4'
SEQUENCES=np.arange(372,1092,2)
ORIGINAL_END=550

def stage_file(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest)

def prepare(tmp):
    calibration.LAST=int(SEQUENCES[-1])
    telemetry,mapping=calibration.read_inputs()
    rows={int(s):(v,h) for s,v,h in zip(telemetry['frame_seq_no'],telemetry['vehicle_speed_mps'],telemetry['heading_change_deg'])}
    with (ROOT/'chase_motion.csv').open() as old,(tmp/'chase_motion.csv').open('w',newline='') as new:
        reader=csv.DictReader(old)
        writer=csv.DictWriter(new,reader.fieldnames)
        writer.writeheader()
        for row in reader:writer.writerow(row)
        for seq in range(552,calibration.LAST+1):
            v,h=rows[seq]
            writer.writerow({'frame_seq_no':seq,'vehicle_speed_mps':v,'heading_change_deg':h})
    for path in ['road_pass/side_road_projection.json','road_pixel_check/measurements.json',
                 'road_pixel_check/left_yellow_alignment.json','road_pixel_check/right_repeater_alignment.json']:
        stage_file(ROOT/path,tmp/path)
    for cam in (*cameras.CAMS,*cameras.EXTRA):
        recording=Path('videos/clip_00')/(cam+'.mp4')
        stage_file(ROOT/recording,tmp/recording)
        rel=Path('pickup/back') if cam=='back' else Path('side_reconstruction/observations')/cam
        for seq in SEQUENCES[SEQUENCES<=ORIGINAL_END]:
            stage_file(ROOT/rel/f'{seq}.jpg',tmp/rel/f'{seq}.jpg')
        source={s:i for c,i,s in mapping if c==cam}
        cap=cv2.VideoCapture(str(ROOT/recording))
        try:
            next_frame=source[552]
            cap.set(cv2.CAP_PROP_POS_FRAMES,next_frame)
            for seq in SEQUENCES[SEQUENCES>ORIGINAL_END]:
                idx=source[int(seq)]
                while next_frame<idx:
                    if not cap.grab():raise EOFError((cam,seq))
                    next_frame+=1
                ok,image=cap.read()
                if not ok:raise EOFError((cam,seq))
                next_frame+=1
                size=(800,520) if cam=='back' else (1448,938)
                image=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(tmp/rel/f'{seq}.jpg'),image,[cv2.IMWRITE_JPEG_QUALITY,94]):
                    raise OSError((cam,seq))
        finally:
            cap.release()

def configure(tmp):
    # All legacy stages run in this dedicated process. Keep the original
    # calibrated rig references in cameras.SEQS and the original chase camera.
    poses,_,_=read_metadata()
    assert np.allclose(poses[550][0],road.POSES[550][0])
    road.POSES.update({int(s):poses[int(s)] for s in SEQUENCES if s>550})
    road.PHOTO=tmp/'side_reconstruction/observations'
    road.DST=tmp/'road_pixel_check'
    for stage in [cameras,registration,seams,surface]:stage.ROOT=tmp
    for stage in [registration,atlas,seams,surface,ego,join,paint]:
        stage.SEQS=SEQUENCES
    live=partial(cameras.live_frames,sequences=SEQUENCES)
    for stage in [registration,seams,surface,ego]:stage.live_frames=live
    inputs=lru_cache(maxsize=1)(registration.history_inputs)
    for stage in [registration,seams,surface,ego,paint]:stage.history_inputs=inputs
    surface.DEST=tmp/surface.DEST.name
    ego.DEST=surface.DEST
    ego.OUTPUT=tmp/ego.OUTPUT.name
    join.BASE=ego.OUTPUT
    join.OUTPUT=tmp/join.OUTPUT.name
    paint.PREVIOUS=join.OUTPUT
    paint.OUTPUT=tmp/paint.OUTPUT.name
    join.DST=paint.DST=road.DST
    # Extend the station index while preserving the spacing and lateral model.
    end=max(road.POSES[int(s)][0]@stripe.AX[0] for s in SEQUENCES)+32
    stripe.STATIONS=join.STATIONS=np.arange(17.,max(81,end)+.01,.1)
    stripe.S,stripe.L=np.meshgrid(stripe.STATIONS,stripe.YL+stripe.OFFSETS,indexing='ij')
    stripe.WORLD=np.stack((stripe.S,stripe.L),axis=-1)@stripe.AX

def retain_observed_join(source, dest):
    """Reproject a recently validated paint patch when its current fit drops out."""
    from collections import deque
    points,ground=paint.screen_surface()
    shield=cv2.dilate(paint.footprint_mask(paint.outlines()[1]),np.ones((7,7),np.uint8))>0
    cap=cv2.VideoCapture(str(source))
    cmd=[paint.FFMPEG,'-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','640x360','-r','18','-i','-',
         '-an','-c:v','libx264','-profile:v','baseline','-level','3.0','-pix_fmt','yuv420p','-crf','16',
         '-movflags','+faststart',str(dest)]
    enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    history=deque()
    counts=[]
    try:
        for seq in SEQUENCES:
            ok,im=cap.read()
            if not ok:raise EOFError(seq)
            patch=join.patch_frame(int(seq),im,points,ground,shield)
            known=patch[1] if patch is not None else np.zeros_like(ground)
            # Always sample the original measured patch, never a carried pixel.
            raw=im.copy()
            while history and seq-history[0][0]>24:history.popleft()
            use=(~known)&ground&~shield
            coverage=np.zeros_like(ground,dtype=np.float32)
            for key,old,mask in reversed(history):
                sampling=surface.transport(points,key,seq)
                seen=cv2.remap(mask,sampling,None,cv2.INTER_LINEAR)
                age=np.clip((26-(seq-key))/10,0,1)
                weight=seen*age*use*(1-coverage)
                if weight.max()<.01:continue
                col=cv2.remap(old,sampling,None,cv2.INTER_LINEAR)
                im=np.rint(im*(1-weight[:,:,None])+col*weight[:,:,None]).astype(np.uint8)
                coverage+=weight
            if known.any():
                # Taper only the boundary of the observed support in its own frame.
                mask=np.clip(cv2.distanceTransform(known.astype('uint8'),cv2.DIST_L2,5)/4,0,1)
                history.append((seq,raw,mask))
            counts.append(int((coverage>.5).sum()))
            enc.stdin.write(im.tobytes())
    finally:
        cap.release();enc.stdin.close()
        if enc.wait():raise RuntimeError('final encoding failed')
    print('carried measured road, 5 s / frames:',counts[90],np.count_nonzero(counts),flush=True)


def render_in_dedicated_process():
    cv2.setNumThreads(2)
    with tempfile.TemporaryDirectory(prefix='continuous_',dir=ROOT) as directory:
        tmp=Path(directory)
        prepare(tmp)
        configure(tmp)
        stages=[('registered history',partial(registration.run,False)),('seam refinement',seams.run),
                ('historical surface',surface.run),('fixed body',ego.run),('yellow join',join.run),
                ('near and upper paint',paint.run)]
        for name,stage in stages:
            start=time.monotonic()
            print('START',name,flush=True)
            stage()
            print('DONE',name,round(time.monotonic()-start,1),flush=True)
        playback=tmp/'playback.mp4'
        retain_observed_join(paint.OUTPUT,playback)
        cap=cv2.VideoCapture(str(playback))
        count=0
        while cap.grab():count+=1
        fps=cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if count!=len(SEQUENCES) or fps!=18:raise ValueError((count,fps))
        os.replace(playback,OUTPUT)
        print('OUTPUT',OUTPUT,count,flush=True)

def run():
    """Keep temporary legacy-module configuration private when called from Python."""
    subprocess.run([sys.executable, __file__], check=True)
    return OUTPUT

if __name__=='__main__':
    render_in_dedicated_process()
