"""Shift only the ego footprint in the existing five-second HW4 chase view."""
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from render_hw4_surface_locked import (
    DEST, ROOT, SEQS, history_inputs, history_rgb, live_frames, rear_rim_fix,
    screen, screen_surface, transport,
)

OUTPUT = ROOT / "hw4_chase_ego_left42_5s.mp4"
W, H = 640, 360
SHIFT = -.42
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def outlines():
    rect = np.array([[-.96,-2.35,0],[-.96,2.35,0],[.96,2.35,0],[.96,-2.35,0]])
    return [np.rint(screen(rect + [dx,0,0])).astype("int32") for dx in (0,SHIFT)]


def footprint_mask(outline):
    mask = np.zeros((H,W),np.uint8)
    cv2.fillConvexPoly(mask,outline,255,cv2.LINE_AA)
    return mask


def planes(raw):
    y,u,v = np.split(raw.flatten(),[W*H,5*W*H//4])
    return y.reshape(H,W),u.reshape(H//2,W//2),v.reshape(H//2,W//2)


def run():
    cv2.setNumThreads(2)
    points,ground = screen_surface()
    old,new = outlines()
    old_area,new_area = [footprint_mask(p) for p in (old,new)]
    # Restore source imagery under the old antialiased edge before drawing the new body.
    restore = cv2.dilate(old_area,np.ones((9,9),np.uint8))>0
    new_edge = cv2.dilate(new_area,np.ones((3,3),np.uint8))>0
    changed = restore | new_edge
    chroma = changed.reshape(H//2,2,W//2,2).any(axis=(1,3))
    body = ground & (abs(points[:,:,0]-SHIFT)<=.96) & (abs(points[:,:,1])<=2.35)
    poses,sources = history_inputs()
    fix = rear_rim_fix(points)
    decode = [FFMPEG,"-v","error","-i",str(DEST),"-f","rawvideo","-pix_fmt","yuv420p","-"]
    encode = [FFMPEG,"-y","-v","error","-f","rawvideo","-pix_fmt","yuv420p",
              "-s","640x360","-r","18","-i","-","-an","-c:v","libx264","-qp","0",
              "-preset","veryfast","-movflags","+faststart",str(OUTPUT)]
    prior = None
    # Reconstruct the strip newly exposed by shifting the footprint.
    with subprocess.Popen(decode,stdout=subprocess.PIPE) as reader, subprocess.Popen(encode,stdin=subprocess.PIPE) as enc:
        try:
            for seq,live,count,_ in live_frames(points):
                data = reader.stdout.read(W*H*3//2)
                yuv = np.frombuffer(data,np.uint8).reshape(3*H//2,W)
                frame = cv2.cvtColor(yuv,cv2.COLOR_YUV2BGR_I420)
                fix(seq,live,np.zeros_like(live))
                fill = restore & ~body & (count==0)
                rgb,valid = history_rgb(seq,points[fill],poses,sources)
                live[fill]=rgb
                history = np.zeros((H,W),bool)
                history[fill]=valid
                if prior is not None and history.any():
                    last, prev, prev_ok = prior
                    grid=transport(points,last,seq)
                    warped=cv2.remap(prev,grid,None,cv2.INTER_LINEAR)
                    use=history & (cv2.remap(prev_ok.astype("f"),grid,None,cv2.INTER_LINEAR)>.999)
                    delta=live[use].astype("f")-warped[use]
                    gain=np.minimum(1,7/np.maximum(1,abs(delta).max(axis=1)))
                    live[use]=np.rint(warped[use]+gain[:,None]*delta).astype("uint8")
                prior=seq,live,history
                frame[restore]=live[restore]
                frame[body]=(36,36,36)
                cv2.polylines(frame,[new],True,(203,210,211),1,cv2.LINE_AA)
                patch=planes(cv2.cvtColor(frame,cv2.COLOR_BGR2YUV_I420))
                for orig,modified,mask in zip(planes(yuv),patch,(changed,chroma,chroma)):
                    orig[mask]=modified[mask]
                    enc.stdin.write(orig.tobytes())
            if reader.stdout.read(1):
                raise ValueError("source duration mismatch")
        finally:
            enc.stdin.close()
            reader.stdout.close()
        if enc.wait() or reader.wait():
            raise RuntimeError("video conversion failed")


if __name__=="__main__":
    run()
