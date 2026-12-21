"""Accumulate only observed sky colours by world ray direction, without parallax."""
import argparse
import base64
import gzip
import json

from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def valid_sky_sample(sky, grid):
    """Require a full interpolation footprint inside the rectified image.

    A partially exterior sample in a soft mask can have positive confidence
    even while its colour is contaminated by the black remap border.
    """
    h, w = sky.shape
    u, v = grid.transpose(2, 0, 1)
    inside = (u >= 0.) & (v >= 0.) & (u <= w-1) & (v <= h-1)
    return np.where(inside, cv2.remap(sky.astype('f'), grid, None, cv2.INTER_LINEAR), 0.)


def support_bytes(frames, top):

    _, h, w, _ = frames.shape
    dy, dx = np.rad2deg(top)/h, 360/w
    altitude = (np.arange(h)[:, None] + .5)*dy
    result = np.zeros_like(frames)
    for k, rgb in enumerate(frames):
        # Periodic azimuth makes the rear seam equivalent to any other direction.
        padded = np.tile(rgb, (1, 3, 1))
        reliable = padded[:, :, 3] >= 180
        if not reliable.any():
            continue
        dist, ij = distance_transform_edt(~reliable, sampling=(dy, dx), return_indices=True)
        mid = np.s_[:, w:2*w]
        nearest = padded[ij[0][mid], ij[1][mid]].astype('f')
        colors = nearest[:, :, :3] / np.maximum(1, nearest[:, :, 3:4])
        colors = cv2.GaussianBlur(colors, (9, 9), 2)
        opacity = np.clip((altitude-1.)/2., 0, 1) * np.clip((24.-dist[mid])/7., 0, 1)
        result[k, :, :, :3] = np.rint(255*colors.clip(0, 1)*opacity[:, :, None])
        result[k, :, :, 3] = np.rint(255*opacity)
    return result.tobytes()


def main():
    from hw4_sky_scene import ASSETS, SkyMask, TRAJ, source_drive
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ASSETS)
    destination = parser.parse_args().output
    (destination/"fixed_calibration/joint_fit").mkdir(parents=True, exist_ok=True)
    width, height, top = 512, 96, np.deg2rad(60.)
    interval = 9  # Half a second on the calibrated 18 Hz trajectory.
    azimuth = ((np.arange(width)+.5)/width-.5)*2*np.pi
    altitude = ((np.arange(height)+.5)/height*top)[:, None]
    rays = np.stack(np.broadcast_arrays(np.cos(altitude)*np.cos(azimuth),
                    np.cos(altitude)*np.sin(azimuth), np.sin(altitude)), axis=-1)
    total = np.zeros((height,width,3), 'f')
    weight = np.zeros((height,width), 'f')
    drive, segment = source_drive(), SkyMask()
    snapshots, sky_colours = [], []
    try:
        for frame in range(0,len(TRAJ),interval):
            seq=int(TRAJ[frame,0])
            for camera in drive.cams:
                image=drive.frame(camera,seq)
                sky,_=segment(image)
                sky=cv2.erode(sky.astype('u1'), np.ones((5,5),'u1'))
                view=drive.view(camera,seq)
                uv,z=view.project(view.eye+rays.reshape(-1,3))
                grid=uv.reshape(height,width,2).astype('f')
                confidence=valid_sky_sample(sky, grid)
                confidence*=np.clip(z.reshape(height,width),0,1)**2
                confidence*=np.clip((altitude-np.deg2rad(1))/np.deg2rad(2),0,1)
                colour=cv2.remap(image,grid,None,cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                total+=colour*confidence[:,:,None]
                weight+=confidence
            # A soft coverage edge avoids stamping the semantic mask silhouette
            # into the skyline. Missing directions remain transparent.
            colour=total/np.maximum(weight[:,:,None],1.e-6)
            smooth=cv2.GaussianBlur(np.pad(weight,((0,0),(4,4)),mode='wrap'),(7,7),1.4)[:,4:-4]
            alpha=np.clip(np.minimum(weight,smooth)*2,0,1)
            reliable=(weight>.5)&(altitude>np.deg2rad(4))
            ambient=(np.median(colour[reliable],axis=0)[::-1]/255).tolist() if reliable.any() else [.055,.063,.075]
            sky_colours.append(ambient)
            # Store premultiplied colour for linear filtering at coverage edges.
            packed=np.dstack((colour*alpha[:,:,None],255*alpha)).round().clip(0,255).astype('u1')
            # Store bytes as four ordinary channels. Decoding as raw RGBA avoids
            # browser colour conversion and premultiplication of PNG alpha.
            snapshots.append(packed[:,:,[2,1,0,3]].copy())
    finally:
        drive.close()
    data=dict(width=width,height=height,interval=interval,top=float(top),count=len(snapshots),colours=sky_colours,
              packed=base64.b64encode(gzip.compress(np.stack(snapshots).tobytes(),mtime=0)).decode('ascii'))
    support=support_bytes(np.stack(snapshots), top)
    serialized=base64.b64encode(gzip.compress(support, compresslevel=4, mtime=0)).decode()
    target=destination/'fixed_calibration/joint_fit/sky_support.js'
    target.write_text('window.rigSkySupport="'+serialized+'";', encoding='ascii')
    dest=destination/'observed_sky.js'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text('window.observedSky='+json.dumps(data,separators=(',',':'))+';',encoding='ascii')
    tmp.replace(dest)
    print('Sky coverage', [round(float(np.mean(im[:,:,3]>0)),3) for im in snapshots],flush=True)


if __name__=='__main__':
    main()
