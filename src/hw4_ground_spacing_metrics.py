"""Paired, pre-encoding measurements in the neighbourhood of the 12-second frame."""
import json

from compare_hw4_lane_gaps import reference_lines
from measure_drive_markings import paint
import cv2
import numpy as np


def stripe_amplitude(image):
    # Central asphalt ahead of the ego outline. Horizontal bands agree across
    # columns; remove the gradual brightness change with distance.
    patch=cv2.cvtColor(image[140:230,266:360],cv2.COLOR_BGR2GRAY)
    rows=np.median(patch,axis=1).astype("f").reshape(-1,1)
    residual=rows-cv2.GaussianBlur(rows,(1,25),5)
    return float(np.sqrt(np.mean(residual[5:-5]**2)))


def normal_profiles(image,xy,normals,color):
    if color=="yellow":
        b,g,r=image.astype("f").transpose(2,0,1)
        value=(r+g)*.5-b
    else:
        value=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype("f")
    offsets=np.arange(-10,10.01,.5,dtype="f")
    coords=(xy[:,None]+offsets[None,:,None]*normals[:,None]).astype("f")
    p=cv2.remap(value,coords[:,:,0],coords[:,:,1],cv2.INTER_LINEAR)
    left=np.median(p[:,:5],axis=1)
    right=np.median(p[:,-5:],axis=1)
    p-=left[:,None]+(right-left)[:,None]*(offsets[None]+10)/20
    values=[]
    for curve in p:
        peak=14+np.argmax(curve[14:27])
        height=curve[peak]
        below=np.flatnonzero(curve<height*.5)
        lo,hi=below[below<peak],below[below>peak]
        if height<(6 if color=="yellow" else 10) or not len(lo) or not len(hi):
            values.append((np.nan,np.nan))
            continue
        a,b=lo[-1],hi[0]
        def crossing(i,j):
            return offsets[i]+(offsets[j]-offsets[i])*(height*.5-curve[i])/(curve[j]-curve[i])
        values.append((crossing(b,b-1)-crossing(a,a+1),height))
    return np.array(values)


class RoadChecks:
    def __init__(self):
        self.bands=[]
        self.lines={"yellow":[],"white":[]}

    def frame(self,i,ref,before,after):
        if not 207<=i<=225:
            return
        self.bands.append([i/18,stripe_amplitude(before),stripe_amplitude(after)])
        for color,mask in zip(self.lines,paint(ref)):
            points=[]
            directions=[]
            for path in reference_lines(mask,color):
                idx=np.arange(4,len(path)-4,4)
                if not len(idx):
                    continue
                tangents=path[idx+3]-path[idx-3]
                lengths=np.linalg.norm(tangents,axis=1)
                normals=tangents[:,::-1]*[-1,1]/np.maximum(1,lengths[:,None])
                points.extend(path[idx][lengths>0])
                directions.extend(normals[lengths>0])
            if points:
                xy,norm=np.array(points),np.array(directions)
                prof=[normal_profiles(image,xy,norm,color) for image in (ref,before,after)]
                self.lines[color].append(np.stack(prof,axis=1))

    def save(self,dest):
        bands=np.array(self.bands)
        assert len(bands)==19
        stats={"time_s":[11.5,12.5],"frames":19,"stripe_roi_xyxy":[266,140,360,230],
               "stripe_rms_before_after":np.median(bands[:,1:],axis=0).tolist(),
               "stripe_rms_at_12s":bands[9,1:].tolist()}
        for color,blocks in self.lines.items():
            a=np.concatenate(blocks)
            a=a[np.isfinite(a[:,0,0])]
            valid=np.isfinite(a[:,1:,0])
            common=a[valid.all(axis=1)]
            stats[color]=dict(reference_samples=len(a),visible_before_after=valid.sum(axis=0).tolist(),
                matched_samples=len(common),median_width_px=np.median(common[:,1:,0],axis=0).tolist(),
                median_peak_contrast=np.median(common[:,1:,1],axis=0).tolist())
        (dest/"road_stripes_and_markings.json").write_text(json.dumps(stats,indent=2))
        print(json.dumps(stats),flush=True)
