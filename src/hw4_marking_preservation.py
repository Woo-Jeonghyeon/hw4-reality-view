"""Restrict longitudinal road splats near markings detected in source cameras."""
import argparse
import json

import cv2
import numpy as np

from hw4_final_calibration_gs import FinalDrive, initial, observed, render, session
from hw4_ground_spacing import OUTPUT as PREVIOUS, SOURCE, SPACING
from hw4_ground_spacing_metrics import normal_profiles, stripe_amplitude
from compare_hw4_lane_gaps import reference_lines
from measure_drive_markings import paint

OUTPUT=SOURCE.with_name(SOURCE.name+"_marking_preservation")


class TimeChecks:
    def __init__(self):
        self.buckets=[{"bands":[],"yellow":[],"white":[]} for _ in range(4)]

    def frame(self,i,ref,before,after):
        if i%3:
            return
        bucket=self.buckets[min(i//90,3)]
        bucket["bands"].append((stripe_amplitude(before),stripe_amplitude(after)))
        for color,mask in zip(("yellow","white"),paint(ref)):
            points=[]
            normals=[]
            for path in reference_lines(mask,color):
                ix=np.arange(4,len(path)-4,4)
                tangent=path[ix+3]-path[ix-3]
                length=np.linalg.norm(tangent,axis=1)
                keep=length>0
                points.extend(path[ix][keep])
                normals.extend((tangent[:,::-1]*[-1,1]/np.maximum(1,length[:,None]))[keep])
            if not points:
                continue
            xy,norm=np.asarray(points),np.asarray(normals)
            profiles=[normal_profiles(im,xy,norm,color) for im in (ref,before,after)]
            bucket[color].append(np.stack(profiles,axis=1))

    def save(self,dest):
        output=[]
        for index,bucket in enumerate(self.buckets):
            row={"time_s":[5*index,5*(index+1)],"frames_sampled":len(bucket["bands"]),
                 "central_horizontal_rms":np.median(bucket["bands"],axis=0).tolist()}
            for color in ("yellow","white"):
                if not bucket[color]:
                    row[color]=None
                    continue
                profiles=np.concatenate(bucket[color])
                profiles=profiles[np.isfinite(profiles[:,0,0])]
                visible=np.isfinite(profiles[:,1:,0])
                matched=profiles[visible.all(axis=1)]
                row[color]={"reference_samples":len(profiles),
                            "visible_before_after":visible.sum(axis=0).tolist(),
                            "matched_samples":len(matched)}
                if len(matched):
                    row[color]["median_contrast_before_after"]=np.median(matched[:,1:,1],axis=0).tolist()
                    row[color]["median_width_before_after_px"]=np.median(matched[:,1:,0],axis=0).tolist()
            output.append(row)
        (dest/"time_window_checks.json").write_text(json.dumps(output,indent=2))
        print(json.dumps(output),flush=True)


def prepare(drive):
    depth=session("depth_v2_small_int8.onnx")
    detector=session("yolov8n-seg.onnx")
    records=json.loads((SOURCE/"calibration.json").read_text())["groups"]
    with np.load(SOURCE/"model.npz") as model:
        original=model["gaussians"]
    with np.load(PREVIOUS/"longitudinal_scales.npz") as saved:
        indices,gain=saved["indices"],saved["gain"]
    limited=gain.copy()
    start=0
    for number,rec in enumerate(records):
        end=start+rec["splats"]
        a,b=np.searchsorted(indices,[start,end])
        if a!=b:
            assert not rec["rejected"]
            cam,s=rec["camera"],rec["frame"]
            image=drive.frame(cam,s)
            view=drive.view(cam,s)
            valid,_=observed(detector,image)
            seed=initial(view,image,valid,depth,SPACING,drive.uv)
            assert len(seed)==end-start
            assert np.max(np.abs(seed[:,9:12]-original[start:end,9:12]))<.061
            xy=np.rint(view.project(seed[indices[a:b]-start,:3])[0]).astype(int)
            yellow,white=paint(image)
            markings=(yellow|white).astype("uint8")
            # Distance to observed paint only. A smooth ramp keeps transitions
            # in the footprint scale from jumping at the mask edge.
            distance=cv2.distanceTransform(1-markings,cv2.DIST_L2,5)
            weight=np.clip((distance[xy[:,1],xy[:,0]]-3)/9,0,1)
            limited[a:b]=1+(gain[a:b]-1)*weight
        start=end
        if (number+1)%60==0:
            print("Camera frames",number+1,"/",len(records),flush=True)
    assert start==len(original)
    np.savez_compressed(OUTPUT/"longitudinal_scales.npz",indices=indices,gain=limited)
    print("Limited",int(np.count_nonzero(limited<gain-.001)),"of",len(gain),flush=True)


def scaled(original,ids,gain,keys,counts,drive):
    result=original.copy()
    start=0
    for s,end in zip(keys,counts,strict=True):
        a,b=np.searchsorted(ids,[start,end])
        rows=ids[a:b]
        forward=drive.world_axes(s)[:,1]
        for col in (3,6):
            axis=original[rows,col:col+3]
            result[rows,col:col+3]=axis+((axis@forward)*(gain[a:b]-1))[:,None]*forward
        start=end
    return result


def compare(drive):
    with np.load(SOURCE/"model.npz") as saved:
        original,keys,counts=(saved[k] for k in ("gaussians","frames","prefix_sizes"))
    with np.load(PREVIOUS/"longitudinal_scales.npz") as saved:
        ids,old_gain=saved["indices"],saved["gain"]
    with np.load(OUTPUT/"longitudinal_scales.npz") as saved:
        assert np.array_equal(ids,saved["indices"])
        new_gain=saved["gain"]
    before=scaled(original,ids,old_gain,keys,counts,drive)
    after=scaled(original,ids,new_gain,keys,counts,drive)
    assert np.array_equal(before[:,[0,1,2,5,8,9,10,11,12]],after[:,[0,1,2,5,8,9,10,11,12]])
    checks=TimeChecks()
    render(drive,4,road_model=(before,after,keys,counts),dest=OUTPUT,
           measure=checks.frame,comparison="markings")
    checks.save(OUTPUT)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","compare"])
    args=parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    drive=FinalDrive(2)
    try:
        (prepare if args.stage=="prepare" else compare)(drive)
    finally:
        drive.close()
