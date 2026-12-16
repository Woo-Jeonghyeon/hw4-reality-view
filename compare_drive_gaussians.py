"""Fit small static 3D Gaussian maps and replay a full map against causal prefixes."""
import argparse
import csv
import time
from contextlib import ExitStack
from gs_drive_inputs import BASE, HW, View, Drive, CENTER, H, W, UV, load
import json
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
import torch
from scipy.spatial import cKDTree
from gaussian_view import Renderer, WIDTH, HEIGHT, pack
from hw4_traffic_masks import detect

OUT = HW / "gs_drive_comparison"
STEP = 5
torch.set_num_threads(2)
cv2.setNumThreads(2)


def session(name):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads=3
    opt.inter_op_num_threads=1
    return ort.InferenceSession(str(HW/"models"/name),opt,providers=["CPUExecutionProvider"])


def observed(net,image):
    height,width=image.shape[:2]
    detections=detect(net,cv2.resize(image,(640,416)))
    valid=np.uint8(np.any(image>4,axis=2))
    for d in detections:
        poly=np.rint(np.asarray(d["poly"])*[width/640,height/416]).astype("int32")
        cv2.fillPoly(valid,[poly],0)
    kernel=2*round(2*width/W)+1
    return cv2.erode(valid,np.ones((kernel,kernel),np.uint8)).astype(bool),detections


def initial(view, im, valid, net, step=STEP, uv=UV):
    height,width=im.shape[:2]
    small=cv2.cvtColor(cv2.resize(im,(350,224)),cv2.COLOR_BGR2RGB).astype("f")/255
    small=(small-np.array([.485,.456,.406],"f"))/np.array([.229,.224,.225],"f")
    rel=net.run(None,{net.get_inputs()[0].name:small.transpose(2,0,1)[None]})[0].squeeze()
    rel=cv2.resize(rel,(width,height))
    rays=view.rays(uv)
    invroad=-rays[:,:,2]/max(.4,view.eye[2]-view.ground_z)
    road=valid & (uv[:,:,1]>height*.61) & (uv[:,:,1]<height*.87) & (abs(uv[:,:,0]-width/2)<width*.35) & (invroad>.026)
    if road.sum()<60 or np.ptp(rel[road])<.02:
        return None
    x,y=rel[road],invroad[road]
    for _ in range(3):
        a,b=np.polyfit(x,y,1)
        err=abs(a*x+b-y)
        keep=err<=np.quantile(err,.8)
        x,y=x[keep],y[keep]
    if a<=0:
        return None
    depth=1/np.clip(a*rel+b,1/75,1/.8)
    pts=view.eye+rays*depth[...,None]
    floor=(abs(pts[:,:,2]-view.ground_z)<.40)&(invroad>.024)
    depth[floor]=1/invroad[floor]
    pts=view.eye+rays*depth[...,None]
    sample=np.s_[step//2::step,step//2::step]
    pos=pts[sample]
    valid=valid & (pts[:,:,2]>view.ground_z-.45) & (pts[:,:,2]<view.ground_z+10)
    valid&=(depth<53)&(depth>1.8)&(uv[:,:,1]>height*.15)&(uv[:,:,1]<height*.90)
    radial=np.linalg.norm(pts[:,:,:2]-view.eye[:2],axis=-1)
    valid&=radial>2
    mask=valid[sample]
    if mask.sum()<24:
        return None
    d=depth[sample]
    axes=[]
    for ax in [1,0]:
        t=np.gradient(pos,axis=ax)
        size=step*d/view.focal
        t=t*np.minimum(1,2.5*size/np.maximum(.001,np.linalg.norm(t,axis=-1)))[...,None]
        axes.append(t[mask]*.77)
    return pack(pos[mask],*axes,im[sample][mask,::-1]/255,.87).astype("f")


def fit_group(data, frames, rng, step=STEP, *, fit_rotation=False, sample_count=1200,
              adaptive=False, background=.55, freeze_centers=False):
    # Differentiable, front-to-back alpha compositing of projected ellipsoids.
    # Depth sorting and neighbour selection are discrete, as in a tiled rasterizer.
    seed=torch.from_numpy(data)
    shift=torch.zeros_like(seed[:,:3],requires_grad=not freeze_centers)
    scale=torch.zeros((len(seed),2),requires_grad=True)
    colour=torch.zeros_like(shift,requires_grad=True)
    opacity=torch.zeros((len(seed),1),requires_grad=True)
    params=[(shift,.045),(scale,.045),(colour,.03),(opacity,.025)]
    if fit_rotation:
        spin=torch.zeros_like(shift,requires_grad=True)
        params.append((spin,.035))
    if adaptive:
        rates=(.035,.018,.006,.014,.04)
        optimizer=torch.optim.Adam([dict(params=[p],lr=lr) for (p,_),lr in zip(params,rates) if p.requires_grad])
    if freeze_centers:
        params=[entry for entry in params if entry[0] is not shift]
    widths=seed[:,3:6].norm(dim=1,keepdim=True).clamp(.04,.8)
    def state():
        a,b=seed[:,3:6],seed[:,6:9]
        if fit_rotation:
            # A shared unit quaternion rotates the two covariance axes together.
            v=.16*spin.tanh()
            inv=(1+v.square().sum(1,keepdim=True)).rsqrt()
            v=v*inv
            def rotate(axis):
                cross=2*torch.cross(v,axis,dim=1)
                return axis+inv*cross+torch.cross(v,cross,dim=1)
            a,b=rotate(a),rotate(b)
        return (seed[:,:3]+shift.tanh()*widths*.45,
                a*scale[:,0:1].clamp(-.4,.4).exp(),
                b*scale[:,1:2].clamp(-.4,.4).exp(),
                (seed[:,9:12]+colour).clamp(0,1),
                (seed[:,12:]+opacity).clamp(.2,.98))
    for view,im,valid in frames:
        height,width=im.shape[:2]
        scale_px=width/W
        xy,z=view.project(data[:,:3])
        pad=15*scale_px
        visible=np.flatnonzero((z>.5)&(xy[:,0]>-pad)&(xy[:,0]<width+pad)&(xy[:,1]>-pad)&(xy[:,1]<height+pad))
        if len(visible)<16:
            continue
        rc=np.argwhere(valid)
        if len(rc)<10:
            continue
        rc=rc[rng.choice(len(rc),min(sample_count,len(rc)),replace=False)]
        dist,ids=cKDTree(xy[visible]).query(rc[:,::-1],k=12)
        ok=dist[:,0]<step*1.2
        if not ok.any():
            continue
        ids=visible[ids[ok]]
        indices=torch.from_numpy(np.take_along_axis(ids,np.argsort(z[ids],axis=1),axis=1))
        pixels=torch.tensor(rc[ok,::-1].copy(),dtype=torch.float32)
        target=torch.tensor(im[rc[ok,0],rc[ok,1],::-1].copy()/255,dtype=torch.float32)
        rotation=torch.tensor(view.axes.T,dtype=torch.float32)
        eye=torch.tensor(view.eye,dtype=torch.float32)
        p,a,b,c,o=state()
        q=(p[indices]-eye)@rotation
        norm=q[:,:,:2]/q[:,:,2:].clamp_min(.5)
        delta=pixels[:,None]-(view.focal*norm+torch.tensor(view.center))
        def jac(axis):
            t=axis[indices]@rotation
            return view.focal*(t[:,:,:2]-norm*t[:,:,2:])/q[:,:,2:].clamp_min(.5)
        ja,jb=jac(a),jac(b)
        xx=ja[:,:,0]**2+jb[:,:,0]**2+.36*scale_px**2
        yy=ja[:,:,1]**2+jb[:,:,1]**2+.36*scale_px**2
        cross=ja[:,:,0]*ja[:,:,1]+jb[:,:,0]*jb[:,:,1]
        dx,dy=delta.unbind(-1)
        exponent=(yy*dx**2+xx*dy**2-2*cross*dx*dy)/(xx*yy-cross**2).clamp_min(.01*scale_px**4)
        alpha=o[indices,0]*torch.exp(-.5*exponent.clamp(0,30))
        trans=torch.cat([torch.ones_like(alpha[:,:1]),(1-alpha[:,:-1]).cumprod(1)],1)
        weights=alpha*trans
        pred=(weights[:,:,None]*c[indices]).sum(1)+(1-weights.sum(1,keepdim=True))*torch.as_tensor(background,dtype=c.dtype)
        loss=torch.nn.functional.smooth_l1_loss(pred,target,beta=.08,reduction="sum")
        loss.backward()
        if adaptive:
            torch.nn.utils.clip_grad_value_([par for par,_ in params],1.)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            continue
        with torch.no_grad():
            for par,rate in params:
                par-=rate*par.grad.clamp(-1,1)
                par.grad.zero_()
    return torch.cat(state(),1).detach().numpy()


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def detections_world(view, detections, cam, s):
    rows=[]
    for d in detections:
        l,t,r,b=np.asarray(d["box"])*[W/640,H/416,W/640,H/416]
        if l<2 or r>W-2 or b>=H-2 or b-t<7:
            continue
        ray=view.rays(np.array([[(l+r)/2,b]]))[0]
        if ray[2]>=-.025:
            continue
        contact=view.eye+ray*((view.ground_z-view.eye[2])/ray[2])
        bearing=contact[:2]-view.eye[:2]
        dist=np.linalg.norm(bearing)
        if not 2<dist<45:
            continue
        # Appearance-agnostic radial footprint correction, frozen across drives.
        length={2:4.5,3:2.1,5:10.,7:7.5}[d["cls"]]
        shift=min(length*.43,1.25+.4*(b-t)/max(1,r-l))
        center=contact[:2]+bearing/dist*shift
        rows.append(dict(frame=s,camera=cam,x=float(center[0]),y=float(center[1]),score=d["score"]))
    return rows


def show(renderer,data,view):
    # gaussian_view constructs a level-horizon camera. Rotate data to camera
    # coordinates first so source-camera roll and pitch are also reproduced.
    orient=np.array([view.axes[0],view.axes[2],-view.axes[1]])
    g=data.copy()
    g[:,:3]=(g[:,:3]-view.eye)@orient.T
    for k in (3,6):
        g[:,k:k+3]=g[:,k:k+3]@orient.T
    rgb=renderer.draw(g if len(g) else None,np.zeros(3),np.array([0.,1.,0.]),view.focal*WIDTH/W)
    return cv2.resize(rgb[:,:,::-1],(W,H),interpolation=cv2.INTER_AREA)


def chase_view(drive,s):
    eye,aim,origin,rot=drive.chase(s)
    f=aim-eye
    f/=np.linalg.norm(f)
    r=np.cross(f,[0,0,1])
    r/=np.linalg.norm(r)
    v=View(eye,np.array([r,-np.cross(r,f),f]),737*W/1152,origin[2])
    xy=np.array([[-.96,-2.35],[.96,-2.35],[.96,2.35],[-.96,2.35]])
    outline=origin+np.column_stack((xy+[-.42,0],np.zeros(4)))@rot.T
    return v,np.rint(v.project(outline)[0]).astype("int32")


def run(name,depth,segment):
    drive=Drive(name)
    dest=OUT/name
    dest.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(9021)
    renderer=Renderer()
    groups,counts,observations,timings=[],{},[],[]
    previous={}
    empty=np.empty((0,13),"f")
    blank=show(renderer,empty,drive.view(drive.front,drive.ids[0]))[0,0].astype(int)
    try:
        for s in drive.ids[::drive.step]:
            start=time.perf_counter()
            for cam in drive.cams:
                im=drive.frame(cam,s)
                if im is None:
                    continue
                view=drive.view(cam,s)
                valid,dets=observed(segment,im)
                observations.extend(detections_world(view,dets,cam,s))
                seeds=initial(view,im,valid,depth)
                if seeds is not None:
                    train=[(view,im,valid)]
                    if cam in previous:
                        train.append(previous[cam])
                    groups.append(fit_group(seeds,train,rng))
                previous[cam]=(view,im,valid)
            counts[s]=sum(len(g) for g in groups)
            timings.append(time.perf_counter()-start)
            if len(counts)%10==0:
                print(name,'keyframes',len(counts),'gaussians',counts[s],flush=True)
        full=np.concatenate(groups)
        np.savez_compressed(dest/"gaussians.npz",gaussians=full,frames=list(counts),prefix_sizes=list(counts.values()))
        write_csv(dest/"vehicle_observations.csv",observations)
        results=[]
        frames=drive.ids[::2 if drive.panda else 6]
        fps=drive.fps/(2 if drive.panda else 6)
        video=dest/"full_vs_past.mp4"
        ffmpeg=[imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","960x218","-r",str(fps),"-i","-","-c:v","libx264","-pix_fmt","yuv420p","-crf","16","-movflags","+faststart",str(video)]
        process=subprocess.Popen(ffmpeg,stdin=subprocess.PIPE)
        try:
            for s in frames:
                last=max(k for k in counts if k<=s)
                past=full[:counts[last]]
                raw=drive.frame(drive.front,s)
                if raw is None:
                    raise ValueError(("missing evaluation front",s))
                chase,outline=chase_view(drive,s)
                start=time.perf_counter()
                live=show(renderer,past,chase)
                render_ms=(time.perf_counter()-start)*1000
                offline=show(renderer,full,chase)
                for pic in [live,offline]:
                    cv2.polylines(pic,[outline],True,(220,220,220),1,cv2.LINE_AA)
                display=np.vstack((np.hstack((raw,live,offline)),np.zeros((38,960,3),np.uint8)))
                t=(s-drive.ids[0])/drive.fps
                for x,label in enumerate([f"Source front   {t:.2f} s","Past + current | static GS","Full window | static GS"]):
                    cv2.putText(display,label,(320*x+8,H+25),cv2.FONT_HERSHEY_SIMPLEX,.54,(230,230,230),1,cv2.LINE_AA)
                process.stdin.write(display.tobytes())
                if abs(t-2)<.001:
                    cv2.imwrite(str(dest/"at_2s.jpg"),display)
                if s==last:
                    continue
                valid,_=observed(segment,raw)
                valid &= (UV[:,:,1]>=H*.5)&(UV[:,:,1]<H*.86)
                source=drive.view(drive.front,s)
                row=dict(frame=s,latest_training_frame=last,render_ms=round(render_ms,2))
                pair=[]
                for mode,points in [("past",past),("full",full)]:
                    pred=show(renderer,points,source)
                    covered=(np.max(abs(pred.astype(int)-blank),axis=2)>6)&valid
                    row[mode+"_support"]=float(covered.sum()/max(1,valid.sum()))
                    pair.append((pred,covered))
                common=pair[0][1]&pair[1][1]
                for mode,(pred,_) in zip(("past","full"),pair):
                    row[mode+"_mae"]=float(abs(pred.astype(float)-raw)[common].mean()) if common.any() else None
                row["common_pixels"]=int(common.sum())
                results.append(row)
        finally:
            process.stdin.close()
            if process.wait():
                raise OSError("video encoding failed")
        write_csv(dest/"held_out_frames.csv",results)
        report=dict(scene=name,seconds=len(drive.ids)/drive.fps,keys=len(counts),gaussians=len(full),heldout=len(results),
                    median_update_seconds=float(np.median(timings)),median_render_ms=float(np.median([r["render_ms"] for r in results])),
                    observations=len(observations))
        for mode in ["past","full"]:
            for field in ["support","mae"]:
                key=mode+"_"+field
                report[key]=float(np.median([r[key] for r in results if r[key] is not None]))
        (dest/"summary.json").write_text(json.dumps(report,indent=2))
        print(report,flush=True)
    finally:
        drive.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("drives",nargs="*",default=["hw4_reference","hw4_unseen_segment","pandaset_001"])
    args=parser.parse_args()
    depth=session("depth_v2_small_int8.onnx")
    segment=session("yolov8n-seg.onnx")
    for name in args.drives:
        run(name,depth,segment)
