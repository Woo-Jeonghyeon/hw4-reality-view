"""Causal two-camera history, with paint registration and a separate distant surface."""
import argparse
import csv
import json

import cv2
import numpy as np

import check_hw4_road_pixels as road
from calibrate_hw4_road import read_inputs
from fit_hw4_gaussians import ROOT, SEQS, box
from fit_hw4_left_yellow import centers as pillar_paint, PILLAR_MODEL, road_coords
from pickup_track import BOXES
from render_hw4_full_overlap import live_frames, screen_surface
from render_hw4_road_history import RoadHistory
from render_hw4_road_pass import AX, DL, FRONT, YL
from render_hw4_sides import writer

KEY_STEP=6
FIRST=192
PX_Y,PX_X=np.indices((360,640),dtype="f")


def history_inputs():
    with (ROOT/"chase_motion.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    poses={}
    pos=np.zeros(2)
    for row in rows:
        s=int(row["frame_seq_no"])
        ang=np.deg2rad(float(row["heading_change_deg"]))
        rot=np.array([[np.cos(ang),np.sin(ang)],[-np.sin(ang),np.cos(ang)]])
        pos=pos+rot[:,1]*float(row["vehicle_speed_mps"])/36
        poses[s]=(pos,rot)
    origin=poses[int(SEQS[0])][0]
    poses={s:(p-origin,r) for s,(p,r) in poses.items()}
    assert np.allclose(poses[int(SEQS[-1])][0],road.POSES[SEQS[-1]][0])
    _,mapping=read_inputs()
    sources={}
    for cam in ("front","left_pillar"):
        by_index={i:s for c,i,s in mapping if c==cam and FIRST<=s<=SEQS[-1] and s%KEY_STEP==0}
        cap=cv2.VideoCapture(str(ROOT/"videos/clip_00"/f"{cam}.mp4"))
        first,last=min(by_index),max(by_index)
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        for i in range(first,last+1):
            if not cap.grab():raise EOFError((cam,i))
            if i in by_index:
                ok,im=cap.retrieve()
                if not ok:raise EOFError((cam,i))
                sources[cam,by_index[i]]=cv2.resize(im,(960,624),interpolation=cv2.INTER_AREA)
        cap.release()
    return poses,sources


def dynamic_mask(cam,s,u,v):
    if cam=="front" and s>=372:
        l,t,r,b=box(s)
        return (u>l-12)&(u<r+12)&(v>t-8)&(v<b+14)
    mask=np.zeros_like(u,bool)
    if cam=="left_pillar":
        rows=np.array(BOXES[cam])
        if rows[0,0]<=s<=rows[-1,0]:
            l,t,r,b=[np.interp(s,rows[:,0],a)/.5625 for a in rows[:,1:].T]
            mask|=(u>l-8)&(u<r+8)&(v>t-6)&(v<b+8)
        if 372<=s<470:
            knots=np.array([(372,358,360),(402,318,360),(422,283,360),(442,139,308),(450,61,241),(462,0,64),(470,0,0)])
            l,r=[np.interp(s,knots[:,0],a)/.5625 for a in knots[:,1:].T]
            mask|=(u>l-8)&(u<r+8)&(v>140)&(v<320)
    return mask


def gather(seq,points,selection,poses,sources):
    yy,xx=np.where(selection)
    pos,rot=poses[seq]
    local=points[yy,xx]
    world=local[:,:2]@rot.T+pos
    best=np.zeros(len(xx),np.float32)
    color=np.zeros((len(xx),3),np.uint8)
    # Prefer recent observations. Require agreement with a different exposure
    # of the same camera at the same estimated world point.
    latest=((seq-1)//KEY_STEP)*KEY_STEP
    keys=list(range(latest,max(FIRST-1,latest-72),-6))
    keys+=list(range(latest-72,max(FIRST-1,latest-252),-12))
    for cam in ("front","left_pillar"):
        prev=None
        model=FRONT if cam=="front" else road.MODELS[cam]
        for s in keys:
            if (cam,s) not in sources:continue
            p,r=poses[s]
            xyz=np.column_stack(((world-p)@r,local[:,2]))
            uv,z=road.project(model,xyz)
            u,v=uv.T
            edge=np.minimum.reduce((u-4,635-u,v-4,411-v))
            valid=(edge>0)&(z>.5)&~dynamic_mask(cam,s,u,v)
            if not np.any(valid):prev=None;continue
            # Remap only the requested pixels. OpenCV limits each dimension to 32767.
            remap=np.zeros(((len(xx)+255)//256*256,2),np.float32)
            remap[:len(xx)]=(uv+.5)*1.5-.5
            rgb=cv2.remap(sources[cam,s],remap.reshape(-1,256,2),None,cv2.INTER_LINEAR).reshape(-1,3)[:len(xx)]
            if prev is not None:
                other,other_valid,other_pos=prev
                diff=np.max(np.abs(rgb.astype(np.int16)-other),axis=1)
                agree=valid&other_valid&(diff<=30)&(np.linalg.norm(other_pos-p)>.30)
                quality=np.minimum(edge/25,1)*np.exp(-(seq-s)/110)*(1-diff/80)
                replace=agree&(quality>best)
                color[replace]=rgb[replace]
                best[replace]=quality[replace]
            prev=(rgb,valid,p)
    im=np.zeros(points.shape,np.uint8)
    im[yy,xx]=color
    mask=np.zeros(selection.shape,bool)
    mask[yy,xx]=best>0
    return im,mask


def paint_centers(image,valid,area,yellow):
    vals=image.astype("f")
    if yellow:
        score=(vals[:,:,2]+vals[:,:,1])*.5-vals[:,:,0]
    else:
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype("f")
        score=gray-cv2.GaussianBlur(gray,(0,0),5)
    score=np.where(valid&area,score,0)
    peak=score.argmax(axis=1)
    row=np.arange(len(peak))
    strength=score[row,peak]
    use=(strength>(20 if yellow else 14))&(peak>6)&(peak<634)
    # Reject truncated or ambiguous peaks at field-of-view boundaries.
    safe=cv2.erode(np.uint8(valid&area),np.ones((1,9),np.uint8)).astype(bool)
    use&=safe[row,peak]
    radius=4
    cols=np.clip(peak[:,None]+np.arange(-radius,radius+1),0,639)
    weights=np.maximum(0,score[row[:,None],cols]-.45*strength[:,None])
    center=(weights*cols).sum(axis=1)/np.maximum(weights.sum(axis=1),1e-6)
    return center,use


def match_boundary(history,support,live,visible):
    common=(support&visible).astype(np.uint8)
    interior=cv2.erode(common,np.ones((13,13),np.uint8))
    gray=lambda im:cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    h,l=gray(history),gray(live)
    xy=cv2.goodFeaturesToTrack(l,500,.012,6,mask=interior)
    if xy is None:return history,support
    # Estimate only on observed overlap. Validate the round trip, and avoid
    # using black/unobserved borders as features in either exposure.
    opt=dict(winSize=(17,17),maxLevel=2)
    q,ok,_=cv2.calcOpticalFlowPyrLK(l,h,xy,None,**opt)
    back,keep,_=cv2.calcOpticalFlowPyrLK(h,l,q,None,**opt)
    delta=(q-xy)[:,0]
    xy=xy[:,0];q=q[:,0]
    ix,iy=np.rint(q).astype(int).T
    good=(ok[:,0]>0)&(keep[:,0]>0)&(np.linalg.norm(back[:,0]-xy,axis=1)<.8)
    good&=(np.linalg.norm(delta,axis=1)<16)&(interior[iy.clip(0,359),ix.clip(0,639)]>0)
    anchors=np.zeros((360,640,3),np.float32)
    for (x,y),(dx,dy) in zip(np.rint(xy[good]).astype(int),delta[good]):
        anchors[y,x]=[dx,dy,1.]
    blur=cv2.GaussianBlur(anchors,(0,0),22)
    flow=blur[:,:,:2]/(blur[:,:,2:]+.00015)
    mx=(PX_X+flow[:,:,0]).astype("f");my=(PX_Y+flow[:,:,1]).astype("f")
    return (cv2.remap(history,mx,my,cv2.INTER_LINEAR),
            cv2.remap(support.astype("f"),mx,my,cv2.INTER_LINEAR)>.999)


def match_exposure(history,support,live,visible):
    common=(support&visible).astype("f")
    # Low-frequency RGB differences on shared pixels describe the seam's
    # exposure change. Actual asphalt/paint detail stays in the sampled photo.
    diff=np.clip(live.astype("f")-history,-34,34)*common[:,:,None]
    diff=cv2.GaussianBlur(diff,(0,0),18)
    mass=cv2.GaussianBlur(common,(0,0),18)
    return np.uint8(np.clip(history+diff/np.maximum(.04,mass[:,:,None]),0,255))


def align_lanes(history,support,live,visible,world,ground):
    station,lateral=(world@AX.T).transpose(2,0,1)
    shift=np.zeros_like(PX_X)
    tests=[]
    for name,rail,yellow in (("yellow",YL,True),("white",DL,False)):
        distance=np.abs(lateral-rail)
        area=ground&(station>17)&(distance<.98)
        a,va=paint_centers(live,visible,area,yellow)
        b,vb=paint_centers(history,support,area,yellow)
        good=va&vb&(np.abs(a-b)<23)
        rows=np.arange(len(a))
        train=good&((rows//8)%2==0)
        test=good&~train
        if train.sum()<3:continue
        # Correct in metres across the lane; convert back to pixels at each depth.
        metres_per_px=np.maximum(abs(np.gradient(lateral,axis=1)[rows,np.clip(a.astype(int),0,639)]),.002)
        delta=((a-b)*metres_per_px)[train]
        # Perspective and cross-camera alignment vary with distance. Use only
        # training scanlines, with a robust local estimate for each image row.
        support_rows=rows[train]
        correction=np.array([np.median(delta[np.abs(support_rows-row)<=max(12,np.min(abs(support_rows-row))+8)])
                             for row in rows]).clip(-.8,.8)
        scale=np.maximum(abs(np.gradient(lateral,axis=1)),.002)
        taper=np.clip((1.75-distance)/.85,0,1)*np.clip((station-16)/2,0,1)*ground
        shift+=np.clip(correction[:,None]/scale,-24,24)*taper
        tests.append((name,test,a,b,area,yellow))
    mx=(PX_X-shift).astype("f")
    adjusted=cv2.remap(history,mx,PX_Y,cv2.INTER_LINEAR)
    valid=cv2.remap(support.astype("f"),mx,PX_Y,cv2.INTER_LINEAR)>.999
    metrics={}
    for name,test,a,b,area,yellow in tests:
        after,ok=paint_centers(adjusted,valid,area,yellow)
        ix=test&ok
        metrics[name]=np.stack((abs(a[ix]-b[ix]),abs(a[ix]-after[ix])),axis=1)
    return adjusted,valid,metrics


def near_yellow(history,support,world,xy,ground,target,live,visible):
    station,lateral=(world@AX.T).transpose(2,0,1)
    area=ground&(station>18)&(abs(lateral-YL)<1.15)
    peak,ok=paint_centers(history,support,area,True)
    rows=np.arange(len(peak))
    col=np.rint(peak).astype(int).clip(0,639)
    ok&=(xy[rows,col,1]>-2)&(xy[rows,col,1]<12)
    if ok.sum()<3:return history,support
    # Tie the near end to the vehicle-side yellow stripe seen on the pillar.
    # Taper into the existing front image at the far end of the missing strip.
    residual=target-lateral[rows,col]
    use=np.flatnonzero(ok)
    filtered=[np.median(residual[use[abs(use-row)<=6]]) for row in use]
    dy=np.interp(rows,use,filtered).clip(-.8,.8)
    scale=np.maximum(.004,np.gradient(lateral,axis=1))
    lane_dx=(dy[:,None]/scale).clip(-30,30)
    # Where live paint brackets a hole, connect its two observed ends.
    # Straight ground lines project to straight image lines on the chase camera.
    observed,found=paint_centers(live,visible,area,True)
    anchors=np.flatnonzero(found)
    for top,bottom in zip(anchors[:-1],anchors[1:]):
        if not 4<bottom-top<90:continue
        inside=use[(use>top)&(use<bottom)]
        if len(inside)<2:continue
        target_x=np.interp(inside,[top,bottom],observed[[top,bottom]])
        dx=target_x-peak[inside]
        segment=np.arange(top+1,bottom)
        lane_dx[segment]=np.interp(segment,inside,dx).clip(-30,30)[:,None]
    falloff=np.clip((10-xy[:,:,1])/3,0,1)*np.clip((1.75-abs(lateral-target))/.7,0,1)
    gap=cv2.distanceTransform(np.uint8(~visible),cv2.DIST_L2,3)
    weight=ground*np.clip((station-17)/2,0,1)*falloff*np.clip(gap/2,0,1)
    mx=(PX_X-lane_dx*weight).astype("f")
    return cv2.remap(history,mx,PX_Y,cv2.INTER_LINEAR),cv2.remap(support.astype("f"),mx,PX_Y,cv2.INTER_LINEAR)>.999


def run(probe):
    cv2.setNumThreads(2)
    points,ground=screen_surface()
    xy=points[:,:,:2]
    body=ground&(np.abs(xy[:,:,0])<=.96)&(np.abs(xy[:,:,1])<=2.35)
    contours=cv2.findContours(body.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    poses,sources=history_inputs()
    confirmed_road=RoadHistory()
    pillar_samples=[]
    header=road.label_canvas(1280,40,[(12,6,"현재 영상 + 이전 관측",20,(238,242,242)),(650,6,"과거 픽셀을 사용한 위치",20,(238,242,242))])
    foot=road.label_canvas(1280,40,[(12,6,"흰 윤곽 · 자차 추정 범위",16,(238,242,242)),(650,6,"청록 · 노면 투영     주황 · 먼 배경 투영",16,(238,242,242))])
    dest=ROOT/"hw4_registered_history_5s.mp4"
    proc=None if probe else writer(dest,"1280x440")
    records=[]
    checks={"yellow":[],"white":[]}
    try:
        for i,(s,live,count,_) in enumerate(live_frames(points)):
            if probe and i not in (8,45,78):continue
            pos,rot=poses[s]
            world=xy@rot.T+pos
            if s>=444:
                marks=pillar_paint("left_pillar",s)
                if len(marks)>=3:pillar_samples.append(np.median(road_coords(PILLAR_MODEL,s,marks)[:,1]))
            missing=(count==0)&~body
            upper=(PX_X<320)&(PX_Y<180)
            selection=cv2.dilate(missing.astype(np.uint8),np.ones((43,43),np.uint8)).astype(bool)
            station,lateral=(world@AX.T).transpose(2,0,1)
            selection|=ground&(station>17)&((abs(lateral-DL)<1.15)|(abs(lateral-YL)<1.15))
            history,support=gather(s,points,selection,poses,sources)
            history,support=match_boundary(history,support,live,count>0)
            adjusted,support,metrics=align_lanes(history,support,live,count>0,world,ground)
            adjusted=match_exposure(adjusted,support,live,count>0)
            if len(pillar_samples)>=3:
                adjusted,support=near_yellow(adjusted,support,world,xy,ground,np.median(pillar_samples[-15:]),live,count>0)
            # The two-exposure front-only atlas retains sharp white paint on
            # the home lane, while the wider multi-camera pass handles holes.
            white_band=missing&ground&(abs(lateral-DL)<1.05)&(station>16)
            trusted=confirmed_road.fill(adjusted,world,white_band,s)
            support|=trusted
            for name,val in metrics.items():checks[name].extend(val.tolist())
            fill=missing&support
            result=live.copy()
            result[fill]=adjusted[fill]
            assert np.array_equal(result[~missing],live[~missing])
            status=cv2.cvtColor(cv2.cvtColor(live,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
            status[fill&ground]=(165,211,59)
            status[fill&~ground]=(71,158,236)
            for panel in (result,status):cv2.drawContours(panel,contours,-1,(226,230,230),1,cv2.LINE_AA)
            frame=np.vstack((header,np.hstack((result,status)),foot))
            if proc:proc.stdin.write(frame.tobytes())
            if i==45:
                assert cv2.imwrite(str(road.DST/"registered_history_mid.jpg"),frame)
            near=ground&(abs(xy[:,:,0])<=10)&(xy[:,:,1]>=4)&(xy[:,:,1]<=18)
            records.append([i,int((missing&upper).sum()),int((fill&upper).sum()),int((missing&near).sum()),int((fill&near).sum())])
            if i%3==0:confirmed_road.observe(s)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():raise RuntimeError("encoding failed")
    stats={k:{"rows":len(v),"median_before_after_px":np.median(v,axis=0).tolist()} for k,v in checks.items() if v}
    print("mid",next(row for row in records if row[0]==45),"total",np.sum(records,axis=0),"lanes",stats,flush=True)
    if not probe:
        (road.DST/"registered_history_metrics.json").write_text(json.dumps(dict(frames=records,lanes=stats),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--probe",action="store_true")
    run(parser.parse_args().probe)
