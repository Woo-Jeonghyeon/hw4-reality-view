"""Compare the same exposures with and without the left pillar road image."""
import argparse
import json
import cv2
import numpy as np
import check_hw4_road_pixels as road
from fit_hw4_gaussians import ROOT, SEQS
from pickup_track import BOXES, CAMERAS
from render_hw4_sides import writer
from stabilize_hw4_vertical import image_motion

LEFT="left_pillar"
RIGHT="right_pillar"
CAMS=(LEFT,"front",RIGHT)
BG=(35,38,39)
EXTRA=("left_repeater","right_repeater","back")

def rear_projection(cam,points,seq,yellow_fit,right_fit,model=None):
    pos,rot=road.POSES[seq]
    local=points[:,:,:2]
    if cam=="left_repeater" and yellow_fit is not None:
        along=local@(road.AX[0]@rot)+pos@road.AX[0]
        start,end=yellow_fit["fade_station_m"]
        offset=yellow_fit["lateral_offset_m"]*np.clip((along-start)/(end-start),0,1)
        points=points.copy()
        points[:,:,:2]-=offset[:,:,None]*(road.AX[1]@rot)
    if cam=="right_repeater" and right_fit is not None:
        axes=road.AX@rot
        station,lateral=(local@axes.T+pos@road.AX.T).transpose(2,0,1)
        a,b,c,d=right_fit["station_limits_m"]
        inner,outer=right_fit["lateral_full_fade_m"]
        from_lane=np.abs(lateral-right_fit["lateral_center_m"])
        weight=np.clip(np.minimum((station-a)/(b-a),(d-station)/(d-c)),0,1)
        weight*=np.clip((outer-from_lane)/(outer-inner),0,1)
        points=points.copy()
        points[:,:,:2]-=weight[:,:,None]*(np.asarray(right_fit["offset_m"])@axes)
    return road.project(CAMERAS[cam] if model is None else model,points)

def add_rear_views(frame,used,s,local,visible,yellow_fit=None,right_fit=None,alignment_seq=None,right_alignment_seq=None,source_photo=None,projections=None):
    points=np.dstack((local,np.zeros(local.shape[:2])))
    counts=[]
    for cam in EXTRA:
        ref=right_alignment_seq if cam=="right_repeater" and right_alignment_seq is not None else alignment_seq
        uv,z=(projections[cam] if projections is not None else
              rear_projection(cam,points,s if ref is None else ref,yellow_fit,right_fit))
        u,v=uv.transpose(2,0,1)
        if cam=="back":
            image=source_photo(cam,s) if source_photo else cv2.imread(str(ROOT/"pickup/back"/f"{s}.jpg"))
            if image is None:raise OSError(("back",s))
            # The lower fisheye border curves upward toward both corners.
            valid=(u>40)&(u<600)&(v>158)&(v<330-.00094*(u-320)**2)
        else:
            image=(source_photo or road.photo)(cam,s)
            # Skip the visible bodywork at the inner edge and far traffic.
            lo,hi=(52,626) if cam=="left_repeater" else (14,588)
            valid=(u>lo)&(u<hi)&(v>298)&(v<405)
            if cam=="left_repeater":
                boxes=np.array(BOXES[cam])
                if boxes[0,0]<=s<=boxes[-1,0]:
                    l,t,r,b=[np.interp(s,boxes[:,0],a)/.5625 for a in boxes[:,1:].T]
                    valid&=~((u>=l-8)&(u<=r+8)&(v>=t-6)&(v<=b+8))
        add=valid&visible&(z>.25)&~used
        if np.any(add):
            color=cv2.remap(image,((u+.5)*image.shape[1]/640-.5).astype('f'),
                            ((v+.5)*image.shape[0]/416-.5).astype('f'),cv2.INTER_LINEAR)
            frame[add]=color[add]
            used|=add
        counts.append(int(add.sum()))
    return counts

def stabilize(image,shift):
    return cv2.warpAffine(image,np.float32([[1,0,0],[0,1,-shift*image.shape[0]/416]]),
                          (image.shape[1],image.shape[0]),borderMode=cv2.BORDER_REPLICATE)

def left_road(s,world,image,dy):
    pos,rot=road.POSES[s];local=(world-pos)@rot
    uv,z=road.project(road.MODELS[LEFT],np.dstack((local,np.zeros(local.shape[:2]))))
    u,v=uv.transpose(2,0,1)
    road_y=world@road.AX[1]
    valid=(z>1.2)&(u>12)&(u<626)&(v>249)&(v<395)&(road_y>-13)&(road_y<15.4)&(np.linalg.norm(local,axis=2)<29)
    # Keep foreground vehicles from being laid out on the road. These conservative
    # source rectangles follow the pickup and the sedan in this five-second clip.
    raw_v=v+dy
    rects=np.array(BOXES[LEFT])
    if rects[0,0]<=s<=rects[-1,0]:
        l,t,r,b=[np.interp(s,rects[:,0],x)/.5625 for x in rects[:,1:].T]
        valid&=~((u>=l-8)&(u<=r+8)&(raw_v>=t-6)&(raw_v<=b+8))
    sedan=np.array([[372,358,360],[390,336,360],[402,318,360],[414,300,360],[422,283,360],
                    [430,244,360],[442,139,308],[450,61,241],[462,0,64],[470,0,0]])
    if s<470:
        l,r=[np.interp(s,sedan[:,0],x)/.5625 for x in sedan[:,1:].T]
        valid&=~((u>=l-8)&(u<=r+8)&(raw_v<316))
    rgb=cv2.remap(image,((u+.5)*image.shape[1]/640-.5).astype('f'),
                  ((v+.5)*image.shape[0]/416-.5).astype('f'),cv2.INTER_LINEAR)
    return rgb,valid

def run(raw_chase=False,six=False,yellow=False,right_dash=False,lock_final=False,right_middle=False,
        sequences=SEQS,source_photo=None,output=None):
    cv2.setNumThreads(2)
    road.MODELS[LEFT]=np.array(json.loads((ROOT/"road_pass/side_road_projection.json").read_text())[LEFT]["model"])
    road.MODELS[RIGHT]=np.array(json.loads((road.DST/"measurements.json").read_text())["local_right_model"])
    shifts={} if raw_chase else {c:image_motion(c)[0] for c in CAMS}
    w,h=640,360
    y,x=np.indices((h,w),dtype="f")
    sensor=np.stack(((x-(w-1)*.5)/(737*w/1152),((h-1)*.5-y)/(737*w/1152),np.ones_like(x)),axis=-1)
    light=(239,242,242)
    top=road.label_canvas(1280,44,[(14,6,"왼쪽 필러 원본",21,light),(654,6,"왼쪽 필러 상하 흔들림 보정",21,light)])
    mid=road.label_canvas(1280,44,[(14,6,"기존 2대 · 전방 + 오른쪽 필러",20,light),(654,6,"현재 3대 · 전방 + 왼쪽·오른쪽 필러",20,light)])
    foot=road.label_canvas(1280,38,[(14,6,"같은 시각의 노면만 표시   ·   회색은 사용 가능한 픽셀이 없는 곳",16,(207,218,220))])
    path=ROOT/("hw4_6cam_raw_motion_5s.mp4" if six else "hw4_3cam_raw_motion_5s.mp4" if raw_chase else "hw4_left_pillar_3cam_5s.mp4")
    yellow_fit=None
    if yellow:
        yellow_fit=json.loads((road.DST/"left_yellow_alignment.json").read_text())
        path=ROOT/"hw4_6cam_left_yellow_5s.mp4"
    right_fit=None
    if right_dash:
        right_fit=json.loads((road.DST/"right_repeater_alignment.json").read_text())
        path=ROOT/"hw4_6cam_both_repeaters_5s.mp4"
    alignment_seq=int(SEQS[-1]) if lock_final else None
    if lock_final:
        path=ROOT/"hw4_6cam_final_alignment_fixed_5s.mp4"
    right_alignment_seq=int(SEQS[len(SEQS)//2]) if right_middle else None
    if right_middle:
        path=ROOT/"hw4_6cam_right_middle_fixed_5s.mp4"
    proc=writer(output or path,"640x360" if raw_chase else "1280x758")
    counts=[]
    extras=[]
    try:
        for i,ss in enumerate(sequences):
            s=int(ss);eye,V=road.camera(len(SEQS)-1 if lock_final else i);ray=sensor@V
            depth=eye[2]/np.maximum(.001,-ray[:,:,2]);pos,rot=road.POSES[s]
            world=(eye[:2]+ray[:,:,:2]*depth[:,:,None])@rot.T+pos
            src={c:(source_photo or road.photo)(c,s) for c in CAMS}
            left_shift=0.0
            if not raw_chase:
                src={c:stabilize(src[c],shifts[c][i]) for c in CAMS}
                left_shift=shifts[LEFT][i]
            def strip(im):return cv2.resize(im,(640,416),interpolation=cv2.INTER_AREA)[64:336]
            two=np.full((h,w,3),BG,np.uint8)
            used=np.zeros((h,w),bool)
            for c in (RIGHT,"front"):
                col,score=road.road_photo(c,s,world,source_image=src[c]);ok=(score>.018)&(depth<60)
                two[ok]=col[ok];used|=ok
            three=two.copy()
            col,valid=left_road(s,world,src[LEFT],left_shift)
            add=valid&(depth<60)&~used
            three[add]=col[add]
            counts.append([int(used.sum()),int(add.sum())])
            if six:
                local=eye[:2]+ray[:,:,:2]*depth[:,:,None]
                extras.append(add_rear_views(three,used|add,s,local,depth<60,yellow_fit,right_fit,alignment_seq,right_alignment_seq,source_photo))
            frame=three if raw_chase else np.vstack((top,np.hstack((strip(road.photo(LEFT,s)),strip(src[LEFT]))),mid,np.hstack((two,three)),foot))
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():raise RuntimeError("encoding failed")
    counts=np.array(counts);print("frames with added coverage",np.count_nonzero(counts[:,1]),flush=True)
    print("median added pixels",np.median(counts[:,1]),"relative total gain",counts[:,1].sum()/counts[:,0].sum())
    if six:
        totals=np.sum(extras,axis=0)
        print("additional pixel-frames",dict(zip(EXTRA,totals.tolist())),"gain vs three",totals.sum()/counts.sum())
def extend_right_middle():
    import subprocess
    import tempfile
    from pathlib import Path
    import imageio_ffmpeg
    from hw4_frame_tracking import Reader
    from validate_hw4_next20_yellow import read_metadata
    import duckdb

    archive=ROOT/"삭제해도_되는_영상"/"hw4_6cam_right_middle_fixed_5s.mp4"
    output=ROOT/"hw4_6cam_right_middle_fixed_20s.mp4"
    poses=read_metadata()[0]
    for seq in SEQS:
        for a,b in zip(road.POSES[int(seq)],poses[int(seq)]):
            np.testing.assert_allclose(a,b,atol=1e-7)
    tail=range(int(SEQS[-1])+2,int(SEQS[0])+720,2)
    road.POSES.update({s:poses[s] for s in tail})
    rows=duckdb.sql("select camera,frame_seq_no,frame_index from read_parquet(?) where clip_id='clip_00' and frame_seq_no between ? and ?",
                    params=[str(ROOT/"data/camera_frames.parquet"),tail[0],tail[-1]]).fetchall()
    readers={c:Reader(c,{s:i for cam,s,i in rows if cam==c}) for c in (*CAMS,*EXTRA)}
    def source(cam,seq):
        size=(800,520) if cam=="back" else (1448,938)
        return cv2.resize(readers[cam].read_native(seq),size,interpolation=cv2.INTER_AREA)

    try:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            tmp=Path(tmp)
            run(True,True,True,True,True,True,sequences=tail,source_photo=source,output=tmp/"tail.mp4")
            listing=tmp/"parts.txt"
            listing.write_text("file '"+archive.as_posix()+"'\nduration 5.0\nfile 'tail.mp4'\n",encoding="utf-8")
            result=tmp/"result.mp4"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-f","concat","-safe","0","-i",str(listing),
                            "-c","copy","-movflags","+faststart",str(result)],check=True)
            result.replace(output)
    finally:
        for reader in readers.values():
            reader.cap.release()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw-chase",action="store_true",help="Project the three original exposures without vertical stabilization.")
    parser.add_argument("--six",action="store_true",help="Add both repeaters and rear camera to the unstabilized chase view.")
    parser.add_argument("--left-yellow",action="store_true",help="Use the left repeater median-stripe alignment in the six-camera view.")
    parser.add_argument("--both-repeaters",action="store_true",help="Use left median and right lane-divider road alignments.")
    parser.add_argument("--lock-final",action="store_true",help="Use the final chase viewpoint and repeater mappings for the entire clip.")
    parser.add_argument("--right-middle",action="store_true",help="Keep the final locked view with the right repeater fixed at the clip midpoint.")
    parser.add_argument("--extend-right-middle",action="store_true",help="Extend the archived right-middle calibration clip to twenty seconds.")
    args=parser.parse_args()
    if args.extend_right_middle:
        extend_right_middle()
        raise SystemExit
    lock=args.lock_final or args.right_middle
    both=args.both_repeaters or lock
    yellow=args.left_yellow or both
    six=args.six or yellow
    run(args.raw_chase or six,six,yellow,both,lock,args.right_middle)
