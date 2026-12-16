"""Train from six raw cameras with the registered 20 s road video's calibration."""
import argparse
import hashlib
import json
import subprocess
from gs_drive_inputs import Drive, HW, H, W, UV, load
import cv2
import numpy as np
import imageio_ffmpeg
import moderngl
from PIL import Image, ImageDraw, ImageFont
from compare_drive_gaussians import initial, fit_group, observed, session, chase_view, write_csv
from gaussian_view import Renderer, WIDTH, HEIGHT
from measure_drive_markings import paint
from render_hw4_full_overlap import road, rear_projection, SEQS
from pickup_track import CAMERAS, project
from validate_hw4_next20_yellow import read_metadata
from render_hw4_surface_locked import EYE, VIEW
from render_hw4_chase_ego_left42 import outlines
from hw4_fixed_calibration import PROFILE, ROAD, physical_models, original_floor_xy
from hw4_approved_road import CONFIG, IDENTITY, camera_from_ground, ground_from_camera, ground_support

DEST=HW/"gs_drive_comparison"/"hw4_final_calibration_20s"
PREVIOUS_VIDEO=DEST/"hw4_reference_vs_final_calibration_gs_20s.mp4"
DENSE_VIDEO=DEST.with_name(DEST.name+"_2px")/"hw4_gs_5px_vs_2px_20s.mp4"
RESOLUTION_VIDEO="hw4_gs_320_vs_640_20s.mp4"
BASELINE=HW/PROFILE["reference_video"]
TRAJECTORY=HW/"gs_drive_comparison/hw4_colmap_rig_20s/trajectory.csv"
APPROVED=HW/"gs_drive_comparison"/"hw4_approved_ground_20s"


class FinalDrive(Drive):
    def __init__(self,image_scale=1,*,legacy_ground=False):
        self.legacy_ground=legacy_ground
        models=physical_models()
        if not legacy_ground:
            if hashlib.sha256(TRAJECTORY.read_bytes()).hexdigest()!=CONFIG['inputs']['trajectory.csv']:
                raise ValueError("COLMAP trajectory differs from the approved 20 s calibration")
            trajectory=np.loadtxt(TRAJECTORY,delimiter=',',skiprows=1)
        super().__init__("hw4_reference",hw4_models=models,hw4_image_scale=image_scale)
        if legacy_ground:
            # Only for replaying the original point groups and their provenance.
            self.road_models={c:np.array(m) for c,m in ROAD["base_models"].items()}
            poses,angles,_=read_metadata()
            for s in self.ids:
                self.pos[s-self.first]=poses[s][0]
                self.yaw[s-self.first]=np.deg2rad(angles[s])
            self.left_fit=ROAD["left_repeater_alignment"]
            self.right_fit=ROAD["right_repeater_alignment"]
            road.MODELS["right_pillar"]=np.asarray(ROAD["local_right_model"])
            self.ref=ROAD["repeater_reference"].copy()
            self.floor_cams={c for c in self.cams if c in self.ref or c=="right_pillar"
                             or any(ROAD["offset_px"][c]) or not np.array_equal(models[c],self.road_models[c])}
        else:
            self.road_models={c:m.copy() for c,m in models.items()}
            self.floor_cams={c for c in self.cams if CONFIG["adjustments"][c] is not None}
            np.testing.assert_array_equal(trajectory[:,0],self.ids[::2])
            ix=np.asarray(self.ids)-self.first
            for axis in (0,1):
                self.pos[ix,axis]=np.interp(self.ids,trajectory[:,0],trajectory[:,4+axis])
            self.yaw[ix]=np.interp(self.ids,trajectory[:,0],np.unwrap(trajectory[:,6]))
        for s in self.ids[::2]:
            eye,aim,origin,rot=self.chase(s)
            view,_=chase_view(self,s)
            np.testing.assert_allclose((eye-origin)@rot,EYE,atol=1e-7)
            np.testing.assert_allclose(view.axes@rot,VIEW*[ [1],[-1],[1] ],atol=1e-7)

    def floor_uv(self,cam,s,local):
        if not self.legacy_ground:
            xy=camera_from_ground(cam,local)
            return project(self.models[cam],np.c_[xy,np.zeros(len(xy))])[0]
        local=original_floor_xy(cam,local)
        p=np.c_[local,np.zeros(len(local))][:,None,:]
        if cam=="right_pillar":
            rot=self.world_axes(s)[:2,:2]
            world=local@rot.T+self.pos[s-self.first]
            return road.road_projection(cam,p,world[:,None,:])[0][:,0]
        if cam in self.ref:
            return rear_projection(cam,p,self.ref[cam],self.left_fit,self.right_fit,
                                   model=self.road_models[cam])[0][:,0]
        return project(self.road_models[cam],p)[0][:,0]

    def _approved_ground(self,cam,s,seed,fitted):
        # The seed already uses the physical rig, so only apply the approved
        # plane transform. Never re-apply the old camera shifts to a new fit.
        idx=np.flatnonzero(abs(seed[:,2])<1e-5)
        rot=self.world_axes(s)[:2,:2]
        origin=self.pos[s-self.first]
        xy=(fitted[idx,:2]-origin)@rot
        uv,z=project(self.models[cam],np.c_[xy,np.zeros(len(xy))])
        ok=ground_support(cam,uv,z,np.linalg.norm(xy,axis=1))
        idx=idx[ok]
        if not len(idx):
            return fitted,0,0,0.
        x=xy[ok]
        def warp(q):
            return ground_from_camera(cam,q)
        target=warp(x)
        jac=np.stack([(warp(x+h)-warp(x-h))/.01 for h in ([.005,0],[0,.005])],axis=2)
        sv=np.linalg.svd(jac,compute_uv=False)
        world=(target@rot.T+origin).astype(fitted.dtype)
        err=np.linalg.norm(self.floor_uv(cam,s,(world-origin)@rot)-uv[ok],axis=1)
        good=(sv[:,0]<3)&(sv[:,1]>.25)&(np.linalg.det(jac)>0)&(err<.02)
        ii=idx[good]
        fitted[ii,:2]=world[good]
        for k in (3,6):
            axis=fitted[ii,k:k+2]@rot
            fitted[ii,k:k+2]=(jac[good]@axis[:,:,None])[:,:,0]@rot.T
        # Unsupported samples keep their physical coordinates and their index.
        return fitted,len(ii),0,float(np.max(err[good],initial=0))

    def register_ground(self,cam,s,seed,fitted):
        if cam not in self.floor_cams:
            return fitted,0,0,0.
        if not self.legacy_ground:
            return self._approved_ground(cam,s,seed,fitted)
        # The reference's spatially tapered adjustments apply to road points.
        # Transport only floor Gaussians and their tangent vectors, never RGB
        # from the rendered road or a neighbouring screen pixel.
        idx=np.flatnonzero(abs(seed[:,2])<1e-5)
        if not len(idx):
            return fitted,0,0,0.
        rot=self.world_axes(s)[:2,:2]
        origin=self.pos[s-self.first]
        local=(fitted[idx,:2]-origin)@rot
        def rigid(x):
            return project(self.models[cam],np.c_[x,np.zeros(len(x))])[0]
        target=rigid(local)
        x=local.copy()
        def jac(fun,xy):
            return np.stack([(fun(xy+v)-fun(xy-v))/.02 for v in ([.01,0],[0,.01])],axis=2)
        def adjusted(q):
            return self.floor_uv(cam,s,q)
        for _ in range(12):
            diff=target-adjusted(x)
            if np.max(np.linalg.norm(diff,axis=1))<.015:
                break
            inv=np.linalg.pinv(jac(adjusted,x))
            step=(inv@diff[:,:,None])[:,:,0]
            x+=step/np.maximum(1,np.linalg.norm(step,axis=1,keepdims=True)/1.5)
        residual=np.linalg.norm(target-adjusted(x),axis=1)
        ok=np.isfinite(residual)&(residual<.15)
        ii=idx[ok]
        fitted[ii,:2]=x[ok]@rot.T+origin
        transform=np.linalg.pinv(jac(adjusted,x[ok]))@jac(rigid,local[ok])
        for k in (3,6):
            tangent=fitted[ii,k:k+2]@rot
            fitted[ii,k:k+2]=(transform@tangent[:,:,None])[:,:,0]@rot.T
        keep=np.ones(len(fitted),bool)
        keep[idx[~ok]]=False
        return fitted[keep],int(ok.sum()),int((~ok).sum()),float(np.max(residual[ok],initial=0))


def train(drive,step=5,*,output=None,on_group=None):
    output=output or (DEST if drive.legacy_ground else approved_output(step))
    output.mkdir(exist_ok=True,parents=True)
    depth=session("depth_v2_small_int8.onnx")
    detector=session("yolov8n-seg.onnx")
    rng=np.random.default_rng(9021)
    previous={}
    groups=[]
    counts=[]
    records=[]
    for s in drive.ids[::drive.step]:
        for cam in drive.cams:
            im=drive.frame(cam,s)
            if im is None:
                continue
            view=drive.view(cam,s)
            mask,_=observed(detector,im)
            seed=initial(view,im,mask,depth,step,drive.uv)
            sample=(view,im,mask)
            if seed is not None:
                result=fit_group(seed,[sample,previous[cam]] if cam in previous else [sample],rng,step)
                result,n,rejected,err=drive.register_ground(cam,s,seed,result)
                if on_group is not None:
                    on_group(s,seed,result,view,mask,im,rejected)
                groups.append(result)
                records.append(dict(frame=s,camera=cam,splats=len(result),road_inverse_checked=n,
                                    rejected=rejected,max_source_reprojection_px=err))
            previous[cam]=sample
        counts.append(sum(len(g) for g in groups))
        if len(counts)%10==0:
            print("Keyframes",len(counts),"splats",counts[-1],flush=True)
    g=np.concatenate(groups)
    assert np.isfinite(g).all() and set(r["camera"] for r in records)==set(drive.cams)
    temp=output/"model.partial.npz"
    np.savez_compressed(temp,gaussians=g,frames=drive.ids[::drive.step],prefix_sizes=counts)
    temp.replace(output/"model.npz")
    registration=dict(
        local_right_model=road.MODELS["right_pillar"].tolist(),repeater_reference=drive.ref,
        left_repeater_alignment=drive.left_fit,right_repeater_alignment=drive.right_fit,
        reference=BASELINE.name,road_offsets_px=ROAD["offset_px"],road_horizontal_shear=ROAD.get("horizontal_shear",{})
    ) if drive.legacy_ground else dict(road_calibration=CONFIG,road_calibration_sha256=IDENTITY,
                                      trajectory_sha256=CONFIG["inputs"]["trajectory.csv"])
    (output/"calibration.json").write_text(json.dumps(dict(
        models={c:v.tolist() for c,v in drive.models.items()},**registration,
        eye=EYE.tolist(),view=VIEW.tolist(),ego_shift_m=-.42,
        image_size=[W*drive.image_scale,H*drive.image_scale],sample_step_px=step,groups=records),indent=2))


def layout(step,road_length=False):
    bg=(24,29,36)
    template=Image.new("RGB",(1280,636),bg)
    d=ImageDraw.Draw(template)
    font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",18)
    bold=ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf",22)
    labels={
        5:("기존 20초 상공뷰","같은 보정 · 원본 6대 3DGS","왼쪽 영상에 기존 노면 채우기 포함"),
        2:("3DGS · 5픽셀 간격","3DGS · 2픽셀 간격","동일한 320×180 입력 · 6개 카메라"),
        4:("320×180 · 2픽셀 간격","640×360 · 4픽셀 간격","동일한 화각 · 160×90 표본 격자"),
    }
    left,right,caption=labels[step]
    if road_length:
        left,right,caption="노면 길이 조정 전","노면 길이 조정 후","640×360 · 4픽셀 간격 · 동일한 캘리"
    if road_length=="markings":
        left,right,caption="기존 길이 조정","차선 주변 길이 제한","640×360 · 4픽셀 간격 · 동일한 캘리"
    if road_length=="coverage":
        left,right,caption="기존 차선 보호","노면 불투명도 보정","640×360 · 4픽셀 간격 · 동일한 캘리"
    d.text((10,7),left,font=bold,fill="white")
    d.text((648,7),right,font=bold,fill="white")
    for col in [0,640]:
        d.text((col+10,407),"왼쪽 노면  2×",font=font,fill="white")
        d.text((col+330,407),"오른쪽 노면  2×",font=font,fill="white")
    d.text((10,604),caption,font=font,fill=(222,229,236))
    d.text((648,604),"현재까지의 실제 관측만 사용   ·   빈 배경은 짙은 회색",font=font,fill=(222,229,236))
    return np.array(template)[:,:,::-1].copy()


def render(drive,step=5,*,road_model=None,dest=None,measure=None,comparison="road",combine=None):
    source_dir=DEST if drive.legacy_ground else approved_output(step)
    output=dest or source_dir
    cap=cv2.VideoCapture(str(BASELINE))
    seqs=drive.ids[::2]
    assert (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),cap.get(cv2.CAP_PROP_FPS),
            int(cap.get(3)),int(cap.get(4)))==(len(seqs),18.,640,360)
    if road_model is None:
        with np.load(source_dir/"model.npz") as saved:
            full=saved["gaussians"]
            keys=saved["frames"]
            counts=saved["prefix_sizes"]
    else:
        original,full,keys,counts=road_model
    assert np.array_equal(keys,drive.ids[::drive.step]) and counts[-1]==len(full)
    renderer=Renderer()
    renderer.fb.release()
    renderer.fb=renderer.ctx.simple_framebuffer((WIDTH,HEIGHT),components=4)
    renderer.ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA,
                             moderngl.ONE,moderngl.ONE_MINUS_SRC_ALPHA)
    outline=outlines()[1].astype("int32")
    ego=np.zeros((360,640),np.uint8)
    cv2.fillConvexPoly(ego,outline,1)
    yy,xx=np.indices(ego.shape)
    sides={"left":(xx<160)&(yy>=180),"right":(xx>=480)&(yy>=180)}
    lane_region=(yy>=160)&(yy<325)&(ego==0)
    base=layout(step,comparison if comparison in ("markings","coverage") else road_model is not None)
    source={2:PREVIOUS_VIDEO,4:DENSE_VIDEO}.get(step)
    previous=cv2.VideoCapture(str(source)) if source is not None and road_model is None else None
    if previous is not None:
        assert (int(previous.get(cv2.CAP_PROP_FRAME_COUNT)),previous.get(cv2.CAP_PROP_FPS))==(len(seqs),18.)
    filename={2:DENSE_VIDEO.name,4:RESOLUTION_VIDEO,5:PREVIOUS_VIDEO.name}[step]
    path=output/("hw4_lane_fragments_20s.mp4" if comparison=="coverage" else
                 "hw4_marking_preservation_20s.mp4" if comparison=="markings" else
                 "hw4_road_length_ab_20s.mp4" if road_model is not None else filename)
    tmp=path.with_suffix(".partial.mp4")
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-v","error","-f","rawvideo","-pix_fmt","bgr24",
         "-s","1280x636","-r","18","-i","-","-c:v","libx264","-crf","16","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    checks=[]
    try:
        for i,s in enumerate(seqs):
            ok,ref=cap.read()
            if not ok:
                raise EOFError(s)
            k=int(np.searchsorted(keys,s,side="right")-1)
            eye,aim,_,_=drive.chase(s)
            left=ref
            if road_model is not None:
                before=renderer.draw(original[:counts[k]],eye,aim,737,background=(.055,.063,.075))
                left=cv2.resize(before[:,:,::-1],(640,360),interpolation=cv2.INTER_AREA)
                if combine is not None:
                    near_alpha=np.frombuffer(renderer.fb.read(components=4,alignment=1),np.uint8).reshape(HEIGHT,WIDTH,4)[::-1,:,3]
            rgb=renderer.draw(full[:counts[k]],eye,aim,737,background=(.055,.063,.075))
            rgba=np.frombuffer(renderer.fb.read(components=4,alignment=1),np.uint8).reshape(HEIGHT,WIDTH,4)[::-1]
            if combine is not None:
                rgb=combine(i,before,near_alpha,rgb,rgba[:,:,3])
            gs=cv2.resize(rgb[:,:,::-1],(640,360),interpolation=cv2.INTER_AREA)
            if measure is not None:
                measure(i,ref,left,gs)
            if road_model is not None:
                cv2.polylines(left,[outline],True,(228,228,228),1,cv2.LINE_AA)
            support=cv2.resize(rgba[:,:,3],(640,360),interpolation=cv2.INTER_AREA)>=128
            row=dict(frame=s,reference_index=i,time_s=i/18,last_observed_frame=int(keys[k]))
            for side,roi in sides.items():
                row[side+"_supported"]=int((support&roi).sum())
                row[side+"_total"]=int(roi.sum())
            for color,a,b in zip(("yellow","white"),paint(ref),paint(gs)):
                target=a&lane_region
                found=b&lane_region&support
                distance=cv2.distanceTransform((~found).astype("uint8"),cv2.DIST_L2,5)
                row[color+"_reference_pixels"]=int(target.sum())
                row[color+"_within_4px"]=int((target&support&(distance<=4)).sum())
            checks.append(row)
            cv2.polylines(gs,[outline],True,(228,228,228),1,cv2.LINE_AA)
            display=base.copy()
            if previous is not None:
                ok,prior=previous.read()
                if not ok:
                    raise EOFError(s)
                left=prior[43:403,640:1280]
            for offset,im in [(0,left),(640,gs)]:
                display[43:403,offset:offset+640]=im
                windows=((143,183),(298,153)) if comparison=="coverage" else ((36,183),(444,183))
                for j,(x,y) in enumerate(windows):
                    crop=im[y:y+84,x:x+160]
                    display[433:601,offset+j*320:offset+(j+1)*320]=cv2.resize(crop,(320,168),interpolation=cv2.INTER_LINEAR)
            cv2.putText(display,f"{i/18:05.2f} s   #{s}",(1055,29),cv2.FONT_HERSHEY_SIMPLEX,.60,(226,235,242),1,cv2.LINE_AA)
            proc.stdin.write(display.tobytes())
            if i in ([126,306] if comparison=="coverage" else [36,216]):
                cv2.imwrite(str(output/f"comparison_{i//18}s.jpg"),display,[cv2.IMWRITE_JPEG_QUALITY,95])
            if i%90==0:
                print("Comparison frame",i,"/",len(seqs),flush=True)
        if cap.grab():
            raise ValueError("Extra reference frames")
    finally:
        cap.release()
        if previous is not None:
            previous.release()
        proc.stdin.close()
        status=proc.wait()
    if status:
        raise OSError("Encoding failed")
    tmp.replace(path)
    write_csv(output/"chase_measurements.csv",checks)
    totals={k:sum(r[k] for r in checks) for k in checks[0] if k not in {"frame","reference_index","time_s","last_observed_frame"}}
    print(totals,flush=True)


def approved_output(step):
    suffix={2:"_2px",4:"_640_4px",5:""}[step]
    return APPROVED.with_name(APPROVED.name+suffix)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["train","render"])
    parser.add_argument("--step",type=int,choices=[2,4,5],default=5,help="4 uses the 640x360 equal-density preset")
    args=parser.parse_args()
    # The old 4 px calibration.json contains the source camera groups needed to
    # regenerate the viewer delta. Never replace those files with a newer fit.
    DEST=approved_output(args.step)
    DEST.mkdir(exist_ok=True,parents=True)
    drive=FinalDrive(image_scale=2 if args.step==4 else 1)
    try:
        if args.stage=="train":
            train(drive,args.step)
        else:
            render(drive,args.step)
    finally:
        drive.close()
