"""Synchronized, rectified views for the frozen HW4 and PandaSet comparison."""
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

BASE = Path(__file__).resolve().parent
if (BASE / ".gs_runtime").is_dir():
    sys.path.insert(0, str(BASE / ".gs_runtime"))

import cv2
import duckdb
import numpy as np
from scipy.spatial.transform import Rotation
from calibrate_hw4_road import basis, trajectory

HW = BASE / "tesla_hw4"
PANDA = BASE / "pandaset_001" / "camera"
W, H = 320, 180
UV = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).astype("f")
CENTER = np.array([(W-1)/2, (H-1)/2], "f")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class View:
    eye: np.ndarray
    axes: np.ndarray  # rows: right, down, forward
    focal: float
    ground_z: float
    center: np.ndarray = field(default_factory=lambda: CENTER)

    def project(self, xyz):
        q = (xyz-self.eye) @ self.axes.T
        return self.center + self.focal*q[:, :2]/np.maximum(.01, q[:, 2:]), q[:, 2]

    def rays(self, pixels):
        return np.concatenate(((pixels-self.center)/self.focal,
                               np.ones((*pixels.shape[:-1], 1))), axis=-1) @ self.axes


class Drive:
    def __init__(self, name, *, hw4_models=None, hw4_image_scale=1):
        self.name = name
        self.panda = name == "pandaset_001"
        self.image_scale=1 if self.panda else hw4_image_scale
        self.center=(CENTER+.5)*self.image_scale-.5
        self.uv=UV if self.image_scale==1 else np.stack(np.meshgrid(
            np.arange(W*self.image_scale),np.arange(H*self.image_scale)),-1).astype("f")
        self.caps, self.index, self.maps = {}, {}, {}
        if self.panda:
            self.cams = sorted(x.name for x in PANDA.iterdir() if x.is_dir())
            self.front = "front_camera"
            self.times = {c: np.array(load(PANDA/c/"timestamps.json")) for c in self.cams}
            self.pose = {c: load(PANDA/c/"poses.json") for c in self.cams}
            self.ids = list(range(50))
            self.fps, self.step = 10, 5
            for c in self.cams:
                intr = load(PANDA/c/"intrinsics.json")
                f = intr["fx"]*W/1920
                xy = (UV-CENTER)/f
                uv = xy*[intr["fx"], intr["fy"]] + [intr["cx"], intr["cy"]]
                self.maps[c] = (f, uv.astype("f"))
        else:
            self.front = "front"
            from hw4_fixed_calibration import physical_models
            self.models = hw4_models if hw4_models is not None else physical_models()
            self.cams = sorted(self.models)
            self.fps, self.step = 36, 18
            start = {"hw4_reference":372, "hw4_unseen_segment":1404}[name]
            self.ids = list(range(start,start+720))
            rows = duckdb.connect().execute("select camera,frame_seq_no,frame_index from read_parquet(?) where clip_id='clip_00'",
                                            [str(HW/"data/camera_frames.parquet")]).fetchall()
            tele = duckdb.connect().execute("select frame_seq_no,vehicle_speed_mps,heading_change_deg from read_parquet(?) where clip_id='clip_00' order by frame_seq_no",
                                            [str(HW/"data/telemetry.parquet")]).fetchnumpy()
            self.first, self.pos, self.yaw = trajectory(tele,1)
            for c,p in self.models.items():
                self.index[c] = {s:i for cam,s,i in rows if cam==c}
                self.caps[c] = cv2.VideoCapture(str(HW/"videos"/"clip_00"/(c+".mp4")))
                f = max(114., .49*p[0])*self.image_scale
                xy = (self.uv-self.center)/f
                radial = 2/(1+np.sqrt(np.maximum(.01,1+4*p[5]*(xy**2).sum(-1))))
                uv=np.array([319.5,207.5])+p[0]*xy*radial[...,None]
                self.maps[c] = f,((uv+.5)*self.image_scale-.5).astype("f")

    def view(self,c,s):
        if self.panda:
            row = self.pose[c][s]
            q = row["heading"]
            axes = Rotation.from_quat([q[k] for k in "xyzw"]).as_matrix().T
            eye = np.array([row["position"][k] for k in "xyz"])
            ground = self.pose[self.front][s]["position"]["z"]-1.80
        else:
            p = self.models[c]
            rot = self.world_axes(s)
            eye = np.r_[self.pos[s-self.first],0] + rot @ [*p[6:8],p[4]]
            axes = basis(*p[1:4]) @ rot.T
            ground = 0.
        return View(eye,axes,self.maps[c][0],ground,self.center)

    def world_axes(self,s):
        if self.panda:
            forward = self.view(self.front,s).axes[2].copy()
            forward[2]=0
            forward/=np.linalg.norm(forward)
            return np.column_stack((np.cross(forward,[0,0,1]),forward,[0,0,1]))
        a=self.yaw[s-self.first]
        return np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]])

    def chase(self,s):
        rot=self.world_axes(s)
        if self.panda:
            front=self.view(self.front,s)
            origin=front.eye.copy()
            origin[2]=front.ground_z
        else:
            origin=np.r_[self.pos[s-self.first],0]
        eye=origin+rot@[.66,-7.7,3.77]
        aim=origin+rot@[0,6.8,.54]
        return eye,aim,origin,rot

    def frame(self,c,s):
        if self.panda:
            raw=cv2.imread(str(PANDA/c/f"{s:02d}.jpg"))
        else:
            k=self.index[c].get(s)
            if k is None:
                return None
            cap=self.caps[c]
            pos=int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if pos>k or k-pos>30:
                cap.set(cv2.CAP_PROP_POS_FRAMES,k)
            else:
                for _ in range(k-pos):
                    cap.grab()
            ok,raw=cap.read()
            if not ok:
                raise OSError((c,s))
            raw=cv2.resize(raw,(640*self.image_scale,416*self.image_scale),interpolation=cv2.INTER_AREA)
        if raw is None:
            raise OSError((c,s))
        uv=self.maps[c][1]
        return cv2.remap(raw,uv,None,cv2.INTER_LINEAR)

    def close(self):
        for cap in self.caps.values():
            cap.release()
