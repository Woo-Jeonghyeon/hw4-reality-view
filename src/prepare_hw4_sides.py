"""Decode the same exposures with more texture detail and estimate pillar depth per exposure."""
import csv
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parent/"tesla_hw4"
WORK=ROOT/"side_reconstruction"
PILLARS=("left_pillar","right_pillar")


def main():
    with (ROOT/"chase_frame_map.csv").open() as f:
        indices={(r["camera"],int(r["frame_seq_no"])):int(r["frame_index"]) for r in csv.DictReader(f)}
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    s=ort.InferenceSession(str(ROOT/"models/depth_v2_small_int8.onnx"),opt,providers=["CPUExecutionProvider"])
    mean=np.array([.485,.456,.406],dtype="f")
    std=np.array([.229,.224,.225],dtype="f")
    # First prepare representative frames for the rendering and depth controls.
    for sample in (True,False):
        for cam in ("front",*PILLARS,"left_repeater","right_repeater"):
            folder=WORK/"observations"/cam
            folder.mkdir(parents=True,exist_ok=True)
            cap=cv2.VideoCapture(str(ROOT/"videos/clip_00"/f"{cam}.mp4"))
            next_idx=-1
            for seq in range(372,552,2):
                if sample and seq not in (372,416,462,506,550):continue
                idx=indices.get((cam,seq))
                if idx is None:continue
                jpg=folder/f"{seq}.jpg"
                depth=folder/f"{seq}.npy"
                if jpg.exists() and (cam not in PILLARS or depth.exists()):continue
                if next_idx<0 or idx-next_idx>4:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
                    next_idx=idx
                while next_idx<idx:
                    if not cap.grab():raise EOFError(cam)
                    next_idx+=1
                ok,pic=cap.read()
                if not ok:raise EOFError(cam)
                next_idx+=1
                texture=cv2.resize(pic,(1448,938),interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(jpg),texture,[cv2.IMWRITE_JPEG_QUALITY,94]):raise IOError(jpg)
                if cam in PILLARS:
                    img=cv2.resize(texture,(448,280),interpolation=cv2.INTER_AREA)[:,:,::-1].astype("f")/255
                    q=s.run(None,{s.get_inputs()[0].name:((img-mean)/std).transpose(2,0,1)[None]})[0].squeeze()
                    np.save(depth,q.astype("float16"))
            cap.release()
            print("Ready",cam,"samples" if sample else "all frames",flush=True)


if __name__=="__main__":
    cv2.setNumThreads(2)
    main()
