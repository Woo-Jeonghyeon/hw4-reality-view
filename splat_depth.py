"""Decode the exact shared HW4 interval and cache sparse monocular depth keys."""
from pathlib import Path
import csv
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent / "tesla_hw4"
CACHE = ROOT / "gaussian_scene" / "observations"
CAMS = ("front", "left_pillar", "right_pillar", "left_repeater", "right_repeater")
START = 372
SEQS = list(range(START, 552, 2))


def main():
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    session = ort.InferenceSession(str(ROOT/"models"/"depth_v2_small_int8.onnx"), opt)
    with (ROOT/"chase_frame_map.csv").open() as f:
        lookup = {(r["camera"],int(r["frame_seq_no"])):int(r["frame_index"])
                  for r in csv.DictReader(f)}
    for cam in CAMS:
        folder = CACHE / cam
        folder.mkdir(parents=True,exist_ok=True)
        cap = cv2.VideoCapture(str(ROOT/"videos"/"clip_00"/(cam+".mp4")))
        pos = lookup[cam, START]
        cap.set(cv2.CAP_PROP_POS_FRAMES,pos)
        for i,seq in enumerate(SEQS):
            target = lookup.get((cam, seq))
            if target is None:
                continue
            while pos < target:
                if not cap.grab(): raise EOFError(cam)
                pos += 1
            ok, pic = cap.read()
            if not ok: raise EOFError(cam)
            pos += 1
            rgb = cv2.resize(pic,(640,416),interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(folder/f"{seq}.jpg"),rgb,[cv2.IMWRITE_JPEG_QUALITY,94])
            if i % 5 == 0 or i == len(SEQS)-1:
                inp=cv2.cvtColor(cv2.resize(rgb,(350,224)),cv2.COLOR_BGR2RGB).astype("f")/255
                inp=(inp-np.array([.485,.456,.406],"f"))/np.array([.229,.224,.225],"f")
                d=session.run(None,{session.get_inputs()[0].name:inp.transpose(2,0,1)[None]})[0].squeeze()
                np.save(folder/f"{seq}.npy",d.astype("float16"))
        cap.release()
        print("Depth estimates ready:",cam,flush=True)


if __name__=="__main__":
    main()
