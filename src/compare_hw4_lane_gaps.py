"""Compare visible gaps along the same elongated reference markings in each GS movie."""
import argparse
import json
from contextlib import ExitStack

from hw4_final_calibration_gs import BASELINE, DEST, DENSE_VIDEO, PREVIOUS_VIDEO, RESOLUTION_VIDEO
from measure_drive_markings import paint
import cv2
import numpy as np


def reference_lines(mask, color):
    # Outer road markings only. Score each dash independently so unpainted
    # road between two dashes is never counted as a reconstruction gap.
    x0,x1=(15,300) if color=="yellow" else (362,625)
    y0,y1=132,275
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask[y0:y1,x0:x1].astype("uint8"))
    for i in range(1,n):
        x,y,w,h,area=stats[i]
        if area<15 or max(w,h)<15:
            continue
        yy,xx=np.where(labels[y:y+h,x:x+w]==i)
        pts=np.column_stack((xx+x+x0,yy+y+y0))
        centered=pts-pts.mean(0)
        _,sv,vt=np.linalg.svd(centered,full_matrices=False)
        direction=vt[0]
        if sv[0]<4*sv[1] or abs(direction[1])<.22 or abs(direction[0])<.12:
            continue
        if (direction.prod()>0)!=(color=="white"):
            continue
        # Follow the observed centre at each position along the principal axis.
        along=centered@direction
        bins=np.rint(along-along.min()).astype(int)
        count=np.bincount(bins)
        present=count>0
        centers=np.stack([np.bincount(bins,weights=v)[present]/count[present] for v in pts.T],axis=1)
        yield np.rint(centers).astype(int)


def longest_gap(missed):
    changes=np.diff(np.r_[0,missed,0].astype(int))
    spans=np.flatnonzero(changes==-1)-np.flatnonzero(changes==1)
    return int(spans.max(initial=0))


def run(resolution=False):
    dense=DENSE_VIDEO.parent
    paths=[BASELINE,PREVIOUS_VIDEO,DENSE_VIDEO]
    names=("5px","2px")
    if resolution:
        dense=DEST.with_name(DEST.name+"_640_4px")
        paths=[BASELINE,DENSE_VIDEO,dense/RESOLUTION_VIDEO]
        names=("320x180_step2","640x360_step4")
    blocks={c:[] for c in ("yellow","white")}
    with ExitStack() as stack:
        caps=[cv2.VideoCapture(str(p)) for p in paths]
        for cap in caps:
            stack.callback(cap.release)
            assert (cap.get(cv2.CAP_PROP_FRAME_COUNT),cap.get(cv2.CAP_PROP_FPS))==(360,18)
        for i in range(360):
            frames=[]
            for cap in caps:
                ok,frame=cap.read()
                if not ok:
                    raise EOFError(i)
                frames.append(frame)
            reference=paint(frames[0])
            variants=[paint(f[43:403,640:1280]) for f in frames[1:]]
            for j,color in enumerate(blocks):
                distances=[cv2.distanceTransform((~v[j]).astype("uint8"),cv2.DIST_L2,5) for v in variants]
                for xy in reference_lines(reference[j],color):
                    errors=[d[xy[:,1],xy[:,0]]>4 for d in distances]
                    blocks[color].append([len(xy),*(e.sum() for e in errors),*(longest_gap(e) for e in errors)])
    summary={}
    for color,rows in blocks.items():
        a=np.asarray(rows)
        summary[color]=dict(segments_across_frames=len(rows),samples=int(a[:,0].sum()))
        for j,spacing in enumerate(names):
            summary[color][spacing]=dict(missing_fraction=float(a[:,1+j].sum()/a[:,0].sum()),
                mean_longest_gap_px=float(a[:,3+j].mean()),median_longest_gap_px=float(np.median(a[:,3+j])))
    (dense/"lane_gap_comparison.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--resolution",action="store_true")
    run(parser.parse_args().resolution)
