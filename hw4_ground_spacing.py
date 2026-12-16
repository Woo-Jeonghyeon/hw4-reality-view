"""Measure the two adjacent observed floor samples and stretch along ego travel only."""
import argparse
import json

from hw4_final_calibration_gs import DEST, FinalDrive, initial, observed, render, session
import numpy as np

SOURCE=DEST.with_name(DEST.name+"_640_4px")
OUTPUT=SOURCE.with_name(SOURCE.name+"_ground_spacing")
SPACING=4


def observed_stretch(seed,group,view,valid,image,forward):
    # Use the source lattice for adjacency, and calibrated, fitted world
    # positions for physical distances. A missing neighbour never spans a hole.
    floor=np.flatnonzero(np.abs(seed[:,2]-view.ground_z)<1e-5)
    uv=np.rint(view.project(seed[floor,:3])[0]).astype(int)
    assert np.all((uv%SPACING)==SPACING//2)
    grid=np.full((image.shape[0]//SPACING+2,image.shape[1]//SPACING+2),-1,int)
    col,row=(uv//SPACING+1).T
    grid[row,col]=floor
    sigma=np.hypot(group[floor,3:6]@forward,group[floor,6:9]@forward)
    best=np.zeros(len(floor))
    distance=np.zeros(len(floor))
    for dx,dy in ((0,1),(1,0)):
        prev=grid[row-dy,col-dx]
        nxt=grid[row+dy,col+dx]
        take=np.flatnonzero((prev>=0)&(nxt>=0))
        pts=uv[take]
        if len(pts)==0:
            continue
        # Keep the stretch inside locally consistent source colour, including
        # pixels between lattice samples at paint edges and mask boundaries.
        same=np.ones(len(pts),bool)
        rgb=image[pts[:,1],pts[:,0]].astype(int)
        for offset in (-4,-2,-1,1,2,4):
            x,y=(pts+np.array([dx,dy])*offset).T
            change=image[y,x].astype(int)-rgb
            same &= valid[y,x] & (np.abs(change).max(axis=1)<=24) & (np.ptp(change,axis=1)<=16)
        here=group[floor[take],:3]
        back=here-group[prev[take],:3]
        ahead=group[nxt[take],:3]-here
        a,b=back@forward,ahead@forward
        cosine=np.minimum(np.abs(a)/np.maximum(np.linalg.norm(back,axis=1),1e-8),
                          np.abs(b)/np.maximum(np.linalg.norm(ahead,axis=1),1e-8))
        accept=same&(a*b>0)&(cosine>.86)&(cosine>best[take])
        accept_ids=take[accept]
        best[accept_ids]=cosine[accept]
        distance[accept_ids]=np.minimum(np.abs(a[accept]),np.abs(b[accept]))
    target=np.minimum(.58*distance,.95)
    gain=np.clip(target/np.maximum(sigma,1e-6),1,8)
    keep=gain>1.001
    return floor[keep],gain[keep].astype("f")


def prepare(drive):
    depth=session("depth_v2_small_int8.onnx")
    detector=session("yolov8n-seg.onnx")
    records=json.loads((SOURCE/"calibration.json").read_text())["groups"]
    with np.load(SOURCE/"model.npz") as model:
        original=model["gaussians"]
    indices,gains=[],[]
    start=0
    for rec in records:
        end=start+rec["splats"]
        # Saved groups preserve seed order except where the road inverse
        # rejected points. Leave that group intact rather than infer identities.
        if not rec["rejected"]:
            cam,s=rec["camera"],rec["frame"]
            im=drive.frame(cam,s)
            view=drive.view(cam,s)
            valid,_=observed(detector,im)
            seed=initial(view,im,valid,depth,SPACING,drive.uv)
            group=original[start:end]
            assert len(group)==len(seed)
            assert np.max(np.abs(seed[:,9:12]-group[:,9:12]))<.061
            ids,gain=observed_stretch(seed,group,view,valid,im,drive.world_axes(s)[:,1])
            indices.append(ids+start)
            gains.append(gain)
        start=end
    assert start==len(original)
    ids=np.concatenate(indices)
    gain=np.concatenate(gains)
    assert len(ids)>0 and np.all(np.diff(ids)>0)
    np.savez_compressed(OUTPUT/"longitudinal_scales.npz",indices=ids.astype(np.int32),gain=gain)
    print("Changed",len(ids),"of",len(original),"median gain",np.median(gain),flush=True)


def compare(drive):
    from hw4_ground_spacing_metrics import RoadChecks
    with np.load(SOURCE/"model.npz") as saved:
        original,keys,counts=(saved[k] for k in ("gaussians","frames","prefix_sizes"))
    with np.load(OUTPUT/"longitudinal_scales.npz") as saved:
        ids,gain=saved["indices"],saved["gain"]
    updated=original.copy()
    start=0
    for s,end in zip(keys,counts,strict=True):
        a,b=np.searchsorted(ids,[start,end])
        rows=ids[a:b]
        fwd=drive.world_axes(s)[:,1]
        for col in (3,6):
            axis=original[rows,col:col+3]
            delta=(axis@fwd)*(gain[a:b]-1)
            updated[rows,col:col+3]=axis+delta[:,None]*fwd
        start=end
    assert np.array_equal(original[:,[0,1,2,5,8,9,10,11,12]],updated[:,[0,1,2,5,8,9,10,11,12]])
    checks=RoadChecks()
    render(drive,4,road_model=(original,updated,keys,counts),dest=OUTPUT,measure=checks.frame)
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
