"""Gate photographic road near a repeatedly inconsistent observed yellow stripe."""
import argparse
import base64
import json
from collections import deque
from pathlib import Path

from hw4_gpu_road_export import OUT, install_viewer
from hw4_colmap_gaussians import COLMAP, SEQS, np, cv2
from evaluate_hw4_colmap_gaussians import pillar_samples, Reader, paint
from hw4_sfm_trajectory import indices, rotations
from validate_hw4_next20_yellow import detect, history_curves, STATIONS
from render_hw4_surface_locked import screen
from check_hw4_road_pixels import label_canvas
from render_hw4_sides import writer
from render_hw4_chase_ego_left42 import outlines
from validate_hw4_next20_yellow import PILLAR_MODEL, project


def distances(image):
    yellow = paint(image)[0]
    return cv2.distanceTransform((~yellow).astype("u1"),cv2.DIST_L2,5)


def build(folder):
    maps = indices()
    pillar,front = [Reader(cam,maps[cam]) for cam in ("left_pillar","front")]
    table = np.loadtxt(COLMAP/"trajectory.csv",delimiter=",",skiprows=1)
    np.testing.assert_array_equal(table[:,0],SEQS)
    poses = {s:(row[4:6],rot) for s,row,rot in zip(SEQS,table,rotations(table[:,6]))}
    odd=SEQS[1:]-1
    midpoints=(table[:-1,4:6]+table[1:,4:6])*.5
    angles=np.interp(odd,SEQS,np.unwrap(table[:,6]))
    poses.update({s:(pos,rot) for s,pos,rot in zip(odd,midpoints,rotations(angles))})
    past_front, past_pillar = deque(),deque()
    offsets=np.arange(-.48,.481,.04)
    gates=[]
    try:
        for i,s in enumerate(SEQS):
            origin,rot=poses[s]
            while past_pillar and s-past_pillar[0][0]>7:
                past_pillar.popleft()
            while past_front and s-past_front[0][0]>100:
                past_front.popleft()
            # Fit from intervening native exposures. Each evaluation exposure is separate.
            if i:
                key=s-1
                pos,r=poses[key]
                paths=detect(pillar.read(key),"left_pillar")
                if paths:past_pillar.append((key,np.concatenate(paths)@r.T+pos))
                paths=detect(front.read(key),"front")
                if paths:past_front.append((key,[p@r.T+pos for p in paths]))
            hist,_=history_curves(past_front,s,poses)
            im=cv2.imread(str(folder/"both"/f"{i}.png"))
            if im is None or im.shape!=(360,1280,3):raise ValueError(f"Missing browser reference {i}")
            gs,photo=np.hsplit(im,2)
            gd,pd=distances(gs),distances(photo)
            yellow=paint(photo)[0]
            cells={}
            # Compare the CURRENT atlas version to earlier raw lane observations.
            for source,world in past_pillar:
                local=(world-origin)@rot
                scan=np.broadcast_to(local[:,None,:],(len(local),len(offsets),2)).copy()
                scan[:,:,0]+=offsets
                flat=scan.reshape(-1,2)
                projected=screen(np.c_[flat,np.zeros(len(flat))])
                uv=np.rint(np.clip(np.nan_to_num(projected,nan=-1),-1,10000)).astype(int).reshape(len(local),-1,2)
                ok=((uv>=[2,110]) & (uv<=[315,350])).all(axis=(1,2))
                for j in np.flatnonzero(ok):
                    u,v=uv[j].T
                    x,y=u[len(offsets)//2],v[len(offsets)//2]
                    marks=np.flatnonzero(yellow[v,u])
                    runs=np.split(marks,np.flatnonzero(np.diff(marks)>1)+1)
                    centers=[np.mean(offsets[r]) for r in runs if len(r)>=2 and r[0]>0 and r[-1]<len(offsets)-1]
                    centers.sort(key=abs)
                    ambiguous=len(centers)>1 and abs(centers[1])-abs(centers[0])<.16
                    shift=centers[0] if centers and not ambiguous else 0.
                    front_lines=[np.interp(local[j,1],STATIONS,line) for line in hist]
                    confirms=any(np.isfinite(fx) and abs(fx-local[j,0])>.18 and
                                 abs(fx-local[j,0]-shift)<.10 for fx in front_lines)
                    if confirms or ambiguous or pd[y,x]<=2:shift=0.
                    cell=tuple(np.floor(world[j]/.85).astype(int))
                    cells.setdefault(cell,{}).setdefault(source,[]).append([*world[j],shift,gd[y,x],pd[y,x]])
            active=[]
            for by_source in cells.values():
                if len(by_source)<2:continue
                samples=[]
                for values in by_source.values():
                    v=np.array(values)
                    if len(v)<4:continue
                    gain=(v[:,3]<=4).mean()-(v[:,4]<=4).mean()
                    samples.append([*np.median(v[:,:3],axis=0),gain])
                if len(samples)<2:continue
                samples=np.asarray(samples)
                x,y,shift,gain=np.median(samples,axis=0)
                if np.ptp(samples[:,2])<=.16 and .045<=abs(shift)<=.40:
                    active.append([x,y,*(shift*rot[:,0]),0.])
                elif gain>=.18 and (samples[:,3]>.10).sum()>=2:
                    active.append([x,y,0.,0.,min(1.,gain/.30)])
            gates.append(np.round(active,4).tolist())
    finally:
        pillar.cap.release();front.cap.release()
    assert len(gates)==360 and max(map(len,gates))<=64
    (OUT/"photo_lane_support.json").write_text(json.dumps(gates,separators=(",",":")))
    bake_pillar()
    print("frames with local corrections",sum(map(bool,gates)),"peak regions",max(map(len,gates)),
          "7s",len(gates[126]),"17s",len(gates[306]))


def bake_pillar():
    gates=json.loads((OUT/"photo_lane_support.json").read_text())
    reader=Reader("left_pillar",indices()["left_pillar"])
    masks=json.loads((COLMAP.parent.parent/"vehicle_tracks20_contact/traffic_masks.json").read_text())["left_pillar"]
    mask_keys=np.array(sorted(map(int,masks)))
    table=np.loadtxt(COLMAP/"trajectory.csv",delimiter=",",skiprows=1)
    step=.025
    width=1024
    sheets=[]; entries=[None]*len(gates)
    col=row=row_height=0
    try:
        for i,regions in enumerate(gates):
            bad=np.array([r[:2] for r in regions if r[4]>0])
            if not len(bad):continue
            key=int(SEQS[i]-1);img=reader.read(key);paths=detect(img,"left_pillar")
            if not paths:continue
            pos=(table[i-1,4:6]+table[i,4:6])*.5
            rot=rotations(np.array([np.interp(key,SEQS,np.unwrap(table[:,6]))]))[0]
            origin=np.floor((bad.min(0)-1.)/step)*step
            w,h=map(int,np.ceil((bad.max(0)+1.-origin)/step)+1)
            xx,yy=np.meshgrid(np.arange(w),np.arange(h))
            world=np.stack([xx,yy],axis=2)*step+origin
            local=(world-pos)@rot
            uv,z=project(PILLAR_MODEL,np.dstack([local,np.zeros((h,w))]))
            grid=uv.astype("f")
            color=cv2.remap(img,grid,None,cv2.INTER_LINEAR)
            # Restrict the stamp to the photographed corridor next to a detected stripe.
            stripe=np.zeros((h,w),"u1")
            for path in paths:
                pixels=np.rint((path@rot.T+pos-origin)/step).astype("i4")
                cv2.polylines(stripe,[pixels],False,255,2)
            distance=cv2.distanceTransform(255-stripe,cv2.DIST_L2,5)*step
            valid=np.full(img.shape[:2],255,"u1")
            k=mask_keys.searchsorted(key,side="right")-1
            if k<0 or key-mask_keys[k]>3:continue
            for obj in masks[str(mask_keys[k])]:
                cv2.fillPoly(valid,[np.asarray(obj["poly"],"i4")],0)
            valid=cv2.erode(valid,np.ones((9,9),"u1"))
            valid=cv2.remap(valid,grid,None,cv2.INTER_LINEAR)==255
            valid&=(z>1)&(grid[:,:,1]>205)&np.any(color>4,axis=2)
            alpha=np.rint(255*np.clip((.85-distance)/.24,0,1)*valid).astype("u1")
            if not alpha.any():continue
            if col+w+2>width:col=0;row+=row_height+2;row_height=0
            entries[i]=[*origin,col+1,row+1,int(w),int(h)]
            sheets.append((col+1,row+1,np.dstack([color,alpha])))
            col+=w+2;row_height=max(row_height,h)
    finally:reader.cap.release()
    sheet=np.zeros((max(1,row+row_height+2),width,4),"u1")
    for x,y,im in sheets:sheet[y:y+im.shape[0],x:x+im.shape[1]]=im
    assert max(sheet.shape[:2])<=4096
    ok,compressed=cv2.imencode(".png",sheet)
    assert ok
    data=dict(frames=entries,step=step,image=base64.b64encode(compressed).decode("ascii"))
    (OUT/"pillar_overlay.json").write_text(json.dumps(data,separators=(",",":")))
    install_viewer()
    print("Pillar texture",len(sheets),"frames",sheet.shape)


def verify(folder):
    reader=Reader("left_pillar",indices()["left_pillar"])
    header=label_canvas(1280,38,[(12,6,"보정 전 · 사진 덮기",19,(234,238,242)),
                                  (652,6,"보정 후 · 차선 정합 반영",19,(234,238,242))])
    movie=OUT/"photo_overlay_before_after_20s.mp4"
    temp=movie.with_suffix(".partial.mp4")
    zoom_title=label_canvas(1280,28,[(12,2,"왼쪽 차선 2×",16,(234,238,242))])
    proc=writer(temp,"1280x618")
    ego_outline=outlines()[1].astype(np.int32)
    rows=[]
    try:
        for i,s in enumerate(SEQS):
            im=cv2.imread(str(folder/"overlayAB"/f"{i}.png"))
            if im is None or im.shape!=(360,1280,3):raise ValueError(f"Missing overlay frame {i}")
            a,b=np.hsplit(im,2)
            xy=pillar_samples(reader.read(s))
            hits=[int((distances(panel)[xy[:,1],xy[:,0]]<=4).sum()) for panel in (a,b)]
            rows.append([i,len(xy),*hits,int(np.any(a!=b,axis=2).sum())])
            crops=[cv2.resize(side[195:291,32:352],(640,192),interpolation=cv2.INTER_NEAREST)
                   for side in (a,b)]
            panel=np.vstack([header,im,zoom_title,np.hstack(crops)])
            for x in (0,640):
                cv2.polylines(panel,[ego_outline+[x,38]],True,(221,226,222),1,cv2.LINE_AA)
            cv2.putText(panel,f"{i/18:.2f} s",(562,26),0,.6,(220,220,220),1,cv2.LINE_AA)
            proc.stdin.write(panel.tobytes())
            if i in (126,306):cv2.imwrite(str(OUT/f"overlay_ab_{i//18}s.png"),panel)
    finally:
        reader.cap.release();proc.stdin.close();proc.wait()
    assert proc.returncode==0
    temp.replace(movie)
    held=np.asarray(rows)
    report=dict(columns=["frame","samples","before","after","changed_pixels"],frames=rows,
                held_out_sums=held.sum(0).tolist(),improved=int(sum(held[:,3]>held[:,2])),
                regressed=int(sum(held[:,3]<held[:,2])))
    (OUT/"photo_overlay_checks.json").write_text(json.dumps(report))
    print("held-out",report["held_out_sums"],"improved/regressed",report["improved"],report["regressed"],"anchors",rows[126],rows[306])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("operation",choices=["build","verify","bake-pillar"])
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(2)
    if args.operation=="bake-pillar":bake_pillar()
    else:(build if args.operation=="build" else verify)(args.folder)
