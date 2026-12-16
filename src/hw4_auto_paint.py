"""Choose a photographic owner for observed longitudinal yellow markings in a calibrated drive."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import base64
import json
from pathlib import Path

from gs_drive_inputs import cv2, np
from hw4_colmap_gaussians import COLMAP
from hw4_final_calibration_gs import FinalDrive
from hw4_frame_tracking import Reader, project, rotations
from hw4_sfm_trajectory import indices

CELL = .04
ROWS = 96  # one ownership decision per 3.84 m of marking
STRIDE = 6
PAGE = 1024
VIEW = COLMAP / "gpu_road_view"


@dataclass
class Observation:
    seq: int
    cam: str
    block: int
    ends: np.ndarray
    width: float
    quality: float
    left: int
    photo: np.ndarray
    valid: np.ndarray


def fit_marks(rgb, valid, density, left, block, seq, cam):
    b,g,r = rgb.astype("f").transpose(2,0,1)
    chroma = (r+g)*.5-b
    yellow = (chroma>22)&(g>b+12)&(r>b+16)&(abs(r-g)<85)&valid
    count, labels, stats, _ = cv2.connectedComponentsWithStats(yellow.astype("u1"))
    out=[]
    for label in range(1,count):
        x,y,w,h,area=stats[label]
        if h<.85*ROWS or area<2*h or w>50: continue
        ys,xs=np.where(labels[y:y+h,x:x+w]==label)
        widths=np.bincount(ys,minlength=h)
        supported=(widths>=2)&(widths<=12)
        if supported.sum()<.78*ROWS: continue
        rows=np.flatnonzero(supported)+y
        centers=x+np.bincount(ys,weights=xs,minlength=h)[supported]/widths[supported]
        slope,offset=np.polyfit(rows,centers,1)
        residual=abs(centers-(rows*slope+offset))
        if abs(slope)>.40 or np.quantile(residual,.85)>1.7: continue
        cx=np.rint(centers).astype(int)
        if cx.min()<11 or cx.max()+11>=rgb.shape[1]: continue
        contrast=chroma[rows,cx]-np.maximum(chroma[rows,cx-9],chroma[rows,cx+9])
        if np.median(contrast)<13: continue
        ends=np.array([offset,offset+slope*(ROWS-1)])+left
        margin=23
        lo=max(0,int(np.floor(ends.min()-left))-margin)
        hi=min(rgb.shape[1],int(np.ceil(ends.max()-left))+margin+1)
        support=valid[:,lo:hi]
        if support.mean()<.91: continue
        score=np.median(density[rows,cx])*np.sqrt(np.median(contrast))/(1+np.median(residual))
        out.append(Observation(seq,cam,block,ends,float(np.median(widths[supported])),float(score),
                               left+lo,rgb[:,lo:hi].copy(),support.copy()))
    return out


def collect(table):
    drive=FinalDrive(2)
    mapping=indices()
    masks=json.loads((COLMAP.parent.parent/"vehicle_tracks20_contact/traffic_masks.json").read_text())
    along=table[-1,4:6]-table[0,4:6]
    along/=np.linalg.norm(along)
    axes=np.array([[along[1],-along[0]],along])
    track=table[:,4:6]@axes.T
    corner=np.floor((track.min(0)-[16,24])/(CELL*ROWS))*(CELL*ROWS)
    origin=corner@axes
    width,height=np.ceil((track.max(0)+[16,26]-corner)/CELL).astype(int)
    height=((height+ROWS-1)//ROWS)*ROWS
    readers={cam:Reader(cam,mapping[cam]) for cam in drive.cams}
    detections=[]
    try:
        for tick,row in enumerate(table[::STRIDE//2]):
            seq=int(row[0]);pos=row[4:6];rot=rotations(row[6:7])[0]
            drive.pos[seq-drive.first]=pos
            drive.yaw[seq-drive.first]=row[6]
            col,station=(pos@axes.T-corner)/CELL
            left=max(0,int(col-14/CELL));right=min(width,int(col+14/CELL))
            first=max(0,int((station-20/CELL)//ROWS))
            stop=min(height//ROWS,int((station+24/CELL)//ROWS)+1)
            yy,xx=np.mgrid[first*ROWS:stop*ROWS,left:right]
            world=np.stack([xx,yy],-1)*CELL@axes+origin
            local=(world-pos)@rot
            xyz=np.dstack([local,np.zeros(xx.shape)])
            for cam,rd in readers.items():
                if seq not in mapping[cam] or str(seq) not in masks[cam]:continue
                native=rd.read_native(seq)
                uv,z=project(drive.models[cam],xyz)
                if cam in drive.floor_cams:
                    # The side-camera local correction is only defined on forward rays.
                    take=z>1
                    if take.any():uv[take]=drive.floor_uv(cam,seq,local[take])
                mask=np.full((416,640),255,"u1")
                for obj in masks[cam][str(seq)]:
                    cv2.fillPoly(mask,[np.asarray(obj["poly"],"i4")],0)
                mask=cv2.erode(mask,np.ones((7,7),"u1"))
                uv=np.clip(uv,-5000,5000).astype("f")
                valid=(z>1.5)&(uv[:,:,0]>8)&(uv[:,:,0]<631)&(uv[:,:,1]>214)&(uv[:,:,1]<405)
                valid &= cv2.remap(mask,uv,None,cv2.INTER_NEAREST)==255
                if not valid.any():continue
                h,w=native.shape[:2]
                grid=(uv+.5)*np.array([w/640,h/416],"f")-.5
                rgb=cv2.remap(native,grid,None,cv2.INTER_LINEAR)
                dx=np.gradient(grid,axis=1);dy=np.gradient(grid,axis=0)
                density=np.sqrt(abs(dx[:,:,0]*dy[:,:,1]-dx[:,:,1]*dy[:,:,0]))
                for i in range(stop-first):
                    span=slice(i*ROWS,(i+1)*ROWS)
                    if valid[span].any():
                        detections.extend(fit_marks(rgb[span],valid[span],density[span],left,first+i,seq,cam))
            if tick%20==0:print("source tick",tick,"observations",len(detections),flush=True)
    finally:
        for rd in readers.values():rd.cap.release()
        drive.close()
    return detections,origin,axes,width,height


def choose(observations,first_seq,early_neighbors=False):
    # Hold out complete rig exposures, including every camera at that instant.
    held=[];history=defaultdict(list);owners=defaultdict(list)
    for obs in observations:
        if ((obs.seq-first_seq)//STRIDE)%4==2:
            held.append(obs)
            continue
        candidates=history[obs.block]
        candidates.append(obs)
        group=[p for p in candidates if max(abs(p.ends-obs.ends))*CELL<.19 and abs(p.width-obs.width)*CELL<.13]
        instants={p.seq for p in group}
        if len(instants)<3:
            if not early_neighbors or len(instants)<2:continue
            # Confirm the stripe continues into a neighboring section in both
            # exposures. A section detected later in the same exposure is safe
            # to use only after it has entered the observation history.
            continuous=False
            for step in (-1,1):
                a,b=(0,1) if step<0 else (1,0)
                adjacent=history.get(obs.block+step,[])
                support={p.seq for p in group for other in adjacent
                         if p.seq==other.seq and p.cam==other.cam
                         and abs(p.ends[a]-other.ends[b])*CELL<.12
                         and abs(p.width-other.width)*CELL<.12}
                if len(support)>=2:
                    continuous=True
                    break
            if not continuous:continue
        target=np.median([p.ends for p in group],axis=0)
        if any(np.min(abs(center-target))*CELL<1.05 for _,center,_ in owners[obs.block]):continue
        # Reject ambiguous close parallel components rather than merging their paint.
        if any(p.seq==obs.seq and .19<np.max(abs(p.ends-target))*CELL<.85 for p in candidates):continue
        owner=max(group,key=lambda p:p.quality/(1+.22*np.max(abs(p.ends-target))))
        owners[obs.block].append((owner,target,obs.seq))
    return owners,held


def pack(image):
    pages=(len(image)+PAGE-1)//PAGE
    across=min(3,pages)
    h,w=image.shape[:2]
    result=np.zeros((((pages+across-1)//across)*(PAGE+2),across*(w+2),*image.shape[2:]),image.dtype)
    for page in range(pages):
        row=(page//across)*(PAGE+2);col=(page%across)*(w+2)
        slab=image[page*PAGE:(page+1)*PAGE]
        result[row+1:row+1+len(slab),col+1:col+1+w]=slab
        result[row,col+1:col+1+w]=image[max(0,page*PAGE-1)]
        result[row+len(slab)+1,col+1:col+1+w]=image[min(h-1,(page+1)*PAGE)]
    ok,png=cv2.imencode(".png",result);assert ok
    return base64.b64encode(png).decode()


def bake(table):
    obs,origin,axes,w,h=collect(table)
    first=int(table[0,0])
    owners,held=choose(obs,first)
    colors=np.zeros((h,w,4),"u1");times=np.zeros((h,w),"u1")
    manifest=[]
    for block,group in owners.items():
        for owner,target,ready in group:
            top=block*ROWS
            left=max(0,int(target.min())-22);right=min(w,int(target.max())+24)
            yy,xx=np.mgrid[:ROWS,left:right]
            center=np.linspace(*target,ROWS)[:,None]
            offset=np.linspace(*(owner.ends-target),ROWS)[:,None]
            uv=np.stack([xx+offset-owner.left,yy],-1).astype("f")
            rgb=cv2.remap(owner.photo,uv,None,cv2.INTER_LINEAR)
            valid=cv2.remap(owner.valid.astype("f"),uv,None,cv2.INTER_LINEAR)>.999
            # End seams between separately supported pieces return to the base road.
            ends=np.minimum(yy+.5,ROWS-yy-.5)
            alpha=np.clip((.84-abs(xx-center)*CELL)/.24,0,1)*np.clip(ends/6,0,1)*valid
            tile=colors[top:top+ROWS,left:right]
            weight=np.uint8(np.rint(alpha*255))
            take=weight>tile[:,:,3]
            tile[take,:3]=rgb[take];tile[take,3]=weight[take]
            times[top:top+ROWS,left:right][take]=(ready-first)//STRIDE+1
            manifest.append(dict(block=block,ends=target.tolist(),owner=owner.seq,cam=owner.cam,ready=ready))
    assert manifest
    data=dict(origin=origin.tolist(),axes=axes.flatten().tolist(),step=CELL,width=int(w),height=int(h),
              page=PAGE,across=min(3,(h+PAGE-1)//PAGE),first=first,stride=STRIDE,color=pack(colors),time=pack(times))
    (VIEW/"auto_paint.js").write_text("window.autoPaint="+json.dumps(data,separators=(",",":"))+";",encoding="ascii")
    audit=dict(first=first,origin=origin.tolist(),axes=axes.tolist(),cell=CELL,rows=ROWS,
               owners=manifest,held=[dict(seq=p.seq,cam=p.cam,block=p.block,ends=p.ends.tolist()) for p in held],
               candidates=dict(Counter(p.cam for p in obs)))
    (VIEW/"auto_paint_audit.json").write_text(json.dumps(audit,separators=(",",":")))
    print("owners",len(manifest),Counter(m["cam"] for m in manifest),"held",len(held),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(2)
    bake(np.loadtxt(COLMAP/"trajectory.csv",delimiter=",",skiprows=1))
