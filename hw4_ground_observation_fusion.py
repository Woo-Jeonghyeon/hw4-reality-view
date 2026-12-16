"""Compare chronological ground Gaussian fusion at the unchanged COLMAP chase poses."""
import csv
import json

from scipy.spatial import cKDTree

from hw4_colmap_gaussians import COLMAP, SEQS, SOURCE, inputs, cv2, np
from hw4_selective_density import raster
from hw4_photo_road import GROUND, VISIBLE
from evaluate_hw4_colmap_gaussians import pillar_samples, Reader, paint, writer, label_canvas
from gaussian_view import Renderer

OUT = COLMAP / "lane_matched_ground"
# Metres in the shared COLMAP road frame. Colour classes never share a cell.
CELL = np.array([.055, .025, .025])
BG = (.055, .063, .075)


def classify(g, drive, cam, s):
    xy = g[:, :2]
    if cam is not None:
        view = drive.view(cam, s)
        uv, z = view.project(g[:, :3])
        if cam in drive.floor_cams:
            local = (xy - drive.pos[s-drive.first]) @ drive.world_axes(s)[:2,:2]
            raw = drive.floor_uv(cam, s, local)
            model = drive.models[cam]
            ray = (raw - [319.5,207.5]) / model[0]
            uv = view.center + view.focal * ray / np.maximum(.01, 1-model[5]*(ray**2).sum(1))[:,None]
        im = drive.frame(cam, s)
        y, w = paint(im)
        u,v = np.rint(np.nan_to_num(uv, nan=-1)).astype(int).T
        good = (z>0)&(u>=0)&(u<im.shape[1])&(v>=0)&(v<im.shape[0])
        kind = np.zeros(len(xy), 'u1')
        kind[good] = np.where(y[v[good],u[good]],1,2*w[v[good],u[good]])
    else:
        # Sparse 2px infill has no source-camera ID in the existing export.
        # Use its observed colour and local ground contrast.
        rgb = g[:,9:12]*255
        r,green,b = rgb.T
        light = rgb @ np.array([.299,.587,.114])
        neighbours = cKDTree(xy).query(xy,k=min(len(xy),12))[1]
        neighbours = neighbours.reshape(len(xy),-1)
        contrast = light-np.median(light[neighbours],axis=1)
        kind = np.where(((r+green)*.5-b>18)&(r>b+9),1,
                 np.where((light>80)&(contrast>10)&(np.ptp(rgb,axis=1)<35),2,0)).astype('u1')
    return kind


def line_geometry(xy):
    # Local PCA in road metres. A short or isotropic patch cannot establish a stripe.
    dist,idx = cKDTree(xy).query(xy,k=min(40,len(xy)),distance_upper_bound=.55)
    dist,idx = dist.reshape(len(xy),-1),idx.reshape(len(xy),-1)
    valid = np.isfinite(dist)
    weight = np.where(valid,np.exp(-.5*(dist/.26)**2),0)
    weight /= weight.sum(axis=1,keepdims=True)
    near = xy[np.minimum(idx,len(xy)-1)]
    ctr = (weight[:,:,None]*near).sum(axis=1)
    delta = near-ctr[:,None]
    eig,axes = np.linalg.eigh(np.einsum("ij,ijk,ijl->ikl",weight,delta,delta))
    ok = (valid.sum(axis=1)>=4)&(eig[:,1]>.0064)&(eig[:,1]>3*eig[:,0])
    return ctr, axes[:,:,1], ok


def prepare(d,scene,keys,counts):
    with np.load(COLMAP/"asphalt_footprint/asphalt_patch.npz") as p:
        scene[np.ix_(p["indices"],p["columns"])]=p["values"]
    with np.load(COLMAP/"selective_2px/extra.npz") as e:
        assert np.array_equal(keys,e["keys"])
        extra=np.split(e["gaussians"],e["counts"][:-1])
    rows=json.loads((SOURCE/"calibration.json").read_text())["groups"]
    groups=[]; offset=0; endkeys=[]
    for k,s in enumerate(keys):
        batches=[]
        for row in (row for row in rows if row["frame"]==s):
            n=row["splats"]; batches.append((row["camera"],scene[offset:offset+n]));offset+=n
        assert offset==counts[k]
        batches.append((None,extra[k]))
        for cam,g in batches:
            g=g[np.abs(g[:,2])<.015]
            if len(g):
                groups.append((g,classify(g,d,cam,int(s))))
        endkeys.append(len(groups))
    return groups,endkeys


class GroundMap:
    def __init__(self,groups):
        keys=[]
        for g,kind in groups:
            ij=np.floor(g[:,:2]/CELL[kind,None]).astype(np.int64)
            keys.append(((ij[:,0]+1000000)*2000001+ij[:,1]+1000000)*3+kind)
        values,indices=np.unique(np.concatenate(keys),return_inverse=True)
        self.cells=np.split(indices,np.cumsum([len(key) for key in keys])[:-1])
        n=len(values)
        self.splats=np.zeros((n,13),'f')
        self.weight=np.zeros(n,'f')
        self.score=np.full(n,np.inf,'f')
        self.direction=np.zeros((n,2),'f')
        self.center=np.zeros((n,2),'f')
        self.kind=values%3
        self.stats=np.zeros((3,3),int)  # conflicting, matched to a stripe, fused into occupied cells

    def observe(self,g,kind,cells):
        cells=cells.copy()
        keep=np.ones(len(g),bool)
        centers=g[:,:2].copy()
        dirs=np.zeros((len(g),2),'f')
        for cl in (1,2):
            ids=np.flatnonzero(kind==cl)
            if not len(ids):continue
            ctr,t,ok=line_geometry(g[ids,:2])
            ids,ctr,t=ids[ok],ctr[ok],t[ok]
            if not len(ids):continue
            centers[ids]=ctr;dirs[ids]=t
            box=(self.center>=ctr.min(0)-.6).all(1)&(self.center<=ctr.max(0)+.6).all(1)
            history=np.flatnonzero(box&(self.kind==cl)&(self.direction**2).sum(1).astype(bool))
            if not len(history):continue
            dist,idx=cKDTree(self.center[history]).query(ctr,k=min(16,len(history)),distance_upper_bound=.42)
            dist,idx=dist.reshape(len(ids),-1),idx.reshape(len(ids),-1)
            near=history[np.minimum(idx,len(history)-1)]
            axis=self.direction[near]
            diff=ctr[:,None,:]-self.center[near]
            lateral=np.abs(diff[:,:,0]*axis[:,:,1]-diff[:,:,1]*axis[:,:,0])
            angle=np.abs((t[:,None,:]*axis).sum(2))
            # Only compare locally overlapping line segments; adjacent dash ends can extend.
            longitudinal=np.abs((diff*axis).sum(2))
            overlap=np.isfinite(dist)&(longitudinal<.22)
            agrees=overlap&(lateral<.085)&(angle>np.cos(np.deg2rad(15)))
            match=agrees.any(1)
            conflict=overlap.any(1)&~match
            keep[ids[conflict]]=False
            self.stats[cl,:2]+=[int(conflict.sum()),int(match.sum())]
            # Transfer only like-for-like samples across the width of the marking.
            # A point on one edge must never update the opposite edge or a dash end.
            normal=np.stack([-axis[:,:,1],axis[:,:,0]],axis=2)
            incoming=g[ids,:2]-ctr
            reference=self.splats[near,:2]-self.center[near]
            across=((incoming[:,None]-reference)*normal).sum(2)
            along=((g[ids,None,:2]-self.splats[near,:2])*axis).sum(2)
            candidates=agrees&(np.abs(across)<.018)&(np.abs(along)<.035)
            best=np.where(candidates,across**2+along**2,np.inf).argmin(1)
            hit=candidates.any(1)
            cells[ids[hit]]=near[np.where(hit)[0],best[hit]]
        sel=np.flatnonzero(keep)
        cs=cells[sel];old=self.weight[cs]>0
        for cl in range(3):
            self.stats[cl,2]+=np.sum(old&(kind[sel]==cl))
        # One representative per cell per exposure. Keep the best-resolved footprint.
        area=np.abs(g[:,3]*g[:,7]-g[:,4]*g[:,6])
        # Preserve wide asphalt coverage when near/far observations land in one
        # cell. For paint, retain the better-resolved footprint instead.
        priority=np.where(kind==0,-area,area)
        order=np.lexsort((priority[sel],cs))
        sel=sel[order][np.r_[True,np.diff(cs[order])!=0]]
        cs=cells[sel]; weight=self.weight[cs]
        better=priority[sel]<self.score[cs]
        old_rgb=self.splats[cs,9:12].copy()
        old_position=self.splats[cs,:3].copy()
        old_alpha=self.splats[cs,12].copy()
        self.splats[cs[better]]=g[sel[better]]
        stable=(weight>0)&(kind[sel]!=0)
        self.splats[cs[stable],:3]=old_position[stable]
        self.splats[cs,12]=np.minimum(.995,1-(1-old_alpha)*(1-g[sel,12]))
        self.score[cs]=np.minimum(self.score[cs],priority[sel])
        self.splats[cs,9:12]=(old_rgb*weight[:,None]+g[sel,9:12])/(weight+1)[:,None]
        self.weight[cs]=np.minimum(8,weight+1)
        observed=(dirs[sel]**2).sum(1)>0
        new=observed&((self.direction[cs]**2).sum(1)==0)
        self.center[cs[new]]=centers[sel[new]]
        self.direction[cs[new]]=dirs[sel[new]]


def run():
    OUT.mkdir(exist_ok=True)
    d,scene,keys,counts=inputs()
    groups,ends=prepare(d,scene,keys,counts);del scene
    fusion=GroundMap(groups)
    original=np.concatenate([g for g,_ in groups])
    prefixes=np.cumsum([len(g) for g,_ in groups])
    rnd=Renderer(); reader=Reader("left_pillar",d.index["left_pillar"])
    head=label_canvas(1280,38,[(10,4,"기존 노면 가우시안",20,(235,240,244)),(650,4,"차선 정합 · 노면 관측 합치기",20,(235,240,244))])
    video=OUT/"ground_fusion_20s.mp4"; temp=video.with_suffix(".partial.mp4");proc=writer(temp,"1280x398")
    scores=[]; start=0
    try:
        for i,s in enumerate(SEQS):
            k=keys.searchsorted(s,side="right")-1
            if s==keys[k]:
                for j in range(start,ends[k]):
                    fusion.observe(*groups[j],fusion.cells[j])
                start=ends[k]; fused=fusion.splats[fusion.weight>0]
                old=original[:prefixes[start-1]]
                if k%5==0: print("key",k,"old",len(old),"merged",len(fused),flush=True)
            eye,aim,*_=d.chase(s)
            ims=[raster(rnd,cloud,eye,aim) for cloud in (old,fused)]
            xy=pillar_samples(reader.read(s))
            row=dict(frame=i,time=i/18,samples=len(xy))
            for tag,im in zip(("before","after"),ims):
                mask=paint(im)[0];dist=cv2.distanceTransform((~mask).astype("u1"),cv2.DIST_L2,5)
                row[tag]=int((dist[xy[:,1],xy[:,0]]<=4).sum()) if len(xy) else 0
            scores.append(row)
            panel=np.vstack((head,np.hstack(ims)))
            cv2.putText(panel,f"{i/18:.2f} s",(1170,26),0,.6,(235,235,235),1,cv2.LINE_AA)
            proc.stdin.write(panel.tobytes())
            if i in (47,126,306):cv2.imwrite(str(OUT/f"ab_{i}.jpg"),panel,[cv2.IMWRITE_JPEG_QUALITY,96])
    finally:
        proc.stdin.close();proc.wait();reader.cap.release();d.close()
    assert proc.returncode==0 and len(scores)==360
    cap=cv2.VideoCapture(str(temp));assert cap.get(5)==18 and sum(cap.read()[0] for _ in range(361))==360;cap.release();temp.replace(video)
    with (OUT/"yellow_checks.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=scores[0]);w.writeheader();w.writerows(scores)
    np.savez_compressed(OUT/"fused_ground_final.npz",gaussians=fused)
    report=dict(original=len(old),fused=len(fused),stats=fusion.stats.tolist(),scores={k:sum(r[k] for r in scores) for k in ("samples","before","after")})
    (OUT/"fusion.json").write_text(json.dumps(report,indent=2));print(report)
    from check_hw4_selective_density import check_panels
    check_panels(video,("before","after"),38,398,lambda i:f"ab_{i}.jpg")

if __name__=="__main__":
    run()
