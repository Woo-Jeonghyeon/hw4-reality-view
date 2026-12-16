"""Estimate six rigid camera mounts against the frozen metric trajectory of clip_00."""
import json
import os
import sqlite3
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/".gs_runtime"))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import cv2
import numpy as np
import pycolmap
from scipy.optimize import least_squares
from calibrate_hw4_road import basis,roi
from refit_hw4_public import ground
from hw4_frame_tracking import Reader,project,rotations
import duckdb

HW=ROOT/"tesla_hw4"
RIG=HW/"gs_drive_comparison/hw4_colmap_rig_20s"
OLD=RIG.parent/"hw4_final_calibration_20s_640_4px/calibration.json"
OUT=HW/"calibration"
BASE=json.loads(OLD.read_text())["models"]
CAMS=list(BASE)
MOUNTS=[6,7,4,1,2,3]  # x right, y forward, height, yaw, pitch, roll
SIGMA=np.array([.12,.18,.08,1.0,.8,.8])
table=np.loadtxt(RIG/"trajectory.csv",delimiter=",",skiprows=1)
poses=table[:,4:7]
seq_to_idx={int(row[0]):k for k,row in enumerate(table)}
rot=rotations(poses[:,2])
cv2.setNumThreads(2)

def sample_ground(cam,keys,masks):
    # Four adjacent native exposures span 1/9 s. The sparse COLMAP keyframe
    # spacing is too large for reliable optical flow on nearby road paint.
    mapping=dict(duckdb.sql("select frame_seq_no,frame_index from read_parquet(?) where clip_id='clip_00' and camera=?",
                            params=[str(HW/"data/camera_frames.parquet"),cam]).fetchall())
    reader=Reader(cam,mapping)
    x0,y0,x1,y1=roi(cam)
    rows=[]
    try:
        for n,s in enumerate(keys[:-1]):
            if n%6==5:continue
            i,j=seq_to_idx[s],seq_to_idx[s+4]
            if np.linalg.norm(poses[i,:2]-poses[j,:2])<.18:continue
            images=[reader.read(t) for t in range(s,s+5)]
            grays=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images]
            def road_mask(im,t):
                mask=np.zeros((416,640),'u1')
                mask[y0:y1,x0:x1]=255
                for obj in masks[str(t)]:
                    cv2.fillPoly(mask,[np.array(obj["poly"],"i4")],0)
                mask=cv2.erode(mask,np.ones((9,9),'u1'))
                gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                # Painted edges and road texture with local contrast.
                contrast=cv2.dilate(gray,np.ones((7,7),'u1'))-cv2.erode(gray,np.ones((7,7),'u1'))
                mask[contrast<13]=0
                return mask
            start_mask=road_mask(images[0],s);end_mask=road_mask(images[-1],s+4)
            a=cv2.goodFeaturesToTrack(grays[0],110,.008,7,mask=start_mask)
            if a is None:continue
            q=a.copy()
            opts=dict(winSize=(19,19),maxLevel=3)
            for ga,gb in zip(grays,grays[1:]):
                if not len(a):break
                nxt,ok,_=cv2.calcOpticalFlowPyrLK(ga,gb,q,None,**opts)
                back,bok,_=cv2.calcOpticalFlowPyrLK(gb,ga,nxt,None,**opts)
                keep=ok.ravel().astype(bool)&bok.ravel().astype(bool)&(np.linalg.norm(back[:,0]-q[:,0],axis=1)<.5)
                a,q=a[keep],nxt[keep]
            if not len(a):continue
            u,v=np.rint(q[:,0]).astype(int).T
            keep=(u>=0)&(u<640)&(v>=0)&(v<416)&(end_mask[v.clip(0,415),u.clip(0,639)]>0)
            a,b=a[keep,0],q[keep,0]
            if not len(a):continue
            xy=ground(BASE[cam],a);dist=np.linalg.norm(xy,axis=1)
            t=np.column_stack([np.full(len(a),i),np.full(len(a),j),a,b,np.full(len(a),(n//6)%3==1)])
            error=np.linalg.norm(road_delta(np.asarray(BASE[cam]),t),axis=1)
            flow=np.linalg.norm(b-a,axis=1)
            # Broad prior-consistency gate rejects fixed bodywork and non-ground
            # features. The separate COLMAP-track check does not use this gate.
            keep=np.isfinite(dist)&(dist<30)&(flow>2)&(error<np.minimum(19.,3.+.28*flow))
            rows.extend(t[keep])
    finally:
        reader.cap.release()
    return np.array(rows)

def tracks():
    rec=pycolmap.Reconstruction(RIG/"intermediate/triangulated")
    info={i:(CAMS.index(im.name.split('/')[0]),seq_to_idx[int(Path(im.name).stem)]) for i,im in rec.images.items()}
    groups=[[] for _ in CAMS];cross=[]
    rng=np.random.default_rng(7611)
    for pid in rng.permutation(sorted(rec.points3D.keys())):
        pt=rec.points3D[int(pid)]
        if pt.track.length()<3:continue
        obs=[]
        for el in pt.track.elements:
            cam,k=info[el.image_id]
            uv=rec.images[el.image_id].points2D[el.point2D_idx].xy-.5
            obs.append([k,cam,*uv])
        obs=np.array(sorted(obs))
        cam=int(obs[0,1])
        if np.any(obs[:,1]!=cam):cross.append(obs)
        elif len(groups[cam])<1500:groups[cam].append(obs)
    return groups,cross

def rays(m,pix):
    uv=(pix-[319.5,207.5])/m[0]
    ray=np.c_[uv,1.-m[5]*(uv**2).sum(1)]@basis(*m[1:4])
    return ray/np.linalg.norm(ray,axis=1)[:,None]

def world_rays(m,k,pix):
    ray=rays(m,pix)
    ray[:,:2]=(rot[k]@ray[:,:2,None])[:,:,0]
    eyes=np.c_[poses[k,:2]+rot[k]@m[6:8],np.full(len(k),m[4])]
    return eyes,ray

def road_delta(m,t):
    i,j=t[:,:2].astype(int).T
    xy=ground(m,t[:,2:4])
    world=(rot[i]@xy[:,:,None])[:,:,0]+poses[i,:2]
    dest=((world-poses[j,:2])[:,None,:]@rot[j])[:,0]
    uv,z=project(m,np.c_[dest,np.zeros(len(i))])
    return np.nan_to_num(uv-t[:,4:6],nan=1000).clip(-1000,1000)

def scene_delta(m,t):
    i,j=t[:,:2].astype(int).T
    a,ra=world_rays(m,i,t[:,2:4]);b,rb=world_rays(m,j,t[:,4:6])
    n=np.cross(ra,b-a)
    return m[0]*(rb*n).sum(1)/np.maximum(1.e-6,np.linalg.norm(n,axis=1))

def blind_static(models,tracks):
    errs=[]
    for tr in tracks:
        k=tr[:,0].astype(int);cs=tr[:,1].astype(int)
        eyes=np.zeros((len(k),3));rays_=eyes.copy()
        for c in np.unique(cs):
            take=cs==c
            eyes[take],rays_[take]=world_rays(models[c],k[take],tr[take,2:])
        h=len(k)//2
        keep=np.arange(len(k))!=h
        q=np.eye(3)-rays_[keep,:,None]*rays_[keep,None,:]
        point=np.linalg.lstsq(q.sum(0),(q@eyes[keep,:,None]).sum(0)[:,0],rcond=1e-9)[0]
        xy=(point[:2]-poses[k[h],:2])@rot[k[h]]
        uv,z=project(models[cs[h]],np.r_[xy,point[2]])
        errs.append(float(np.linalg.norm(uv-tr[h,2:])) if z>.1 else 1e3)
    return errs

def summary(err):
    return np.percentile(err,[50,90]).round(4).tolist()

def write(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def simultaneous_matches():
    db=sqlite3.connect((RIG/"intermediate/features.db").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        images=dict(db.execute("select image_id,name from images"))
        keypoints={i:np.frombuffer(blob,np.float32).reshape(-1,cols)[:,:2].astype(float)-.5
                   for i,cols,blob in db.execute("select image_id,cols,data from keypoints") if blob}
        pairs={}
        for pid,blob in db.execute("select pair_id,data from two_view_geometries where rows>0"):
            a,b=divmod(pid,2147483647)
            ca,sa=images[a].split('/');cb,sb=images[b].split('/')
            if ca==cb or sa!=sb:continue
            ia,ib=np.frombuffer(blob,np.uint32).reshape(-1,2).T
            frame=seq_to_idx[int(Path(sa).stem)]//4
            pairs.setdefault((CAMS.index(ca),CAMS.index(cb)),[]).extend(
                np.column_stack([keypoints[a][ia],keypoints[b][ib],np.full(len(ia),frame)]))
        return {k:np.array(v) for k,v in pairs.items()}
    finally:db.close()

def pair_error(a,b,rows):
    def bearing(m,p):
        xy=(p-[319.5,207.5])/m[0];r=basis(*m[1:4])
        ray=np.c_[xy,1-m[5]*np.sum(xy*xy,axis=1)]@r
        jac=(r[None,:2,:]-2*m[5]*xy[:,:,None]*r[2])/m[0]
        return ray,jac
    la,ja=bearing(a,rows[:,:2]);lb,jb=bearing(b,rows[:,2:4]);offset=(b-a)[[6,7,4]]
    na=np.cross(lb,offset);nb=np.cross(offset,la)
    variance=((ja@na[:,:,None])**2+(jb@nb[:,:,None])**2).sum((1,2))
    return (la*na).sum(1)/np.sqrt(np.maximum(variance,1e-15))

def run():
    masks=json.loads((HW/"vehicle_tracks20_contact/traffic_masks.json").read_text())
    keys=sorted(int(p.stem) for p in (RIG/"intermediate/images/front").glob("*.jpg"))
    groups,cross=tracks()
    old=[np.asarray(BASE[c]) for c in CAMS];selected=[m.copy() for m in old]
    simultaneous=simultaneous_matches()
    road_train=[];road_test=[];background=[];holdouts=[]
    for cid,c in enumerate(CAMS):
        rows=sample_ground(c,keys,masks[c])
        road_train.append(rows[rows[:,-1]==0]);road_test.append(rows[rows[:,-1]==1])
        tr=groups[cid];holdouts.append(tr[::4])
        fit=[t for j,t in enumerate(tr) if j%4]
        background.append(np.array([[t[0,0],t[-1,0],*t[0,2:],*t[-1,2:]] for t in fit]))
        print("road & background",c,len(road_train[-1]),len(road_test[-1]),len(fit),flush=True)
    links={}
    for (a,b),v in simultaneous.items():
        train=v[(v[:,4].astype(int)//6)%3!=1]
        # Screen gross descriptor aliases around the pair's observed median.
        # A consistent offset from the old mount is precisely the signal to keep.
        e=pair_error(old[a],old[b],train)
        mid=np.median(e);mad=np.median(abs(e-mid))
        links[a,b]=train[abs(e-mid)<max(12.,5*mad)]
    def models(d):
        result=[m.copy() for m in old]
        for m,delta in zip(result,d.reshape(-1,6)):m[MOUNTS]+=delta
        return result
    scale=np.tile(SIGMA,len(CAMS))
    def residual(d):
        ms=models(d);parts=[]
        for i,m in enumerate(ms):
            parts.extend([road_delta(m,road_train[i]).ravel(),scene_delta(m,background[i])])
        for (a,b),v in links.items():
            # Corners matched in a single synchronized image pair share pose
            # and timing errors. Balance pairs per exposure instead of giving
            # a repeated treetop texture dozens of independent votes.
            n=np.bincount(v[:,4].astype(int))
            weights=1/np.sqrt(np.maximum(1,n[v[:,4].astype(int)]))
            parts.append(pair_error(ms[a],ms[b],v)*weights)
        parts.append(np.tile(d/scale,128))
        return np.concatenate(parts)
    # The soft mount priors set the scale; wide outer bounds prevent implausible
    # values without locking a well-observed angle at the first trial boundary.
    limit=np.tile([.60,.70,.32,8.,7.,7.],len(CAMS))
    opt=least_squares(residual,np.zeros_like(scale),x_scale=scale,loss="soft_l1",f_scale=1.2,
                      bounds=(-limit,limit),max_nfev=80)
    if not opt.success:raise RuntimeError(opt.message)
    d=opt.x
    proposed=models(d)
    report={}
    for i,c in enumerate(CAMS):
        test=road_test[i]
        a,b=[summary(np.linalg.norm(road_delta(m,test),axis=1)) for m in (old[i],proposed[i])]
        v,w=[summary(blind_static(ms,holdouts[i])) for ms in (old,proposed)]
        adopt=len(test)>=20 and np.all(abs(d.reshape(-1,6)[i])<.98*limit.reshape(-1,6)[i]) and b[0]<a[0] and b[1]<=a[1]+.15 and w[0]<=v[0]+.1 and w[1]<=v[1]+.25
        if adopt:selected[i]=proposed[i]
        report[c]=dict(candidate=proposed[i].tolist(),delta_xyz_m_ypr_deg=d.reshape(-1,6)[i].tolist(),
            within_outer_bounds=bool(np.all(abs(d.reshape(-1,6)[i])<.98*limit.reshape(-1,6)[i])),adopted=bool(adopt),
            road_train_pairs=len(road_train[i]),road_held_pairs=len(test),scene_train_tracks=len(background[i]),
            scene_held_tracks=len(holdouts[i]),road_median_p90_px=[a,b],static_median_p90_px=[v,w])
        print(c,report[c],flush=True)
    from itertools import product
    good=[i for i,c in enumerate(CAMS) if report[c]["adopted"]]
    pair_tests={k:v[(v[:,4].astype(int)//6)%3==1] for k,v in simultaneous.items()}
    def check_pair(models):
        return {k:summary(abs(pair_error(models[k[0]],models[k[1]],v))) for k,v in pair_tests.items() if len(v)}
    baseline=check_pair(old)
    candidates=[]
    for flags in product([False,True],repeat=len(good)):
        keep={idx for idx,flag in zip(good,flags) if flag}
        trial=[selected[j] if j in keep else m for j,m in enumerate(old)]
        metrics=check_pair(trial)
        if all(v[0]<=baseline[k][0]+.12 and v[1]<=baseline[k][1]+.35 for k,v in metrics.items()):
            candidates.append((-len(keep),sum(v[0] for v in metrics.values()),sorted(keep)))
    keep=min(candidates)[2]
    selected=[m if j in keep else old[j] for j,m in enumerate(selected)]
    for j,c in enumerate(CAMS):
        report[c]["passed_single_camera"]=report[c]["adopted"]
        report[c]["adopted"]=j in keep
    final_pairs=check_pair(selected)
    pair_report={" / ".join(CAMS[i] for i in k):dict(train=len(links[k]),held=len(pair_tests[k]),prior=baseline[k],active=final_pairs[k]) for k in final_pairs}
    print("active", [CAMS[j] for j in keep],"synchronous pairs",pair_report,flush=True)
    # Supplementary triangulation check; these tracks were not an explicit fit objective.
    for cs in sorted(set(tuple(sorted(set(t[:,1].astype(int)))) for t in cross)):
        subset=[t for t in cross if tuple(sorted(set(t[:,1].astype(int))))==cs]
        print("cross",cs,len(subset),summary(blind_static(old,subset)),summary(blind_static(selected,subset)),flush=True)
    cross_stats={}
    for t in cross:
        key=" / ".join(CAMS[i] for i in sorted(set(t[:,1].astype(int))))
        cross_stats.setdefault(key,[]).append(t)
    cross_stats={k:dict(tracks=len(v),prior=summary(blind_static(old,v)),active=summary(blind_static(selected,v))) for k,v in cross_stats.items()}
    write(OUT/"rig_20s_validation.json",dict(trajectory=str((RIG/"trajectory.csv").relative_to(HW)).replace('\\','/'),
          coordinates="right, forward, up in vehicle frame; angles yaw right, pitch down, roll as in calibrate_hw4_road.basis",
          scope="Fixed intrinsics, planar COLMAP trajectory; local mount estimates regularized to the starting rig. Background holdout excludes whole tracks from this mount fit, not from the pre-existing trajectory.",
          road_holdout="Every third disjoint block of six keyframes, with crossing pairs excluded.",
          road_gate="Bidirectional flow over four native exposures in masked road ROIs; coarse prior-flow consistency gate. Simultaneous SIFT pairs split by time block. Cross-camera fit uses equalized exposure weights. Validation includes all verified synchronous matches in the withheld blocks.",prior_sigma_xyz_m_ypr_deg=SIGMA.tolist(),cameras=report,synchronous_pair_check=pair_report,cross_camera_check=cross_stats))
    return dict(zip(CAMS,[m.tolist() for m in selected]))

if __name__=="__main__":
    fitted=run()
    write(OUT/"rig_20s_models.json",dict(parameters=["focal_px","yaw_right_deg","pitch_down_deg","roll_deg","height_m","division_k","x_right_m","y_forward_m"],
        image_size=[640,416],center_px=[319.5,207.5],models=fitted,validation="rig_20s_validation.json"))
