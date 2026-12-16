"""Planar, metric rig SfM on clip_00. Camera mounts and lenses stay fixed."""
import json
from collections import Counter

from gs_drive_inputs import HW, cv2, np, basis, load
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from validate_hw4_next20_yellow import Reader, read_metadata
from hw4_frame_tracking import rotations
import duckdb

SOURCE = HW / "gs_drive_comparison/hw4_final_calibration_20s_640_4px"
OUT = SOURCE.parent / "hw4_rig_sfm_20s"
SEQS = np.arange(372, 1091, 2)
KEYS = np.unique(np.r_[SEQS[::4], SEQS[-1]])
MODELS = {c: np.array(p) for c,p in load(SOURCE/"calibration.json")["models"].items()}
CAMS = list(MODELS)


def telemetry():
    poses, angles, _ = read_metadata()
    return np.array([[*poses[s][0], np.deg2rad(angles[s])] for s in SEQS])


def indices():
    rows = duckdb.sql("select camera, frame_seq_no, frame_index from read_parquet(?) where clip_id='clip_00'",
                      params=[str(HW/"data/camera_frames.parquet")]).fetchall()
    return {c:{s:i for cam,s,i in rows if cam==c} for c in CAMS}


def tracks(cam, mapping, masks):
    detector = cv2.SIFT_create(nfeatures=1000, contrastThreshold=.015)
    matcher = cv2.BFMatcher()
    reader = Reader(cam,mapping)
    ended, active, desc = [], {}, None
    try:
        for t,s in enumerate(KEYS):
            im = reader.read(s)
            hsv = cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
            forbidden = cv2.inRange(hsv,(8,28,55),(45,255,255))
            for obj in masks[str(s)]:
                cv2.fillPoly(forbidden,[np.array(obj['poly'],np.int32)],255)
            if cam in ('front','left_pillar'):
                forbidden[198:]=255  # All pixels used by the two lane detectors are below here.
            forbidden=cv2.dilate(forbidden,np.ones((13,13),np.uint8))
            pts, new_desc=detector.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),255-forbidden)
            next_active={}
            if desc is not None and new_desc is not None and min(len(desc),len(new_desc))>=2:
                reverse={a.queryIdx:a.trainIdx for a,b in matcher.knnMatch(new_desc,desc,k=2)
                         if a.distance<.78*b.distance}
                for a,b in matcher.knnMatch(desc,new_desc,k=2):
                    if a.distance<.78*b.distance and reverse.get(a.trainIdx)==a.queryIdx:
                        next_active[a.trainIdx]=active.pop(a.queryIdx)
            ended.extend(v for v in active.values() if len(v)>=3)
            active={}
            for j,p in enumerate(pts):
                tr=next_active.get(j,[])
                tr.append((t,*p.pt))
                active[j]=tr
            desc=new_desc
        ended.extend(v for v in active.values() if len(v)>=3)
    finally:
        reader.cap.release()
    return ended


def scene(prior):
    masks=load(HW/"vehicle_tracks20_contact/traffic_masks.json")
    maps=indices()
    rot=rotations(prior[:,2])
    pts, obs, counts=[], [], {}
    for cid,cam in enumerate(CAMS):
        model=MODELS[cam]
        axes=basis(*model[1:4])
        eyes=np.c_[prior[:,:2]+rot@model[6:8],np.full(len(prior),model[4])]
        bins=Counter()
        for tr in sorted(tracks(cam,maps[cam],masks[cam]),key=len,reverse=True):
            arr=np.array(tr)
            t=arr[:,0].astype(int)
            uv=arr[:,1:3]
            cell=(t[0]//2,int(uv[0,0]//100),int(uv[0,1]//80))
            if bins[cell]>=2:
                continue
            distorted=(uv-[319.5,207.5])/model[0]
            denom=1-model[5]*np.sum(distorted**2,axis=1)
            if min(denom)<.32:
                continue
            xy=distorted/denom[:,None]
            ray=np.c_[xy,np.ones(len(t))]@axes
            ray[:,:2]=(rot[t]@ray[:,:2,None])[:,:,0]
            ray/=np.linalg.norm(ray,axis=1)[:,None]
            if np.linalg.norm(np.cross(ray[0],ray[-1]))<.022:
                continue
            proj=np.eye(3)-ray[:,:,None]*ray[:,None,:]
            point=np.linalg.solve(proj.sum(0),(proj@eyes[t,:,None]).sum(0)[:,0])
            vec=point-eyes[t]
            vec[:,:2]=(rot[t].transpose(0,2,1)@vec[:,:2,None])[:,:,0]
            q=vec@axes.T
            err=np.linalg.norm(q[:,:2]/q[:,2:]-xy,axis=1)*model[0]
            if q[:,2].min()<2 or q[:,2].max()>110 or np.median(err)>3.5 or err.max()>8:
                continue
            bins[cell]+=1
            obs.extend((k,cid,len(pts),*p) for k,p in zip(t,xy))
            pts.append(point)
        counts[cam]=sum(bins.values())
        print(cam,counts[cam],"triangulated",flush=True)
    assert min(counts.values())>0
    return np.array(pts),np.array(obs),counts


def refine(prior,points,obs):
    t,cam,land=obs[:,:3].astype(int).T
    model=np.array(list(MODELS.values()))[cam]
    basis_obs=np.array([basis(*m[1:4]) for m in MODELS.values()])[cam]
    n=len(prior)
    def residual(x):
        corr=x[:3*n].reshape(n,3)
        pose=prior+corr
        rot=rotations(pose[:,2])[t]
        vec=x[3*n:].reshape(-1,3)[land].copy()
        delta=vec[:,:2]-pose[t,:2]
        vec[:,:2]=(rot.transpose(0,2,1)@delta[:,:,None])[:,:,0]-model[:,6:8]
        vec[:,2]-=model[:,4]
        q=(basis_obs@vec[:,:,None])[:,:,0]
        res=(q[:,:2]/np.maximum(q[:,2:],.5)-obs[:,3:])*model[:,0:1]
        return np.r_[res.ravel(),(corr/[.8,.8,.025]).ravel(),
                     (np.diff(corr,axis=0)/[.065,.065,.004]).ravel(),
                     (np.diff(corr,n=2,axis=0)/[.035,.035,.0025]).ravel(),
                     corr[0]/[.001,.001,.0001]]
    x=np.r_[np.zeros(3*n),points.ravel()]
    rows=[]; cols=[]
    for j, (ti,li) in enumerate(zip(t,land)):
        for r in [2*j,2*j+1]:
            rows.extend([r]*6)
            cols.extend([3*ti+k for k in range(3)]+[3*n+3*li+k for k in range(3)])
    row=2*len(t)
    for width in [1,2,3]:
        for i in range(n-width+1):
            for k in range(3):
                for off in range(width):
                    rows.append(row);cols.append((i+off)*3+k)
                row+=1
    for k in range(3):
        rows.append(row);cols.append(k);row+=1
    pattern=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(row,len(x))).tocsr()
    opt=least_squares(residual,x,jac_sparsity=pattern,x_scale='jac',loss='soft_l1',f_scale=1.5,
                      max_nfev=45,tr_options={'maxiter':75},ftol=2e-5)
    def median_px(params):
        return float(np.median(np.linalg.norm(residual(params)[:2*len(t)].reshape(-1,2),axis=1)))
    print(opt.message,opt.nfev,median_px(x),median_px(opt.x),flush=True)
    return opt.x[:3*n].reshape(n,3),dict(iterations=opt.nfev,termination=opt.message,
                                         median_fit_px=[median_px(x),median_px(opt.x)])


def main():
    cv2.setNumThreads(3)
    OUT.mkdir(exist_ok=True)
    base=telemetry()
    prior=base[np.searchsorted(SEQS,KEYS)]
    points,obs,counts=scene(prior)
    delta,stats=refine(prior,points,obs)
    new=base+np.column_stack([np.interp(SEQS,KEYS,v) for v in delta.T])
    np.savetxt(OUT/'trajectory.csv',np.c_[SEQS,base,new],delimiter=',',fmt='%.9f',
               header='seq,before_x,before_y,before_yaw_rad,after_x,after_y,after_yaw_rad',comments='')
    (OUT/'fit.json').write_text(json.dumps(dict(**stats,tracks=counts,observations=len(obs),
                                  keyposes=len(KEYS),max_shift_m=float(np.linalg.norm(delta[:,:2],axis=1).max()),
                                  max_yaw_deg=float(np.rad2deg(abs(delta[:,2])).max())),indent=2))


if __name__=="__main__":
    main()
