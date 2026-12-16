"""Fit the same local palm splats across the calibrated 20-second rig."""
import json
import subprocess
from collections import Counter
from unittest.mock import patch

from scipy.spatial import cKDTree
from hw4_palm_register import OUT, ASSETS, read_asset, source_drive, rig, Scene, cv2, np, imageio_ffmpeg
import torch

DEST = OUT / "shared_fit"
STRIDE = 9
TRAIN_PIXELS = 160
F = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)


def state():
    scene, route = read_asset(ASSETS / "full_scene_no_sky.js")
    scene = scene[:int(route[162, 3])].copy()
    guard = np.load(OUT / "palm_guarded_patch.npz")
    for field in ("xyz", "axes"):
        scene[field][guard["indices"]] = guard[field]
    local = np.load(OUT / "palm_whole_patch.npz")
    ids = local["indices"]
    seed = scene[ids].copy()
    for field in ("xyz", "axes"):
        seed[field] = local[field]
    return scene, route, ids, seed, local["kind"]


def pose_sequence(d, route):
    # All camera timestamps inside the existing COLMAP path; interpolate only between supplied poses.
    seq = rig.TRAJ[:, 0].astype(int)
    times = np.arange(seq[0], seq[-1]+1)
    idx = times-d.first
    for axis in (0,1):
        d.pos[idx,axis] = np.interp(times,seq,route[:,axis])
    d.yaw[idx] = np.interp(times,seq,np.unwrap(route[:,2]))
    return times


def camera_draw(renderer, view):
    basis = view.axes.copy()
    basis[1] *= -1
    with patch.object(rig, "orbit", return_value=(view.eye,basis)), patch.object(rig, "F", view.focal):
        return renderer.draw(0)


def observations(d, times, scene, ids, seed):
    rng = np.random.default_rng(481)
    # The frozen surrounding scene supplies approximate background colours for sparse training rays.
    foot = np.array(json.loads((OUT/"palm_whole_report.json").read_text())["foot_xyz"])
    nearby = np.linalg.norm(scene["xyz"][:,:2]-foot[:2],axis=1)<32
    nearby[ids] = False
    context = Scene(scene[nearby])
    rows=[]; test=[]; inventory={}
    for cam in d.cams:
        used=[]
        for t in times:
            if t not in d.index[cam]:
                continue
            v=d.view(cam,t)
            uv,z=v.project(seed["xyz"])
            inside=(z>.7)&(uv[:,0]>1)&(uv[:,0]<638)&(uv[:,1]>1)&(uv[:,1]<358)
            if not inside.any():
                continue
            raw=d.frame(cam,t)
            loc=np.flatnonzero(inside)
            x,y=np.rint(uv[loc]).astype(int).T
            loc=loc[np.max(raw[y,x],axis=1)>8]
            if not len(loc):
                continue
            # Odd exposures were absent from the original even-frame front depth fit.
            held=t%2==1 and t%STRIDE in (4,5)
            used.append([int(t),len(loc),"test" if held else "fit"])
            if held:
                test.append((cam,int(t)))
                continue
            near_ids=np.flatnonzero(z>.7)
            chosen=rng.choice(loc,TRAIN_PIXELS)
            radius=np.linalg.norm(seed["axes"][chosen,:3].astype(float),axis=1)*v.focal/z[chosen]
            xy=np.rint(uv[chosen]+rng.normal(size=(len(chosen),2))*np.clip(radius[:,None],1.,8.)).astype(int)
            xy=np.clip(xy,[0,0],[639,359])
            bg=camera_draw(context,v)
            # Sky is transparent in the scene. Supply the image sky colour to transparent samples.
            blank=np.all(bg==[19,16,14],axis=2)
            sky=np.median(raw[:28].reshape(-1,3),axis=0)
            bg[blank]=sky
            _,nn=cKDTree(uv[near_ids]).query(xy,k=min(24,len(near_ids)))
            nn=near_ids[nn.reshape(len(xy),-1)]
            if nn.shape[1]<24:
                nn=np.pad(nn,((0,0),(0,24-nn.shape[1])),constant_values=-1)
            X,Y=xy.T
            rows.append((cam,int(t),v.eye,v.axes,v.focal,xy,nn,raw[Y,X,::-1].copy()/255,
                         bg[Y,X,::-1].copy()/255))
        inventory[cam]=used
        print(cam, len(used),"source frames",flush=True)
    (DEST/"observations.json").write_text(json.dumps(inventory))
    return rows,test


def fit(rows, seed):
    torch.set_num_threads(4)
    rng=np.random.default_rng(4809)
    eyes,poses,focals,samples,neighbours,targets,background=[np.stack(a) for a in zip(*[r[2:] for r in rows])]
    eyes,poses,focals,samples,targets,background=map(F,(eyes,poses,focals,samples,targets,background))
    neighbours=torch.tensor(neighbours,dtype=torch.long)
    base=F(seed["xyz"].copy())
    axes=F(seed["axes"].astype("f").reshape(-1,2,3))
    rgba=F(seed["rgba"].astype("f")/255)
    shift=torch.nn.Parameter(torch.zeros_like(base))
    scale=torch.nn.Parameter(torch.zeros(len(base),2,1))
    paint=torch.nn.Parameter(torch.zeros_like(rgba))
    opt=torch.optim.Adam([{"params":[shift],"lr":.012},{"params":[scale],"lr":.018},
                          {"params":[paint],"lr":.012}])
    def params():
        return base+.5*shift.tanh(), axes*(.7*scale.tanh()).exp(), (rgba+.30*paint.tanh()).clamp(.005,.995)
    # One optimizer and one set of world-space parameters for every camera and every epoch.
    cameras=np.array([r[0] for r in rows]);counts=Counter(cameras)
    for epoch in range(8):
        order=rng.permutation(len(rows)); losses=[]
        for batch in np.array_split(order, int(np.ceil(len(rows)/5))):
            xyz,ab,colour=params()
            q=(xyz[None]-eyes[batch,None])@poses[batch].transpose(1,2)
            depth=q[:,:,2].clamp(min=.6)
            rel=q[:,:,:2]/depth[:,:,None]
            uv=rel*focals[batch,None,None]+torch.tensor([319.5,179.5])
            tangents=torch.einsum("nkj,bij->bnki",ab,poses[batch])
            jac=(tangents[:,:,:,:2]-rel[:,:,None,:]*tangents[:,:,:,2:])*(
                focals[batch,None]/depth)[:,:,None,None]
            cov=jac.transpose(-1,-2)@jac
            cov=cov+torch.eye(2)*.36
            col=colour
            # Sparse evaluation of the local differentiable Gaussian rasterizer.
            pix=rng.choice(TRAIN_PIXELS,72,replace=False)
            nn=neighbours[batch][:,pix]; ix=torch.arange(len(batch))[:,None,None]
            valid=nn>=0; nn=nn.clamp_min(0)
            perm=depth[ix,nn].argsort(-1); nn=nn.gather(-1,perm); valid=valid.gather(-1,perm)
            delta=samples[batch][:,pix,None]-uv[ix,nn]
            c=cov[ix,nn]; a,b,e=c[...,0,0],c[...,0,1],c[...,1,1]
            dx,dy=delta.unbind(-1)
            k=(e*dx*dx-2*b*dx*dy+a*dy*dy)/(a*e-b*b).clamp_min(.01)
            alpha=torch.exp(-.5*k.clamp_min(0))*col[nn,3]*valid*(k<8)
            tr=(1-alpha).cumprod(-1)
            weights=alpha*torch.cat((torch.ones_like(tr[:,:,:1]),tr[:,:,:-1]),-1)
            rgb=(weights[...,None]*col[nn,:3]).sum(-2)+tr[:,:,-1,None]*background[batch][:,pix]
            per_view=(rgb-targets[batch][:,pix]).abs().mean((1,2))
            weight=F([len(rows)/(len(counts)*counts[cameras[i]]) for i in batch]).sqrt()
            loss=(per_view*weight).mean()+.006*shift.tanh().square().mean()+.002*scale.tanh().square().mean()
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        print("epoch",epoch+1,round(np.mean(losses),5),flush=True)
    xyz,ab,col=params()
    result=seed.copy()
    result["xyz"]=xyz.detach().numpy()
    result["axes"]=ab.detach().numpy().reshape(-1,6)
    result["rgba"]=np.rint(255*col.detach().numpy()).astype("uint8")
    return result


def labelled(image,label):
    header=np.full((25,image.shape[1],3),24,"u1")
    cv2.putText(header,label,(5,18),0,.48,(235,235,235),1,cv2.LINE_AA)
    return np.vstack((header,image))


def vehicle_orbit(d, seq, degrees):
    eye, aim, origin, rotation = d.chase(seq)
    pivot = origin + rotation @ np.array([-.42, 0., .54])
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c,s,0],[-s,c,0],[0,0,1]])
    eye = pivot + turn @ (eye-pivot)
    aim = pivot + turn @ (aim-pivot)
    forward = aim-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward,[0,0,1])
    right /= np.linalg.norm(right)
    return eye,np.array([right,np.cross(right,forward),forward])


def evaluate(d,scene,ids,seed,new,test,kind,route):
    data=[scene,scene.copy(),scene.copy()]
    data[1][ids]=seed;data[2][ids]=new
    scenes=[Scene(data[0])]
    scenes.extend(Scene(x,scenes[0].ctx) for x in data[1:])
    rows=[];examples={}
    for cam,t in test:
        v=d.view(cam,t);raw=d.frame(cam,t)
        uv,z=v.project(seed["xyz"])
        mask=np.zeros(raw.shape[:2],"u1")
        for xy,dep in zip(uv,z):
            if dep>.7 and -8<xy[0]<648 and -8<xy[1]<368:
                cv2.circle(mask,tuple(np.rint(xy).astype(int)),max(2,min(9,round(v.focal*.11/dep))),1,-1)
        use=(mask>0)&(raw.max(2)>8)
        if not use.any():continue
        ims=[camera_draw(s,v) for s in scenes]
        errors=[float(np.abs(im.astype(float)-raw)[use].mean()) for im in ims]
        rows.append(dict(camera=cam,seq=t,pixels=int(use.sum()),mae=errors))
        # Show the largest measured target region for each contributing camera.
        if cam not in examples or use.sum()>examples[cam][0]:
            ys,xs=np.where(use); w=max(60,int(np.ptp(xs))+14);h=max(80,int(np.ptp(ys))+14)
            w=min(640,w);h=min(360,h)
            x=int(np.clip((xs.min()+xs.max()-w)//2,0,640-w));y=int(np.clip((ys.min()+ys.max()-h)//2,0,360-h))
            ratio=min(285/w,226/h);size=(max(1,round(ratio*w)),max(1,round(ratio*h)))
            tiles=[]
            for im,title in zip([raw]+ims,["Source","Viewer baseline","Front seed","Joint fit"]):
                tile=np.full((230,292,3),19,"u1");small=cv2.resize(im[y:y+h,x:x+w],size)
                tile[:size[1],:size[0]]=small
                tiles.append(labelled(tile,title+"  "+cam+" "+str(t)))
            examples[cam]=(use.sum(),np.hstack(tiles))
    cv2.imwrite(str(DEST/"heldout.jpg"),np.vstack([x[1] for x in examples.values()]))
    foot=np.array(json.loads((OUT/"palm_whole_report.json").read_text())["foot_xyz"])
    tree_axis=np.array(json.loads((OUT/"palm_whole_report.json").read_text())["axis"])
    toward=route[162,:2]-foot[:2];toward/=np.linalg.norm(toward)
    overhang=[]
    for pts in [scene[ids],seed,new]:
        p=pts["xyz"][kind==2]
        front=(p[:,:2]-foot[:2]-(p[:,2,None]-foot[2])*tree_axis[:2])@toward
        overhang.append(dict(over_2m=int(sum(front>2)),max_m=float(front.max()),p90=float(np.quantile(front,.9))))
    def orbit(deg):
        return vehicle_orbit(d,696,deg)
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-f","rawvideo","-pixel_format","bgr24",
         "-video_size","1280x386","-framerate","18","-i","-","-c:v","libx264","-crf","16",
         "-pix_fmt","yuv420p","-movflags","+faststart",str(DEST/"ego_orbit_9s.mp4")]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE);still=[];frames=0
    try:
        with patch.object(rig,"orbit",orbit):
            for deg in range(0,181,3):
                pair=np.hstack([labelled(sc.draw(deg),f"{name}   Ego orbit   9.00 s   {deg} deg") for sc,name in
                                ((scenes[0],"Viewer baseline"),(scenes[2],"Joint fit"))])
                frame=cv2.copyMakeBorder(pair,0,1,0,0,cv2.BORDER_CONSTANT)
                if deg in (0,90,180):still.append(pair)
                repetitions=14 if deg in (0,90,180) else 1
                for _ in range(repetitions):proc.stdin.write(frame.tobytes());frames+=1
    finally:proc.stdin.close();proc.wait()
    cap=cv2.VideoCapture(str(DEST/"ego_orbit_9s.mp4"))
    assert proc.returncode==0 and sum(cap.read()[0] for _ in range(frames+1))==frames
    cap.release();cv2.imwrite(str(DEST/"ego_orbit_angles.jpg"),np.vstack(still))
    return rows,overhang


def main():
    DEST.mkdir(exist_ok=True)
    d=source_drive()
    try:
        scene,route,ids,seed,kind=state()
        times=pose_sequence(d,route)
        rows,test=observations(d,times,scene,ids,seed)
        assert not set((r[0],r[1]) for r in rows).intersection(test)
        new=fit(rows,seed)
        assert np.isfinite(new["xyz"]).all() and np.isfinite(new["axes"]).all()
        np.savez_compressed(DEST/"shared_gaussians.npz",indices=ids,records=new)
        scores,extent=evaluate(d,scene,ids,seed,new,test,kind,route)
        report=dict(training=Counter(r[0] for r in rows),test=Counter(r["camera"] for r in scores),
                    anchors=len(ids),leaf_count=int(sum(kind==2)),stages=["guarded","front_seed","joint"],
                    overhang=extent,heldout=scores)
        (DEST/"result.json").write_text(json.dumps(report,indent=2))
        print(report["training"],report["test"],extent,flush=True)
    finally:d.close()


if __name__=="__main__":main()
