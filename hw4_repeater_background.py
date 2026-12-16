"""Re-estimate falsely near static left-repeater splats from temporal parallax."""
import base64
import json
from functools import lru_cache
from scipy.spatial import cKDTree

from hw4_joint_palm import ASSETS, DEST, rig, read_asset, source_drive, pose_sequence, np, cv2
from hw4_front_tree import flow
from hw4_sky_scene import session
from hw4_joint_palm import vehicle_orbit, labelled, imageio_ffmpeg, Scene, patch
import subprocess
import sys


def semantics(net, im):
    rgb=cv2.resize(im,(512,512))[:,:,::-1].astype("f")/255
    rgb=(rgb-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
    logits=net.run(None,{net.get_inputs()[0].name:np.ascontiguousarray(rgb.transpose(2,0,1)[None])})[0][0]
    return cv2.resize(logits.argmax(0).astype("u1"),(640,360),interpolation=cv2.INTER_NEAREST)


def correct(d,gray,s,uv,z,tags):
    v=d.view("left_repeater",s)
    rays=v.rays(uv)
    tracks=[]
    for sign in (-1,1):
        p=uv.astype("f"); good=np.ones(len(p),bool); prev=s
        for count in [2,4,6,8,10]:
            t=s+sign*count
            if t<372 or t>1090:break
            p,ok=flow(gray(prev),gray(t),p)
            good &=ok&(p[:,0]>3)&(p[:,0]<636)&(p[:,1]>3)&(p[:,1]<356)
            w=d.view("left_repeater",t)
            ab=rays@w.axes.T; off=(v.eye-w.eye)@w.axes.T
            q=(p-w.center)/w.focal
            a=ab[:,:2]-q*ab[:,2:]; b=q*off[2]-off[:2]
            tracks.append((a,b,good.copy(),w,p.copy()))
            prev=t
    a,b,g=[np.stack([row[k] for row in tracks]) for k in range(3)]
    w=g.astype(float)
    for _ in range(3):
        dep=(w*(a*b).sum(2)).sum(0)/np.maximum(1e-10,(w*(a*a).sum(2)).sum(0))
        xyz=v.eye+rays*dep[:,None]
        err=np.stack([np.linalg.norm(cam.project(xyz)[0]-p,axis=1) for _,_,_,cam,p in tracks])
        w=g/np.maximum(1,err/1.25)
    good=(g.sum(0)>=4)&(((err<2)*g).sum(0)>=.75*g.sum(0))&(dep>1)&(dep<140)
    # Interpolate only across nearby, same-class samples with a coherent inverse depth.
    pred=dep.copy();support=good.copy()
    for tag in np.unique(tags):
        loc=np.flatnonzero(good&(tags==tag)); need=np.flatnonzero(~good&(tags==tag))
        if len(loc)<6 or not len(need):continue
        dist,idx=cKDTree(uv[loc]).query(uv[need],k=6)
        ds=dep[loc[idx]];med=np.median(ds,axis=1)
        ok=(dist[:,-1]<22)&(np.max(np.abs(ds/med[:,None]-1),axis=1)<.25)
        pred[need[ok]]=med[ok];support[need[ok]]=True
    far=support&(pred>1.6*z)&(pred>z+3)&(pred<140)
    # Independent odd frames, never visited by the fitting flow chains.
    passed=np.zeros(len(z),bool);failed=passed.copy();evidence=[]
    for off in [-5,5]:
        t=s+off
        if not 372<=t<=1090:continue
        p,ok=flow(gray(s),gray(t),uv)
        w=d.view("left_repeater",t)
        eo=np.linalg.norm(w.project(v.eye+rays*z[:,None])[0]-p,axis=1)
        en=np.linalg.norm(w.project(v.eye+rays*pred[:,None])[0]-p,axis=1)
        passed|=ok&(en<3)&(eo>en+2);failed|=ok&(en>eo+1)
        evidence.append((eo,en,ok))
    keep=far&passed&~failed
    return keep,pred,evidence


def main():
    cam="left_repeater";d=source_drive(); cv2.setNumThreads(3)
    try:
        pts,route=read_asset(ASSETS/"full_scene_no_sky.js");pose_sequence(d,route)
        @lru_cache(maxsize=60)
        def gray(t):
            return cv2.cvtColor(d.frame(cam,t),cv2.COLOR_BGR2GRAY)
        net=session("segformer_b0_ade.onnx")
        groups=json.loads((rig.ROOT/"sky_scene/generation.json").read_text())["groups"]
        edited=[];replacement=[];rows=[];start=0
        for group in groups:
            end=start+group["new"]; ix=np.arange(start+group["ground_low_kept"],end);start=end
            if group["camera"]!=cam:continue
            s=group["seq"];v=d.view(cam,s);uv,z=v.project(pts["xyz"][ix])
            x,y=np.rint(uv).astype(int).T
            label=semantics(net,d.frame(cam,s))[np.clip(y,0,359),np.clip(x,0,639)]
            sel=(z>1.5)&(z<45)&(x>=0)&(x<640)&(y>=0)&(y<360)&np.isin(label,[0,1,2,4,17,32,93])
            ix,uv,z,label=ix[sel],uv[sel],z[sel],label[sel]
            if not len(ix):continue
            keep,dep,_=correct(d,gray,s,uv,z,label)
            part=pts[ix[keep]].copy();factor=(dep[keep]/z[keep])[:,None]
            part["xyz"]=v.eye+(part["xyz"]-v.eye)*factor
            part["axes"]=part["axes"].astype("f")*factor
            edited.append(ix[keep]);replacement.append(part)
            rows.append([s,len(ix),int(keep.sum())])
            if len(rows)%5==0:print(rows[-1],flush=True)
        ids=np.concatenate(edited);new=np.concatenate(replacement)
        assert len(np.unique(ids))==len(ids) and np.isfinite(new["xyz"]).all() and np.isfinite(new["axes"]).all()
        save(pts,ids,new)
        print("corrected",len(ids),"groups",rows,flush=True)
    finally:d.close()


def save(pts,ids,new):
    encode=lambda a:base64.b64encode(a.tobytes()).decode("ascii")
    payload=dict(count=len(pts),ids=ids.tolist(),old=encode(pts[ids]),new=encode(new))
    (ASSETS/"repeater_background.js").write_text("const repeaterBackground="+json.dumps(payload,separators=(",",":"))+";")
    np.savez_compressed(DEST/"repeater_background.npz",indices=ids,records=new)


def photometric(d, seq, xy, hypotheses):
    """Evaluate untracked patches at each proposed depth against interleaved images."""
    cam="left_repeater";v=d.view(cam,seq)
    offsets=np.array([(x,y) for x in (-3,0,3) for y in (-3,0,3)])
    uv=xy[:,None,:]+offsets; rays=v.rays(uv)
    def sample(im,coords):
        return cv2.remap(im,coords.astype("f"),None,cv2.INTER_LINEAR).astype("f")
    ref=sample(d.frame(cam,seq),uv)
    scores=[]
    for dt in (-7,7,-13,13):
        if not 372<=seq+dt<=1090:continue
        target=d.view(cam,seq+dt);im=d.frame(cam,seq+dt)
        costs=[]
        for depth in hypotheses.T:
            xyz=v.eye+rays*depth[:,None,None]
            q,z=target.project(xyz.reshape(-1,3));q=q.reshape(uv.shape)
            obs=sample(im,q)
            valid=(z.reshape(uv.shape[:2])>0)&(q[:,:,0]>1)&(q[:,:,0]<638)&(q[:,:,1]>1)&(q[:,:,1]<358)
            err=np.minimum(np.abs(ref-obs),70).mean(2)
            total=np.where(valid,err,0).sum(1)/np.maximum(1,valid.sum(1))
            costs.append(np.where(valid.sum(1)>=6,total,np.nan))
        scores.append(np.stack(costs,1))
    return np.stack(scores)


def refine():
    cam="left_repeater";d=source_drive();cv2.setNumThreads(3)
    try:
        pts,route=read_asset(ASSETS/"full_scene_no_sky.js");pose_sequence(d,route)
        with np.load(DEST/"repeater_background.npz") as current:
            ids=current["indices"];new=current["records"]
        original=set(ids.tolist());all_ids=[ids];all_new=[new]
        net=session("segformer_b0_ade.onnx");start=0;extra=0
        for g in json.loads((rig.ROOT/"sky_scene/generation.json").read_text())["groups"]:
            end=start+g["new"];ix=np.arange(start+g["ground_low_kept"],end);begin=start;start=end
            if g["camera"]!=cam:continue
            trained=(ids>=begin)&(ids<end);ix=ix[~np.isin(ix,ids[trained])]
            if not len(ix) or trained.sum()<6:continue
            s=g["seq"];v=d.view(cam,s);im=d.frame(cam,s);tags=semantics(net,im)
            uv,z=v.project(pts["xyz"][ix]);at,far=v.project(new[trained]["xyz"])
            def classes(uv):
                x,y=np.rint(uv).astype(int).T
                return tags[y.clip(0,359),x.clip(0,639)]
            label=classes(uv);anchor_label=classes(at)
            for tag in (0,1,2,4,17,32,93):
                a=np.flatnonzero(anchor_label==tag);b=np.flatnonzero((label==tag)&(z<24)&(z>1.5))
                if len(a)<6 or not len(b):continue
                distance,ni=cKDTree(at[a]).query(uv[b],k=6)
                ds=far[a[ni]];med=np.median(ds,axis=1)
                coherent=(distance[:,-1]<36)&(np.quantile(np.abs(ds/med[:,None]-1),.8,axis=1)<.22)
                eligible=coherent&(med>1.6*z[b])&(med>z[b]+3)
                b=b[eligible];med=med[eligible]
                if not len(b):continue
                costs=photometric(d,s,uv[b],np.column_stack((z[b],med)))
                near_cost,far_cost=costs[:,:,0],costs[:,:,1]
                # Reject proposals contradicted by a usable image. Out-of-frame is not evidence.
                supported=(far_cost<16)&((far_cost+2<near_cost)|~np.isfinite(near_cost))
                contradicted=(far_cost>near_cost+4)&(near_cost<14)
                take=(supported.sum(0)>=1)&~contradicted.any(0)
                b=b[take];dep=med[take]
                out=pts[ix[b]].copy();factor=(dep/z[b])[:,None]
                out["xyz"]=v.eye+(out["xyz"]-v.eye)*factor
                out["axes"]=out["axes"].astype("f")*factor
                all_ids.append(ix[b]);all_new.append(out);extra+=len(b)
        ids=np.concatenate(all_ids);new=np.concatenate(all_new)
        assert len(set(ids.tolist()))==len(ids) and len(original)+extra==len(ids)
        save(pts,ids,new);print("extra depth matches",extra,"total",len(ids),flush=True)
    finally:d.close()


def free_space():
    """Withhold unsupported near surfaces when separate cameras observe clear space through them."""
    d=source_drive();cv2.setNumThreads(3)
    try:
        pts,route=read_asset(ASSETS/"full_scene_no_sky.js");pose_sequence(d,route)
        with np.load(DEST/"repeater_background.npz") as edit:
            fixed=edit["indices"];new=edit["records"]
        groups=json.loads((rig.ROOT/"sky_scene/generation.json").read_text())["groups"]
        net=session("segformer_b0_ade.onnx")
        candidates=[];is_tree=[];start=0
        for g in groups:
            stop=start+g["new"];ix=np.arange(start+g["ground_low_kept"],stop);start=stop
            if g["camera"]!="left_repeater":continue
            ix=np.setdiff1d(ix,fixed,assume_unique=True)
            v=d.view("left_repeater",g["seq"]);uv,z=v.project(pts["xyz"][ix])
            xy=np.rint(uv).astype(int)
            cl=semantics(net,d.frame("left_repeater",g["seq"]))[xy[:,1].clip(0,359),xy[:,0].clip(0,639)]
            use=(z>1.5)&(z<24)&(pts["xyz"][ix,2]>.35)&np.isin(cl,[0,1,2,4,17,32,93])
            candidates.append(ix[use]);is_tree.append(cl[use]!=2)
        ids=np.concatenate(candidates);solid=np.concatenate(is_tree);xyz=pts["xyz"][ids]
        times=np.arange(372,1091,18);seen=np.zeros((len(times),len(ids)),bool)
        cameras=np.zeros(len(ids),"u1")
        for c in ("front","back","left_pillar"):
            in_camera=np.zeros(len(ids),bool)
            for j,s in enumerate(times):
                v=d.view(c,s);uv,z=v.project(xyz)
                use=np.flatnonzero((z>1.5)&(z<45)&(uv[:,0]>5)&(uv[:,0]<634)&(uv[:,1]>5)&(uv[:,1]<354))
                if not len(use):continue
                im=d.frame(c,s);cl=semantics(net,im)
                # An eroded road mask is only a free-space witness if the ray meets
                # the road behind the candidate. A clean sky patch must also be smooth.
                road=cv2.erode((cl==6).astype("u1"),np.ones((9,9),"u1"))
                gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                contrast=cv2.dilate(gray,np.ones((7,7),"u1"))-cv2.erode(gray,np.ones((7,7),"u1"))
                sky=cv2.erode((cl==2).astype("u1"),np.ones((9,9),"u1"))&(contrast<14)
                x,y=np.rint(uv[use]).astype(int).T
                rz=v.rays(uv[use])[:,2]
                ground=np.where(rz<-.001,(v.ground_z-v.eye[2])/np.minimum(-.001,rz),-1)
                through=((road[y,x]>0)&(ground>z[use]+1.5))|((sky[y,x]>0)&solid[use])
                seen[j,use[through]]=True;in_camera[use[through]]=True
            cameras+=in_camera
        enough=(seen.sum(0)>=3)|((cameras>=2)&(seen.sum(0)>=2))
        ix=ids[enough];records=pts[ix].copy();records["rgba"][:,3]=0
        print("unsupported near surfaces withheld",len(ix),flush=True)
        save(pts,np.r_[fixed,ix],np.r_[new,records])
    finally:d.close()


def reject_unconfirmed_near_layer():
    """Abstain on a near layer amid verified distant features unless parallax supports it."""
    d=source_drive();cv2.setNumThreads(3);cam="left_repeater"
    try:
        pts,route=read_asset(ASSETS/"full_scene_no_sky.js");pose_sequence(d,route)
        with np.load(DEST/"repeater_background.npz") as edit:
            fixed=edit["indices"];records=edit["records"]
        net=session("segformer_b0_ade.onnx");start=0;rejected=[]
        for g in json.loads((rig.ROOT/"sky_scene/generation.json").read_text())["groups"]:
            end=start+g["new"];ix=np.arange(start+g["ground_low_kept"],end);begin=start;start=end
            if g["camera"]!=cam:continue
            edited=(fixed>=begin)&(fixed<end);ix=np.setdiff1d(ix,fixed[edited])
            mapped=records[edited&(records["rgba"][:,3]>0)]
            if not len(ix) or len(mapped)<6:continue
            s=g["seq"];v=d.view(cam,s);raw=d.frame(cam,s);cl=semantics(net,raw)
            uv,z=v.project(pts["xyz"][ix]);at,dep=v.project(mapped["xyz"])
            def classes(p):
                x,y=np.rint(p).astype(int).T
                return cl[y.clip(0,359),x.clip(0,639)]
            names=classes(uv);anchors=classes(at);candidate=np.zeros(len(ix),bool)
            for tag in (0,1,2,4,17,32,93):
                b=np.flatnonzero((names==tag)&(z<20)&(pts["xyz"][ix,2]>.35))
                a=np.flatnonzero(anchors==tag)
                if not len(b) or len(a)<8:continue
                delta,nn=cKDTree(at[a]).query(uv[b],k=8);ds=dep[a[nn]]
                candidate[b]=(delta[:,-1]<44)&(np.min(ds,axis=1)>2*z[b])&(
                    np.quantile(ds,.75,axis=1)<1.45*np.quantile(ds,.25,axis=1))
            b=np.flatnonzero(candidate)
            if not len(b):continue
            gray=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
            confirmed=np.zeros(len(b),bool);tested=np.zeros(len(b),bool)
            for dt in (-6,-3,3,6):
                if not 372<=s+dt<=1090:continue
                w=d.view(cam,s+dt);old,_=w.project(pts["xyz"][ix[b]])
                far,_=w.project(v.eye+v.rays(uv[b])*2*z[b,None])
                q,ok=flow(gray,cv2.cvtColor(d.frame(cam,s+dt),cv2.COLOR_BGR2GRAY),uv[b])
                use=ok&(np.linalg.norm(far-old,axis=1)>3)
                err=np.linalg.norm(q-old,axis=1)
                confirmed |= use&(err<2.5);tested |= use&(err>4)
            rejected.extend(ix[b[tested&~confirmed]])
        extra=np.asarray(rejected,dtype=int);out=pts[extra].copy();out["rgba"][:,3]=0
        save(pts,np.r_[fixed,extra],np.r_[records,out])
        print("near layer contradicted by parallax",len(extra),flush=True)
    finally:d.close()


def compare():
    base,route=read_asset(ASSETS/"full_scene_no_sky.js")
    original=base.copy()
    with np.load(DEST.parent/"palm_guarded_patch.npz") as guard:
        for field in ("xyz","axes"):original[field][guard["indices"]]=guard[field]
    corrected=original.copy()
    with np.load(DEST/"repeater_background.npz") as fix:
        corrected[fix["indices"]]=fix["records"]
    scenes=[Scene(original)];scenes.append(Scene(corrected,scenes[0].ctx))
    positions=[sc.xyz for sc in scenes]
    groups=json.loads((rig.ROOT/"sky_scene/generation.json").read_text())["groups"]
    ends=np.cumsum([g["new"] for g in groups]);d=source_drive()
    labels=np.asarray([g["camera"]=="left_repeater" for g in groups])[np.searchsorted(ends,np.arange(len(base)),side="right")]
    depth=[]
    for pts in (original,corrected):
        z=np.zeros(len(base),"f");start=0
        for group,stop in zip(groups,ends):
            if group["camera"]=="left_repeater":
                z[start:stop]=d.view("left_repeater",group["seq"]).project(pts["xyz"][start:stop])[1]
            start=stop
        depth.append(z)
    # Same strip in both images, defined in the user's capture before examining the correction.
    poly=np.array([[305,48],[315,58],[333,74],[345,92],[403,112],[495,132],[565,124],[587,137],
                   [574,177],[548,189],[448,156],[389,139],[340,120],[310,91]],float)
    roi=np.zeros((360,640),"u1")
    cv2.fillPoly(roi,[np.rint(poly*1.0282+[17.45,48.3]).astype("i4")],1)
    output=DEST/"repeater_depth_20s.mp4";temp=output.with_suffix(".partial.mp4")
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-y","-f","rawvideo","-pix_fmt","bgr24",
         "-s","1280x386","-r","18","-i","-","-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",
         str(temp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE);scores=[]
    try:
        for i in range(len(route)):
            seq=372+2*i;eye,basis=vehicle_orbit(d,seq,180)
            _,_,origin,rot=d.chase(seq)
            corners=origin+np.array([[x-.42,y,.02] for x,y in [(-.96,-2.35),(.96,-2.35),(.96,2.35),(-.96,2.35)]])@rot.T
            q=(corners-eye)@basis.T
            outline=np.rint([320,180]+rig.F*q[:,:2]/q[:,2,None]*[1,-1]).astype(int)
            panels=[]
            with patch.object(rig,"orbit",return_value=(eye,basis)):
                for j,(sc,name) in enumerate(zip(scenes,("Before","Depth corrected"))):
                    sc.xyz=positions[j][:int(route[i,3])]
                    im=sc.draw(0)
                    if (q[:,2]>.4).all():cv2.polylines(im,[outline],True,(210,215,210),1,cv2.LINE_AA)
                    panels.append(labelled(im,f"{name}   {i/18:.2f} s   Ego orbit 180 deg"))
                    if i==162:
                        hit=sc.draw(0,True);h=hit[(hit>=0)&(roi!=0)]
                        arr=(original,corrected)[j];near=labels[h]&(depth[j][h]<16)&(arr["xyz"][h,2]>.45)
                        scores.append(int(near.sum()))
                pair=cv2.copyMakeBorder(np.hstack(panels),0,1,0,0,cv2.BORDER_CONSTANT)
                if i==162:
                    cv2.imwrite(str(DEST/"repeater_depth_9s.png"),pair)
                    print("near elevated pixels in marked region",scores,"area",int(roi.sum()),flush=True)
                proc.stdin.write(pair.tobytes())
            if i%90==0:print("comparison frame",i,flush=True)
    finally:d.close();proc.stdin.close();proc.wait()
    cap=cv2.VideoCapture(str(temp))
    assert proc.returncode==0 and sum(cap.read()[0] for _ in range(361))==360
    cap.release();temp.replace(output)


if __name__=="__main__":
    if "--compare" in sys.argv:compare()
    elif "--refine" in sys.argv:refine()
    elif "--free-space" in sys.argv:free_space()
    elif "--near-layer" in sys.argv:reject_unconfirmed_near_layer()
    else:main();refine();free_space();reject_unconfirmed_near_layer()
