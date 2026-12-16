"""Join the vehicle-side yellow paint in the two gaps bordering the left pillar."""
import json
import subprocess
from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import median_filter

from render_hw4_chase_ego_left42 import FFMPEG, H, W, OUTPUT as BASE, footprint_mask, outlines, planes
from render_hw4_surface_locked import screen_surface
from render_hw4_yellow_plan import (
    AX, DST, FRONT, PILLAR_MODEL, POSES, ROOT, SEQS, STATIONS, TRAIN_END,
    centers, front_stripe, label_canvas, photo, project, road_coords,
)
from render_hw4_left_coverage import rear_projection

OUTPUT = ROOT / "hw4_chase_left_yellow_join_5s.mp4"
profile = lru_cache(maxsize=90)(front_stripe)
FROZEN_LEFT = json.loads((DST/"left_yellow_alignment.json").read_text())
LEFT_ALIGNMENT_SEQ = int(SEQS[-1])


def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)


def pick_sources(seq,lo,hi):
    sample=np.arange(lo,hi+.051,.1)
    choices=[]
    for key in range(max(int(SEQS[0]),seq-72),seq,2):
        if key%6:continue
        obs=profile(key)
        values=np.interp(sample,STATIONS,obs,left=np.nan,right=np.nan)
        valid=np.isfinite(values)
        if valid.sum()<5:continue
        # Prefer a single past exposure covering both ends at useful resolution.
        pos,rot=POSES[key]
        xy=(np.array([(hi+lo)/2,2.7])@AX-pos)@rot
        cost=8*(1-valid.mean())+abs(xy[1]-12)/15
        choices.append((cost,key))
    return [k for _,k in sorted(choices)[:5]]


def profile_at(seq,station):
    obs=profile(seq)
    valid=np.isfinite(np.interp(station,STATIONS,obs,left=np.nan,right=np.nan))
    known=np.isfinite(obs)
    curve=median_filter(np.interp(STATIONS,STATIONS[known],obs[known]),size=5,mode="nearest")
    return np.interp(station,STATIONS,curve),valid


def sample_source(im,uv):
    u,v=uv.transpose(2,0,1).astype("f")
    return cv2.remap(im,(u+.5)*im.shape[1]/640-.5,(v+.5)*im.shape[0]/416-.5,cv2.INTER_LINEAR)


def repeater_anchor(seq,st,lat):
    along=np.arange(max(17,st-3.6),st-.30,.08)
    if len(along)<3:return None
    across=lat+np.arange(-.55,.56,.025)
    a,l=np.meshgrid(along,across,indexing="ij")
    pos,rot=POSES[seq]
    local=(np.stack((a,l),axis=-1)@AX-pos)@rot
    xyz=np.dstack((local,np.zeros(a.shape)))
    uv,z=rear_projection("left_repeater",xyz,LEFT_ALIGNMENT_SEQ,FROZEN_LEFT,None)
    b,g,r=sample_source(photo("left_repeater",seq),uv).astype("f").transpose(2,0,1)
    y=(r+g)/2-b
    ok=(z>0)&(uv[:,:,0]>4)&(uv[:,:,0]<635)&(uv[:,:,1]>4)&(uv[:,:,1]<411)
    k=6
    strength=y[:,k:-k]-np.maximum(y[:,:-2*k],y[:,2*k:])
    strength[~(ok[:,:-2*k]&ok[:,k:-k]&ok[:,2*k:])|(y[:,k:-k]<24)]=-100
    rows=np.flatnonzero(strength.max(axis=1)>13)
    if len(rows)<3:return None
    run=np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)
    runs=[v for v in run if len(v)>=3]
    if not runs:return None
    near=runs[-1][-4:]
    return along[near[-1]],float(np.median(across[k+strength[near].argmax(axis=1)]))


def patch_frame(seq,base,points,ground,protected):
    marks=centers("left_pillar",seq)
    if len(marks)<3:return None
    side=road_coords(PILLAR_MODEL,seq,marks)
    side=side[side[:,0]>=17]
    if len(side)<3:return None
    mid,pillar_lat=np.median(side,axis=0)
    cur=profile(seq)
    usable=np.flatnonzero(np.isfinite(cur)&(STATIONS>mid+.4)&(STATIONS<mid+8))
    if len(usable)<5:return None
    far=STATIONS[usable[0]]
    front_lat=np.median(cur[usable[:5]])
    near=repeater_anchor(seq,mid,pillar_lat)
    lo,near_lat=near if near else (side[:,0].min(),pillar_lat)
    keys=pick_sources(seq,lo-.45,far+.45)
    if not keys:return None
    pos,rot=POSES[seq]
    station,lateral=((points[:,:,:2]@rot.T+pos)@AX.T).transpose(2,0,1)
    # Interpolate in road metres between measured sections. Match the local
    # direction of travel at both ends without moving either camera image.
    upper=smooth((station-mid)/(far-mid))
    lower=smooth((mid-station)/max(.1,mid-lo))
    target=pillar_lat+(front_lat-pillar_lat)*upper+(near_lat-pillar_lat)*lower
    cross=abs(lateral-target)
    alpha=smooth((1.05-cross)/.33)*smooth((far+.35-station)/.42)*smooth((station-lo+.22)/.35)
    # Keep the actual pillar paint through the observed middle section.
    pillar_dist=np.maximum(side[:,0].min()-station,station-side[:,0].max())
    anchor=smooth((pillar_dist-.015)/.16)
    alpha*=ground & ~protected
    y,x=np.where(alpha>.001)
    if not len(y):return None
    roi=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    a=alpha[roi].copy()
    st,lat,ref=station[roi],lateral[roi],target[roi]
    taken=np.zeros(a.shape,bool)
    tex=np.zeros((*a.shape,3),np.uint8)
    for key in keys:
        line,seen=profile_at(key,st)
        src_world=np.stack((st,lat-ref+line),axis=-1)@AX
        past,r=POSES[key]
        xy=(src_world-past)@r
        uv,z=project(FRONT,np.dstack((xy,np.zeros(st.shape))))
        ok=seen&(z>0)&(uv[:,:,0]>=2)&(uv[:,:,0]<=637)&(uv[:,:,1]>=2)&(uv[:,:,1]<=413)
        use=~taken & ok & (a>0)
        if use.any():
            tex[use]=sample_source(photo("front",key),uv)[use]
            taken|=use
    # At the measured join, use the native current pillar exposure instead
    # of the previous composite (which contains a dark sensor-border tip).
    uv,z=project(PILLAR_MODEL,points[roi])
    u,v=uv.transpose(2,0,1)
    margin=np.minimum.reduce([u,639-u,v,415-v])
    side_rgb=sample_source(photo("left_pillar",seq),uv).astype("f")
    overlap=taken & (z>0) & (margin>1.5) & (abs(st-mid)<.6) & (cross[roi]<.55)
    if overlap.sum()>=12:
        delta=tex.astype("f")-side_rgb
        # Match exposure separately for paint and adjacent asphalt.
        paint=cross[roi]<.07
        asphalt=cross[roi]>.16
        common=np.median(delta[overlap],axis=0)
        gains=[np.median(delta[overlap&m],axis=0) if (overlap&m).sum()>=5 else common
               for m in (asphalt,paint)]
        ink=smooth((.16-cross[roi])/.09)[:,:,None]
        corrected=side_rgb+np.clip(gains[0]+ink*(gains[1]-gains[0]),-45,45)
        blend=((1-anchor[roi])*smooth((margin-1)/4)*(z>0)*smooth((.43-cross[roi])/.2))[:,:,None]
        # A dark sensor rim may be just inside the rectangular image bounds.
        # Discard it when the two exposures disagree after exposure matching.
        disagreement=np.max(abs(corrected-tex),axis=2)
        blend*=smooth((38-disagreement)/22)[:,:,None]
        tex=np.uint8(np.clip(np.rint(tex*(1-blend)+corrected*blend),0,255))
    a*=taken
    candidate=base.copy()
    candidate[roi]=np.rint(base[roi]*(1-a[:,:,None])+tex*a[:,:,None]).astype("uint8")
    mask=np.zeros((H,W),bool);mask[roi]=a>.001
    # Evaluate only rows spanning the upper connection, excluding observed anchors.
    test=ground & (station>mid+.16)&(station<far-.22)&(cross<.8)&~protected
    return candidate,mask,test,target,lateral


def ridge(frame,test,target,lateral):
    b,g,r=frame.astype(float).transpose(2,0,1)
    y=(r+g)*.5-b
    errors=[]; hits=0; total=0
    for row in np.flatnonzero(test.any(axis=1)):
        cols=np.flatnonzero(test[row])
        if len(cols)<12:continue
        j=cols[y[row,cols].argmax()]
        total+=1
        if j==cols[0] or j==cols[-1]:continue
        if y[row,j]<20:continue
        hits+=1
        ix=cols[abs(cols-j)<=4]
        weight=np.maximum(0,y[row,ix]-.45*y[row,j])
        errors.append(abs(np.average(lateral[row,ix]-target[row,ix],weights=weight)))
    return errors,hits,total


def run():
    cv2.setNumThreads(2)
    points,ground=screen_surface()
    protected=cv2.dilate(footprint_mask(outlines()[1]),np.ones((7,7),np.uint8))>0
    args=[FFMPEG,"-v","error"]
    dec=args+["-i",str(BASE),"-f","rawvideo","-pix_fmt","yuv420p","-"]
    enc=args+["-y","-f","rawvideo","-pix_fmt","yuv420p","-s","640x360","-r","18","-i","-","-an","-c:v","libx264","-qp","0","-preset","veryfast","-movflags","+faststart",str(OUTPUT)]
    body_check=footprint_mask(outlines()[1])>0
    cache={};rows=[]
    with subprocess.Popen(dec,stdout=subprocess.PIPE) as src, subprocess.Popen(enc,stdin=subprocess.PIPE) as dst:
        try:
            for seq in SEQS:
                raw=src.stdout.read(W*H*3//2)
                image=np.frombuffer(raw,np.uint8).reshape(H*3//2,W)
                base=cv2.cvtColor(image,cv2.COLOR_YUV2BGR_I420)
                patch=patch_frame(int(seq),base,points,ground,protected)
                if patch is None:
                    dst.stdin.write(raw);continue
                frame,mask,test,target,lateral=patch
                chroma=mask.reshape(H//2,2,W//2,2).any(axis=(1,3))
                for orig,new,change in zip(planes(image),planes(cv2.cvtColor(frame,cv2.COLOR_BGR2YUV_I420)),(mask,chroma,chroma)):
                    orig[change]=new[change]
                    dst.stdin.write(orig.tobytes())
                cache[int(seq)]=(test,target,lateral)
                rows.append(int(seq))
        finally:
            src.stdout.close();dst.stdin.close()
        if src.wait() or dst.wait():raise RuntimeError("encoding failed")
    a,b=[cv2.VideoCapture(str(path)) for path in (BASE,OUTPUT)]
    metrics=[[],[]];hits=np.zeros((2,2),int)
    for seq in SEQS:
        ok,old=a.read();valid,new=b.read()
        assert ok and valid and new.shape==(H,W,3) and np.array_equal(old[body_check],new[body_check])
        if seq not in cache:assert np.array_equal(old,new)
        if seq in cache and seq>TRAIN_END:
            for i,im in enumerate((old,new)):
                err,h,t=ridge(im,*cache[seq])
                metrics[i].extend(err);hits[i]+=[h,t]
        if seq==528:
            # Crop both panels from the decoded movies at precisely the same coordinates.
            imgs=[cv2.resize(im[167:282,153:286],(399,345),interpolation=cv2.INTER_NEAREST) for im in (old,new)]
            labels=label_canvas(798,40,[(12,5,"기존 경계",20,(235,238,230)),(411,5,"과거 전방 차선을 필러에 연결",20,(235,238,230))])
            cv2.imwrite(str(DST/"yellow_join_compare.png"),np.vstack((labels,np.hstack(imgs))))
    assert not a.read()[0] and not b.read()[0] and b.get(5)==18
    print("updated exposures",len(rows),rows[0],rows[-1],"detected/eligible rows",hits.tolist(),"median cm", [round(float(np.median(m))*100,2) for m in metrics])
    a.release();b.release()


if __name__=="__main__":
    run()
