"""Refine the observed median stripe and the left-side history seam of clip_00."""
import json
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from render_hw4_registered_history import (
    AX, FIRST, FRONT, PILLAR_MODEL, PX_X, PX_Y, ROOT, SEQS,
    dynamic_mask, history_inputs, paint_centers, pillar_paint, road, road_coords,
    screen_surface, writer,
)
from render_hw4_full_overlap import CAMS, EXTRA, LEFT, RIGHT, live_frames, rear_projection, sample

PATCH=np.s_[0:209,53:267]
CAMERAS=(("front",FRONT),("left_pillar",PILLAR_MODEL))
# Additional foreground tracks from the same clip before the output begins,
# in the 300x195 inspection view. Each rectangle follows a moving vehicle.
TRACKS={
    "front":[[(192,101,59,169,132),(228,64,56,140,131),(258,12,49,97,126),
              (288,0,49,65,131),(318,0,50,35,124),(348,0,51,43,122),(370,0,56,50,121)],
             [(216,121,89,146,113),(228,145,89,189,119),(258,184,95,248,132),(282,283,102,314,136)]],
    "left_pillar":[[(198,205,70,235,98),(228,178,68,207,99),(258,127,69,153,104),
                    (288,53,70,100,108),(318,-8,72,35,120)],
                   [(306,251,67,282,95),(336,249,68,282,99),(354,267,62,299,104),
                    (370,251,61,301,113)]]
}


def extra_objects(cam,s,u,v):
    mask=dynamic_mask(cam,s,u,v)
    for track in TRACKS[cam]:
        k=np.array(track)
        if k[0,0]<=s<=k[-1,0]:
            l,t,r,b=[np.interp(s,k[:,0],a)*640/300 for a in k[:,1:].T]
            mask|=(u>l-5)&(u<r+5)&(v>t-5)&(v<b+5)
    return mask


def bridge(seq,points,visible,live,poses,sources):
    pos,rot=poses[seq]
    world=points[:,:,:2]@rot.T+pos
    # Choose independent keyframes instead of voting between adjacent pixels
    # of a two-frame pair. Selection cost is averaged over a neighbourhood.
    keys=range((seq-1)//6*6,max(FIRST-1,seq-248),-12)
    imgs=[];masks=[];ages=[]
    missing=~visible
    for cam,model in CAMERAS:
        for s in keys:
            if (cam,s) not in sources:continue
            p,r=poses[s]
            uv,z=road.project(model,np.dstack(((world-p)@r,points[:,:,2])))
            u,v=uv.transpose(2,0,1).astype("f")
            valid=(z>.5)&(u>5)&(u<634)&(v>5)&(v<410)&~extra_objects(cam,s,u,v)
            if np.count_nonzero(valid&missing)<80:continue
            rgb=cv2.remap(sources[cam,s],(u+.5)*1.5-.5,(v+.5)*1.5-.5,cv2.INTER_LINEAR)
            imgs.append(rgb);masks.append(valid);ages.append(seq-s)
    if len(imgs)<3:return np.zeros_like(live),np.zeros_like(visible)
    valid=np.stack(masks); support=valid.sum(axis=0)
    # Use medians only to distinguish transients. Copy colour from a single
    # real keyframe at each selected pixel to keep trees and paint detailed.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        median=np.nan_to_num(np.nanmedian(np.where(valid[:,:,:,None],np.stack(imgs),np.nan).astype('f'),axis=0))
    dst=np.zeros_like(live);best=np.full(support.shape,1e5,np.float32)
    for rgb,ok,age in zip(imgs,masks,ages):
        mask=ok.astype("f")
        error=np.mean(abs(rgb-median),axis=2).clip(0,65)
        cost=cv2.boxFilter(error*mask,-1,(21,15))/np.maximum(.001,cv2.boxFilter(mask,-1,(21,15)))
        votes=(support>=3)&ok
        quality=cost+.09*error+.016*age+9*np.maximum(0,1-cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,3)/12)
        take=votes&(quality<best)&(error<54)
        best[take]=quality[take];dst[take]=rgb[take]
    return dst,best<1e4


def register_patch(history,support,live,visible):
    # Match textured patches on both banks. Extrapolate the measured
    # displacement into the missing strip. Reject ambiguous flat-sky matches.
    h,w=support.shape
    common=cv2.erode((support&visible).astype('uint8'),np.ones((11,11),np.uint8))
    lum=lambda a:cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    src,ref=lum(history),lum(live)
    pts=cv2.goodFeaturesToTrack(ref,160,.008,7,mask=common)
    if pts is None:return history,support
    anchors=np.zeros((h,w,3),'f')
    for x,y in np.rint(pts[:,0]).astype(int):
        a,b=max(0,x-19),min(w,x+20)
        t,u=max(0,y-15),min(h,y+16)
        if min(x,y,w-1-x,h-1-y)<5:continue
        template=ref[y-5:y+6,x-5:x+6]
        scores=cv2.matchTemplate(src[t:u,a:b],template,cv2.TM_CCOEFF_NORMED)
        valid=cv2.erode(support[t:u,a:b].astype('uint8'),np.ones((11,11),np.uint8))[5:-5,5:-5]
        scores[valid==0]=-1
        _,score,_,(dx,dy)=cv2.minMaxLoc(scores)
        if score<.80:continue
        dx+=a+5-x;dy+=t+5-y
        if dx*dx+dy*dy>180:continue
        anchors[y,x]=[dx*score,dy*score,score]
    spread=cv2.GaussianBlur(anchors,(0,0),16)
    flow=spread[:,:,:2]/np.maximum(spread[:,:,2:],.00009)
    yy,xx=np.indices((h,w),dtype='f')
    mx=xx+flow[:,:,0];my=yy+flow[:,:,1]
    return cv2.remap(history,mx,my,cv2.INTER_LINEAR),cv2.remap(support.astype('f'),mx,my,cv2.INTER_LINEAR)>.999


def balance_patch(history,support,live,visible):
    mask=support&~visible
    if not mask.any():return history
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    v=visible.astype('f')
    # Match the actual adjacent image across the join, including when the two
    # cameras have different white balance. Transport only low-frequency colour.
    adjacent=mask&(cv2.dilate(v,kernel)>.5)
    if not adjacent.any():return history
    avg=cv2.GaussianBlur(live.astype('f')*v[:,:,None],(0,0),4)/np.maximum(.02,cv2.GaussianBlur(v,(0,0),4)[:,:,None])
    smooth=cv2.GaussianBlur(history.astype('f')*support[:,:,None],(0,0),4)/np.maximum(.05,cv2.GaussianBlur(support.astype('f'),(0,0),4)[:,:,None])
    err=np.clip(avg-smooth,-40,40)
    idx=distance_transform_edt(~adjacent,return_distances=False,return_indices=True)
    field=cv2.GaussianBlur(err[idx[0],idx[1]],(0,0),5)
    return np.clip(history.astype('f')+field,0,255).astype(np.uint8)


def join_edges(image,live,mask):
    # Keep measured texture gradients, solving only for a smooth additive RGB
    # offset. Neighbouring live samples set the boundary values. No unobserved
    # pixel is added to the support mask.
    y,x=np.where(mask)
    if not len(x):return image
    h,w=mask.shape
    ids=np.full((h,w),-1,int)
    ids[y,x]=np.arange(len(y))
    diag=np.full(len(y),.001)
    rhs=np.zeros((len(y),3))
    ii=[];jj=[]
    for dy,dx in ((0,-1),(0,1),(-1,0),(1,0)):
        ny=y+dy;nx=x+dx
        k=np.flatnonzero((ny>=0)&(ny<h)&(nx>=0)&(nx<w))
        diag[k]+=1
        target=ids[ny[k],nx[k]]
        inside=target>=0
        ii.append(k[inside]);jj.append(target[inside])
        edge=k[~inside]
        # At a seam keep only a small one-sided scene gradient. This prevents
        # the colour of a misprojected tree/vehicle from bleeding into the sky.
        iy=np.clip(y[edge]-dy,0,h-1);ix=np.clip(x[edge]-dx,0,w-1)
        gradient=(image[y[edge],x[edge]].astype(float)-image[iy,ix]).clip(-7,7)
        rhs[edge]+=live[ny[edge],nx[edge]].astype(float)-image[y[edge],x[edge]]-gradient
    i=np.concatenate(ii);j=np.concatenate(jj);n=np.arange(len(y))
    lap=coo_matrix((np.r_[-np.ones(len(i)),diag],(np.r_[i,n],np.r_[j,n])),shape=(len(n),len(n))).tocsc()
    delta=splu(lap).solve(rhs)
    out=image.copy()
    out[y,x]=np.clip(image[y,x]+delta.clip(-36,36),0.,255).astype(np.uint8)
    return out


def align_median(img,status,domain,points,ground,seq,target):
    pos,rot=road.POSES[seq]
    station,lateral=((points[:,:,:2]@rot.T+pos)@AX.T).transpose(2,0,1)
    area=ground&(station>18)&(abs(lateral-target)<1.35)
    observed,good=paint_centers(img,domain,area,True)
    rows=np.arange(len(observed))
    u=np.rint(observed).astype(int).clip(0,639)
    good&=(points[rows,u,1]<28)&(points[rows,u,1]>-2.3)
    keep=rows[good]
    if len(keep)<8:return img,status
    scale=np.gradient(lateral,axis=1)[rows,u]
    correction=((target-lateral[rows,u])/np.maximum(scale,.002)).clip(-32,32)
    # A common lateral reference shifts the entire painted strip, including
    # its current front-camera section. The chase camera and rig stay fixed.
    knots=[np.median(correction[keep[abs(keep-y)<=3]]) for y in keep]
    dx=np.interp(rows,keep,knots)
    proper=ground*np.clip((station-17)/2,0,1)*np.clip((27-points[:,:,1])/6,0,1)
    proper*=np.clip((1.8-abs(lateral-target))/.75,0,1)*np.clip((points[:,:,1]+2.5)/.8,0,1)
    mx=(PX_X-dx[:,None]*proper).astype("f")
    new=cv2.remap(img,mx,PX_Y,cv2.INTER_LINEAR)
    valid=cv2.remap(domain.astype('f'),mx,PX_Y,cv2.INTER_LINEAR)>.999
    out=img.copy()
    use=domain&valid&(proper>0)
    out[use]=new[use]
    mapped_status=cv2.remap(status,mx,PX_Y,cv2.INTER_NEAREST)
    status[use]=mapped_status[use]
    return out,status


def rear_rim_fix(points):
    # At the bottom of the output the rear recording includes a permanent
    # black lens border. Identify only dark components connected to its rim.
    image=cv2.imread(str(ROOT/"pickup/back"/f"{int(SEQS[0])}.jpg"))
    black=(image.max(axis=2)<17).astype(np.uint8)
    _,labels=cv2.connectedComponents(black)
    outer=np.unique(np.r_[labels[-1],labels[:,0],labels[:,-1]])
    rim=np.isin(labels,outer[outer>0]).astype('f')
    uv,z=rear_projection("back",points,int(SEQS[-1]),None,None)
    u,v=uv.transpose(2,0,1).astype('f')
    remapped=cv2.remap(rim,(u+.5)*image.shape[1]/640-.5,(v+.5)*image.shape[0]/416-.5,cv2.INTER_LINEAR)
    holes=(remapped>.5)&(z>0)&(u>=0)&(u<=639)&(v>=0)&(v<=415)
    y0=np.flatnonzero(holes.any(axis=1)).min()
    region=points[y0:]
    yf,rf=[json.loads((road.DST/n).read_text()) for n in ("left_yellow_alignment.json","right_repeater_alignment.json")]
    road.MODELS[LEFT]=PILLAR_MODEL
    road.MODELS[RIGHT]=np.array(json.loads((road.DST/"measurements.json").read_text())["local_right_model"])
    maps={cam:road.project(road.MODELS[cam],region) for cam in (LEFT,"front")}
    for cam,ref in zip(EXTRA[:2],(550,462)):
        maps[cam]=rear_projection(cam,region,ref,yf,rf)
    def repair(seq,img,status):
        pos,rot=road.POSES[seq]
        maps[RIGHT]=road.road_projection(RIGHT,region,region[:,:,:2]@rot.T+pos)
        acc=np.zeros_like(region);count=np.zeros(region.shape[:2],int)
        for cam in (*CAMS,*EXTRA[:2]):
            rgb,valid=sample(cam,seq,maps[cam])
            acc[valid]+=rgb[valid];count+=valid
        take=holes[y0:]&(count>0)
        colors=np.uint8(np.rint(acc/np.maximum(count,1)[:,:,None]))
        img[y0:][take]=colors[take]
        gray=cv2.cvtColor(colors,cv2.COLOR_BGR2GRAY)
        status[y0:][take]=gray[take,None]
        return take.sum()
    return repair


def run():
    cv2.setNumThreads(2)
    poses,sources=history_inputs()
    points,ground=screen_surface()
    body=ground&(abs(points[:,:,0])<=.96)&(abs(points[:,:,1])<=2.35)
    fix_rim=rear_rim_fix(points)
    rim_count=0
    # Read the previous composite for regions having no change in this pass.
    cap=cv2.VideoCapture(str(ROOT/"hw4_registered_history_5s.mp4"))
    movie=writer(ROOT/"hw4_refined_seams_5s.mp4","640x360")
    diag=writer(ROOT/"hw4_refined_seams_review_5s.mp4","1280x440")
    head=road.label_canvas(1280,40,[(12,5,"차선과 왼쪽 경계 보정",20,(241,242,243)),(650,5,"과거 영상을 사용한 영역",20,(241,242,243))])
    foot=road.label_canvas(1280,40,[(12,6,"흰 윤곽 · 자차 추정 범위",17,(232,235,236)),(650,6,"청록 · 노면     주황 · 먼 배경",17,(232,235,236))])
    refs=[]
    try:
        for i,(s,live,count,_) in enumerate(live_frames(points)):
            ok,both=cap.read()
            if not ok:raise EOFError(i)
            prev=both[40:400,:640];status=both[40:400,640:].copy()
            visible=count>0
            history,support=bridge(s,points[PATCH],visible[PATCH],live[PATCH],poses,sources)
            history,support=register_patch(history,support,live[PATCH],visible[PATCH])
            history=balance_patch(history,support,live[PATCH],visible[PATCH])
            take=support&~visible[PATCH]
            result=prev.copy()
            gp=ground[PATCH]
            # Keep the preceding reconstruction for the distant skyline.
            # Choose the multi-observation road result for the lower part of
            # the seam, where transient vehicles had left streaks.
            strength=cv2.GaussianBlur(gp.astype('f'),(0,0),4)
            strength*=np.clip((209-np.arange(209))[:,None]/16,0,1)
            mix=strength[:,:,None]
            blended=np.rint(history*mix+prev[PATCH]*(1-mix)).astype(np.uint8)
            # Use the previous composite at the few pixels outside usable
            # history and current observations when constructing boundaries.
            blended=join_edges(blended,prev[PATCH],take)
            result[PATCH][take]=blended[take]
            status[PATCH][take&gp]=(165,211,59)
            status[PATCH][take&~gp]=(71,158,236)
            if s>=444:
                marks=pillar_paint("left_pillar",s)
                if len(marks)>=3:refs.append(np.median(road_coords(PILLAR_MODEL,s,marks)[:,1]))
            if len(refs)>=3:
                domain=(~body)&(result.max(axis=2)>23)
                result,status=align_median(result,status,domain,points,ground,s,float(np.median(refs[-15:])))
            rim_count+=fix_rim(s,result,status)
            movie.stdin.write(result.tobytes())
            diag.stdin.write(np.vstack((head,np.hstack((result,status)),foot)).tobytes())
    finally:
        for proc in (movie,diag):
            proc.stdin.close()
        if any(code!=0 for code in [movie.wait(),diag.wait()]):raise RuntimeError("encoding failed")
        cap.release()
    print("pixels restored from simultaneous non-rear cameras",int(rim_count),flush=True)


if __name__=="__main__":run()
