"""Compare observed crosswalk paint in the front and right pillar images on one road plane."""
import json
from functools import lru_cache

import cv2
import numpy as np
from pickup_track import POSES, project
from render_hw4_road_pass import AX, CW, FRONT, OUT
from render_hw4_pickup import camera
from render_hw4_sides import writer
import fit_hw4_gaussians as gs

CAMS=("front","right_pillar")
MODELS={CAMS[0]:FRONT,CAMS[1]:np.array(json.loads((OUT/"side_road_projection.json").read_text())[CAMS[1]]["model"])}
PHOTO=gs.ROOT/"side_reconstruction/observations"
DST=gs.ROOT/"road_pixel_check"
DST.mkdir(exist_ok=True)
PIX=.022
# Columns parallel to the long painted borders, rows perpendicular to them.
LATERAL=np.arange(-1,17,PIX)
NORMAL=np.arange(2.15,-5.0,-PIX)
LAT,NORM=np.meshgrid(LATERAL,NORMAL)
UNIT=np.hypot(1,CW[1])
NORMAL_AXIS=np.array([1,-CW[1]])/UNIT
LATERAL_AXIS=np.array([CW[1],1])/UNIT
ORIGIN=np.array([CW[0],0.])
def road_xy(lat,norm):
    return ORIGIN+lat[...,None]*LATERAL_AXIS+norm[...,None]*NORMAL_AXIS
AREA=road_xy(LAT,NORM)@AX
RIGHT_PRIOR=MODELS["right_pillar"].copy()
true_width=abs(CW[2])/UNIT

@lru_cache(48)
def photo(c,s):
    im=cv2.imread(str(PHOTO/c/f"{s}.jpg"))
    if im is None:raise OSError((c,s))
    return im

def warp(c,s,world):
    pos,rot=POSES[s]
    local=(world-pos)@rot
    points=np.dstack((local,np.zeros(local.shape[:2])))
    uv,z=project(MODELS[c],points)
    if c=="right_pillar" and not np.array_equal(MODELS[c],RIGHT_PRIOR):
        # Taper the correction outside its measured crosswalk neighborhood.
        area=world@AX.T-ORIGIN
        along=area@LATERAL_AXIS;normal=area@NORMAL_AXIS
        weight=np.clip(np.minimum.reduce(((along-2.5)/2,(18.-along)/2,
                (normal+7.)/1.7,(3.-normal)/1.8)),0,1)
        weight=weight*weight*(3-2*weight)
        old,oldz=project(RIGHT_PRIOR,points)
        uv=old+(uv-old)*weight[:,:,None];z=oldz+(z-oldz)*weight
    u,v=uv.transpose(2,0,1)
    ok=(z>1)&(u>4)&(u<635)&(v>140)&(v<410)
    im=photo(c,s)
    col=cv2.remap(im,((u+.5)*im.shape[1]/640-.5).astype('f'),
                  ((v+.5)*im.shape[0]/416-.5).astype('f'),cv2.INTER_LINEAR)
    col[~ok]=0
    return col,ok

@lru_cache(38)
def patch(c,s):
    return warp(c,s,AREA)

# Estimate the normal coordinate of each outside paint boundary in the *photo*.
# Columns just inside and outside an observation edge are excluded on both sides.
def observed_edges(im,ok,c,s):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
    smooth=cv2.GaussianBlur(gray,(7,5),1.4)
    d=4
    contrast=np.roll(smooth,-d,axis=0)-np.roll(smooth,d,axis=0)
    support=cv2.erode(ok.astype('uint8'),np.ones((17,11),np.uint8)).astype(bool)
    result=[]
    for expected,sign in [(0,1),(-true_width,-1)]:
        # Broad search windows selected on the six rectified photographs, used
        # only to identify the same outer boundary, never to move source pixels.
        if c=="front":
            guide=np.interp(LATERAL,[3,7,11,15],[.16,.10,-.16,-.60] if sign==1 else [-3.52,-3.76,-4.06,-4.35])
        else:
            tilt=(s-404)*-.088
            guide=np.interp(LATERAL,[6,9,12,15],[-.10,.10,.20,.30] if sign==1 else [-4.50,-4.28,-4.04,-3.83])+tilt
        region=abs(NORMAL[:,None]-guide)<.42
        score=np.where(region&support,sign*contrast,-1e4)
        j=score.argmax(axis=0)
        good=score[j,np.arange(len(j))]>9
        pos=NORMAL[j]
        result.append(np.where(good,pos,np.nan))
    return np.array(result)

PAIRS=((374,404),(378,406),(380,410),(384,414),(386,416))
def pair_stats(fs,rs):
    a,va=patch(CAMS[0],fs);b,vb=patch(CAMS[1],rs)
    ea=observed_edges(a,va,CAMS[0],fs);eb=observed_edges(b,vb,CAMS[1],rs)
    # Fixed stations every 0.5 m. Require a sharp boundary on both images over
    # a 14 cm wide neighborhood, without columns supplied by adjacent frames.
    rows=[]
    for side,(x,y) in enumerate(zip(ea,eb)):
        for lat in np.arange(1,15.1,.5):
            j=np.flatnonzero(abs(LATERAL-lat)<.077)
            use=np.isfinite(x[j])&np.isfinite(y[j])
            if use.sum()<4:continue
            xx=x[j[use]];yy=y[j[use]]
            if max(np.ptp(xx),np.ptp(yy))>.17:continue
            rows.append(dict(edge=['far','near'][side],lateral_m=float(lat),
                       front_normal_m=float(np.median(xx)),pillar_normal_m=float(np.median(yy)),
                       gap_m=float(abs(np.median(xx-yy)))))
    return rows

def enhanced(im,valid):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype("f")
    # Fixed local brightness contrast for both cams. This only changes display.
    box=(65,65)
    low=cv2.GaussianBlur(gray*valid,box,13)/np.maximum(.001,cv2.GaussianBlur(valid.astype('f'),box,13))
    return np.uint8(np.clip((gray-low)*3.8+46,0,255))

def split_color(a,va,b,vb,common_only=False):
    ca=enhanced(a,va);cb=enhanced(b,vb)
    out=np.full(a.shape,(33,37,39),np.uint8)
    inside=va&vb
    # BGR: pink = front, green = pillar. Equal luminance is gray / white.
    out[inside]=np.stack([ca,cb,ca],2)[inside]
    if not common_only:
        for rgb,ok in ((a,va&~vb),(b,vb&~va)):
            out[ok]=rgb[ok]*.55
    return out
from PIL import Image, ImageDraw, ImageFont

@lru_cache(12)
def font(px):
    return ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",px)

def label_canvas(width,height,labels):
    img=Image.new("RGB",(width,height),(25,32,36))
    draw=ImageDraw.Draw(img)
    for x,y,msg,size,rgb in labels:draw.text((x,y),msg,font=font(size),fill=rgb,stroke_width=0)
    return cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR)

def summary_rows():
    summary={}
    for f,r in PAIRS:
        rows=pair_stats(f,r)
        gaps=np.array([x['gap_m'] for x in rows])
        summary[f'{f}/{r}']=dict(front_seq=f,right_seq=r,offset_sec=(r-f)/36,
            stations=len(rows),median_m=float(np.median(gaps)),p90_m=float(np.percentile(gaps,90)),rows=rows)
    return summary

# Fixed metric road map with original image color. Holes retain the background.
SCALE=.045
OFFSET=np.array([-17.,-5.])
MAP_W,MAP_H=2650,518
def road_projection(c,points,world):
    uv,z=project(MODELS[c],points)
    if c=="right_pillar" and not np.array_equal(MODELS[c],RIGHT_PRIOR):
        # Taper the correction outside its measured crosswalk neighborhood.
        area=world@AX.T-ORIGIN
        along=area@LATERAL_AXIS;normal=area@NORMAL_AXIS
        weight=np.clip(np.minimum.reduce(((along-2.5)/2,(18.-along)/2,
                (normal+7.)/1.7,(3.-normal)/1.8)),0,1)
        weight=weight*weight*(3-2*weight)
        old,oldz=project(RIGHT_PRIOR,points)
        uv=old+(uv-old)*weight[:,:,None];z=oldz+(z-oldz)*weight
    return uv,z

def road_photo(c,s,world,source_image=None):
    pos,rot=POSES[s];local=(world-pos)@rot
    points=np.dstack((local,np.zeros(local.shape[:2])))
    uv,z=road_projection(c,points,world)
    u,v=uv.transpose(2,0,1)
    lo=248 if c=="front" else 238
    road=world@AX.T
    edge=np.minimum.reduce((u-12,627-u,v-lo,400-v))
    distance=np.linalg.norm(local,axis=2)
    score=np.clip(edge/36,0,1)*np.clip((37-distance)/12,0,1)/(1+.013*distance**2)
    score[(z<1.2)|(road[:,:,1]>15.4)|(road[:,:,1]<-3.)]=0
    if c=="front":
        l,t,r,b=gs.box(s)
        score[(u>l-9)&(u<r+9)&(v>t-8)&(v<b+12)]=0
    # The pillar camera can see sidewalk at the far side of the intersection.
    # Keep the useful roadward part of its lower image.
    if c=="right_pillar":score[(v<252)&(u>567)]=0
    img=photo(c,s) if source_image is None else source_image
    rgb=cv2.remap(img,((u+.5)*img.shape[1]/640-.5).astype('f'),((v+.5)*img.shape[0]/416-.5).astype('f'),cv2.INTER_LINEAR)
    return rgb,score.astype('f')

def atlas():
    from refit_hw4_public import ground
    scores=np.zeros((MAP_H,MAP_W,2),'f')
    colors=np.zeros((MAP_H,MAP_W,2,3),np.uint8)
    for cidx,c in enumerate(CAMS):
        for s in gs.SEQS:
            s=int(s);pos,rot=POSES[s]
            u,v=np.meshgrid(np.linspace(10,630,20),np.linspace(237 if cidx else 247,401,10))
            footprint=ground(MODELS[c],np.stack((u,v),axis=-1))@rot.T+pos
            bounds=(footprint@AX.T-OFFSET)/SCALE
            lo=np.maximum(0,np.floor(np.nanmin(bounds,axis=(0,1)))-2).astype(int)
            hi=np.minimum([MAP_W,MAP_H],np.ceil(np.nanmax(bounds,axis=(0,1)))+2).astype(int)
            if np.any(lo>=hi):continue
            ys,xs=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
            world=(np.stack((xs,ys),-1)*SCALE+OFFSET)@AX
            sl=np.s_[lo[1]:hi[1],lo[0]:hi[0],cidx]
            col,score=road_photo(c,s,world)
            update=score>scores[sl]
            scores[sl][update]=score[update];colors[sl][update]=col[update]
    # Keep one camera per cell. Favor the front reference for the diagnostic;
    # blending the two would conceal the registration error under inspection.
    front=scores[:,:,0]>.018
    selected=np.where(front[:,:,None],colors[:,:,0],colors[:,:,1])
    valid=front|(scores[:,:,1]>.018)
    return selected,valid.astype('uint8')

def chase(i,s,tex,coverage):
    w,h=680,382
    y,x=np.indices((h,w),dtype='f')
    eye,V=camera(i)
    ray=np.stack(((x-(w-1)*.5)/(737*w/1152),((h-1)*.5-y)/(737*w/1152),np.ones_like(x)),axis=-1)@V
    depth=eye[2]/np.maximum(.001,-ray[:,:,2])
    pos,rot=POSES[s]
    world=(eye[:2]+ray[:,:,:2]*depth[:,:,None])@rot.T+pos
    tx,ty=(((world@AX.T-OFFSET)/SCALE).astype('f')).transpose(2,0,1)
    integrated=cv2.remap(tex,tx,ty,cv2.INTER_LINEAR)
    covered=(cv2.remap(coverage,tx,ty,cv2.INTER_NEAREST)>0)&(depth<60)
    fresh=np.full((h,w,3),(35,38,39),np.uint8)
    for c in ('right_pillar','front'):
        image,score=road_photo(c,s,world)
        accepted=(score>.018)&(depth<60)
        fresh[accepted]=image[accepted]
    integrated[~covered]=(35,38,39)
    return fresh,integrated

def simultaneous_coverage():
    inside=(NORM<=0)&(NORM>=-true_width)&(LAT>=1)&(LAT<=15)
    counts=[]
    for s in gs.SEQS:
        va=patch(CAMS[0],int(s))[1];vb=patch(CAMS[1],int(s))[1]
        counts.append(int(np.count_nonzero(va&vb&inside)))
    return {"lateral_range_m":[1,15],"grid_spacing_m":PIX,"sampled_frames":len(counts),
            "max_shared_cells":max(counts),"max_shared_area_m2":max(counts)*PIX**2}

def render_video():
    tex,coverage=atlas()
    path=gs.ROOT/'hw4_road_pixels_5s.mp4'
    proc=writer(path,'1360x492')
    head=label_canvas(1360,62,[(15,7,'현재 시점의 두 카메라',22,(239,241,240)),(15,37,'동일 frame_seq_no의 전방과 오른쪽 필러',14,(185,198,203)),
        (695,7,'같은 5초 동안 관측한 노면',22,(239,241,240)),(695,37,'고정된 노면 지도 · 두 카메라가 본 곳에서는 전방 픽셀 우선',14,(185,198,203))])
    foot=label_canvas(1360,48,[(15,11,'회색은 유효한 원본 노면 픽셀이 없는 곳   ·   차선과 횡단보도는 원본 영상의 픽셀',16,(209,218,220))])
    try:
        for i,sequence in enumerate(gs.SEQS):
            s=int(sequence)
            first,all_frames=chase(i,s,tex,coverage)
            frame=np.vstack((head,np.hstack((first,all_frames)),foot))
            cv2.putText(frame,f'{i/18:.2f} s',(1260,477),0,.59,(221,226,227),1,cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
            if i in (0,12,44):cv2.imwrite(str(DST/f'chase_{i}.jpg'),frame)
    finally:
        proc.stdin.close()
        if proc.wait():raise RuntimeError("video encoding failed")

if __name__=="__main__":
    from fit_hw4_paint_corners import main
    main()
