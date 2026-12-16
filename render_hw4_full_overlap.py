"""Compare synchronous full-frame projection and calibrated image-bound coverage."""
import json

import cv2
import numpy as np

import check_hw4_road_pixels as road
from render_hw4_left_coverage import CAMS, EXTRA, LEFT, RIGHT, ROOT, SEQS, rear_projection
from render_hw4_sides import writer


def screen_surface():
    y,x=np.indices((360,640),dtype="f")
    focal=737*640/1152
    eye,view=road.camera(len(SEQS)-1)
    ray=np.stack(((x-319.5)/focal,(179.5-y)/focal,np.ones_like(x)),axis=-1)@view
    # Downward rays meet the road. All remaining rays use a distant plane
    # so the skyline and above-ground source pixels also appear in this view.
    depth=eye[2]/np.maximum(-ray[:,:,2],1e-8)
    points=eye+ray*np.minimum(depth,70.)[:,:,None]
    ground=depth<=70.
    points[ground,2]=0
    return points,ground


def sample(cam,seq,projection):
    uv,z=projection
    u,v=uv.transpose(2,0,1).astype("f")
    valid=(z>0)&(u>=0)&(u<=639)&(v>=0)&(v<=415)
    if cam=="back":
        src=cv2.imread(str(ROOT/"pickup/back"/f"{seq}.jpg"))
        if src is None:raise OSError((cam,seq))
    else:
        src=road.photo(cam,seq)
    mx=(u+.5)*src.shape[1]/640-.5
    my=(v+.5)*src.shape[0]/416-.5
    rgb=cv2.remap(src,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return rgb,valid


def live_frames(points, sequences=None):
    xy=points[:,:,:2]
    road.MODELS[LEFT]=np.array(json.loads((ROOT/"road_pass/side_road_projection.json").read_text())[LEFT]["model"])
    road.MODELS[RIGHT]=np.array(json.loads((road.DST/"measurements.json").read_text())["local_right_model"])
    yf,rf=[json.loads((road.DST/name).read_text()) for name in
           ("left_yellow_alignment.json","right_repeater_alignment.json")]
    maps={cam:road.project(road.MODELS[cam],points) for cam in (LEFT,"front")}
    for cam in EXTRA:
        ref=SEQS[len(SEQS)//2] if cam=="right_repeater" else SEQS[-1]
        maps[cam]=rear_projection(cam,points,int(ref),yf,rf)
    for seq in SEQS if sequences is None else sequences:
        seq=int(seq)
        pos,rot=road.POSES[seq]
        maps[RIGHT]=road.road_projection(RIGHT,points,xy@rot.T+pos)
        total=np.zeros(points.shape,np.uint16)
        count=np.zeros(points.shape[:2],np.uint8)
        support={}
        for cam in (*CAMS,*EXTRA):
            rgb,valid=sample(cam,seq,maps[cam])
            total[valid]+=rgb[valid]
            count+=valid
            support[cam]=int(valid.sum())
        blended=np.rint(total/np.maximum(count[:,:,None],1)).astype(np.uint8)
        yield seq,blended,count,support


def main():
    cv2.setNumThreads(2)
    points,ground=screen_surface()
    xy=points[:,:,:2]
    front_roi=ground&(np.abs(xy[:,:,0])<=10)&(xy[:,:,1]>=4)&(xy[:,:,1]<=18)
    header=road.label_canvas(1280,40,[(12,5,"6대 원본 겹침 · 같은 시각",20,(238,243,244)),
                            (652,5,"같은 화면 위치를 담는 카메라 수",20,(238,243,244))])
    colors=np.array([(73,57,128),(118,137,124),(154,205,55),(57,184,252)],np.uint8)
    footer=road.label_canvas(1280,40,[(12,7,"근거리 노면 평면 · 먼 배경 70 m",16,(215,222,224)),
                            (685,7,"0대",16,(235,239,239)),(823,7,"1대",16,(235,239,239)),
                            (961,7,"2대",16,(235,239,239)),(1099,7,"3대 이상",16,(235,239,239))])
    for n,color in enumerate(colors):
        cv2.rectangle(footer,(652+138*n,11),(674+138*n,28),color.tolist(),-1)
    path=ROOT/"hw4_full_frame_overlap_5s.mp4"
    proc=writer(path,"1280x440")
    try:
        for i,(seq,blended,count,support) in enumerate(live_frames(points)):
            coverage=colors[np.minimum(count,3)]
            frame=np.vstack((header,np.hstack((blended,coverage)),footer))
            proc.stdin.write(frame.tobytes())
            if i==len(SEQS)//2:
                assert cv2.imwrite(str(road.DST/"full_frame_overlap_mid.png"),frame)
                print("midpoint ROI counts",np.bincount(count[front_roi],minlength=7).tolist(),support,flush=True)
    finally:
        proc.stdin.close()
        if proc.wait():raise RuntimeError("encoding failed")


if __name__=="__main__":
    main()
