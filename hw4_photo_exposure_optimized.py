"""Keep measured lane markings stable while softening photographic road seams."""
import json
import subprocess

from hw4_photo_stable import StableTexture, OUT as OLD, FinalDrive, GROUND, VISIBLE, SOURCE, PREVIOUS
from hw4_photo_road import Renderer, CELL, outlines, cv2, np, imageio_ffmpeg
from measure_drive_markings import paint

OUT=OLD.with_name(OLD.name+"_exposure_optimized")


class RefinedTexture(StableTexture):
    def __init__(self, drive, fits):
        super().__init__(drive,fits)
        self.owner=np.zeros(self.score.shape,np.uint16)
        self.next_owner=1
        self.held=0
        self.updated=0



    def observe(self,drive,cam,s):
        from hw4_photo_road import RoadTexture
        RoadTexture.observe(self,drive,cam,s)
        self.apply_tiles(self.tiles)
        self.tiles.clear()

    def apply_tiles(self,tiles):
        for region,photo,inside,quality in tiles:
            old=self.color[region]
            old_quality=self.score[region]
            already=old_quality>0
            # Correct the slowly varying exposure on pixels observed by both images.
            # Paint, clipped pixels and strong texture do not determine exposure.
            old_y,old_w=paint(old)
            new_y,new_w=paint(photo)
            mark=cv2.dilate((old_y|old_w|new_y|new_w).astype("u1"),np.ones((13,13),np.uint8))
            oldg=cv2.cvtColor(old,cv2.COLOR_BGR2GRAY)
            newg=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
            ok=inside & already & (mark==0) & (oldg>35) & (oldg<210) & (newg>35) & (newg<210)
            delta=old.astype("f")-photo.astype("f")
            ok &= (np.max(np.abs(delta),axis=2)<45)
            weight=ok.astype("f")
            support=cv2.GaussianBlur(weight,(0,0),12)
            correction=np.zeros_like(delta)
            for ch in range(3):
                num=cv2.GaussianBlur(delta[:,:,ch]*weight,(0,0),12)
                correction[:,:,ch]=np.clip(num/np.maximum(support,.02),-18,18)
            # Confidence reduces correction near the edge of the shared observations.
            confidence=np.clip((support-.03)/.17,0,1)*.8
            adjusted=np.clip(photo.astype("f")+correction*confidence[:,:,None],0,255).round().astype("u1")
            take=self.select_update(inside & (quality>old_quality*1.55),already,
                                    (old_y,old_w),(new_y,new_w),region,inside)
            if take.any():
                old[take]=adjusted[take]
                old_quality[take]=quality[take]
                self.owner[region][take]=self.next_owner
        self.next_owner+=1

    def select_update(self,take,already,old_paint,new_paint,region,inside):
        return take

    def draw_stable(self,drive,s,base,foreground,ego,phase):
        world=GROUND[:,:,:2]@drive.world_axes(s)[:2,:2].T+drive.pos[s-drive.first]
        grid=((world-self.origin)/CELL).astype("f")
        def sampled(color,valid):
            image=cv2.remap(color,grid,None,cv2.INTER_LINEAR)
            good=cv2.remap(valid,grid,None,cv2.INTER_LINEAR)>.9999
            return np.where(good[:,:,None],image,base),good
        current,cur_ok=sampled(self.color,self.valid)
        if phase<1:
            previous,old_ok=sampled(self.last_color,self.last_valid)
            phase=phase*phase*(3-2*phase)
            old_gray=cv2.cvtColor(previous,cv2.COLOR_BGR2GRAY)
            new_gray=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY)
            # Align small shifts in common observations before crossfading.
            flow=cv2.calcOpticalFlowFarneback(old_gray,new_gray,None,.5,3,19,3,5,1.1,0)
            magnitude=np.linalg.norm(flow,axis=2)
            valid=old_ok & cur_ok & (magnitude<4) & VISIBLE & (~ego) & (foreground<.2)
            valid=cv2.erode(valid.astype("u1"),np.ones((5,5),np.uint8)).astype("f")
            flow*=valid[:,:,None]
            yy,xx=np.indices(old_gray.shape,dtype="f")
            coords=np.dstack((xx,yy))
            old_move=cv2.remap(previous,coords-phase*flow,None,cv2.INTER_LINEAR)
            new_move=cv2.remap(current,coords+(1-phase)*flow,None,cv2.INTER_LINEAR)
            current=cv2.addWeighted(old_move,1-phase,new_move,phase,0)
        weight=((VISIBLE & ~ego)*(1-foreground))[:,:,None]
        result=np.rint(base+(current.astype("f")-base)*weight).astype("u1")
        ids=cv2.remap(self.owner,grid,None,cv2.INTER_NEAREST).astype("i4")
        photo=ids>0
        boundary=np.zeros(ids.shape,np.uint8)
        boundary[:,1:] |= ((ids[:,1:]!=ids[:,:-1]) & photo[:,1:] & photo[:,:-1])
        boundary[1:,:] |= ((ids[1:,:]!=ids[:-1,:]) & photo[1:,:] & photo[:-1,:])
        boundary=cv2.GaussianBlur(cv2.dilate(boundary,np.ones((9,9),np.uint8)).astype("f"),(0,0),2)
        yellow,white=paint(result)
        preserve=cv2.dilate((yellow|white).astype("u1"),np.ones((11,11),np.uint8))
        preserve=cv2.GaussianBlur(preserve.astype("f"),(0,0),2)
        w=.55*boundary*(1-preserve)*photo*VISIBLE*(~ego)*(1-foreground)
        smooth=cv2.GaussianBlur(result,(0,0),5)
        medium=cv2.GaussianBlur(result,(0,0),1.2)
        delta=(smooth.astype("f")-medium.astype("f"))*w[:,:,None]
        return np.clip(result.astype("f")+delta,0,255).round().astype("u1")


def main():
    OUT.mkdir(exist_ok=True)
    data=json.loads((OLD/"lane_registration.json").read_text())
    drive=FinalDrive(2)
    atlas=RefinedTexture(drive,{int(k):np.array(v) for k,v in data["fits"].items()})
    renderer=Renderer()
    with np.load(SOURCE/"model.npz") as saved:
        g,keys,counts=[saved[k] for k in ("gaussians","frames","prefix_sizes")]
    raised=g[:,2]>.16
    ends=np.cumsum(raised)[counts-1]
    objects=g[raised].copy()
    objects[:,9:12]=1
    del g
    ego=np.zeros((360,640),np.uint8)
    cv2.fillConvexPoly(ego,outlines()[1],1)
    ego=cv2.dilate(ego,np.ones((3,3),np.uint8)).astype(bool)
    base=cv2.VideoCapture(str(PREVIOUS/"hw4_lane_fragments_20s.mp4"))
    previous=cv2.VideoCapture(str(OLD.with_name(OLD.name+"_seam_refined")/"hw4_road_seam_ab_20s.mp4"))
    assert all(cap.get(5)==18 and cap.get(7)==360 for cap in (base,previous))
    path=OUT/"hw4_exposure_ab_20s.mp4"
    tmp=path.with_suffix(".partial.mp4")
    args=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-v","error","-f","rawvideo","-pix_fmt","bgr24",
          "-s","1280x400","-r","18","-i","-","-c:v","libx264","-crf","15","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    panel=np.zeros((400,1280,3),np.uint8)
    with subprocess.Popen(args,stdin=subprocess.PIPE) as writer:
        try:
            for i,s in enumerate(drive.ids[::2]):
                k=keys.searchsorted(s,side="right")-1
                if keys[k]==s:
                    atlas.begin()
                    for cam in dict.fromkeys(["front",*drive.cams]):
                        atlas.observe(drive,cam,s)
                    atlas.valid=(atlas.score>0).astype("f")
                ok,b=base.read()
                old_ok,p=previous.read()
                if not ok or not old_ok:
                    raise EOFError(i)
                eye,aim,_,_=drive.chase(s)
                occ=renderer.draw(objects[:ends[k]],eye,aim,737,background=(0,0,0))
                foreground=cv2.resize(occ[:,:,0],(640,360),interpolation=cv2.INTER_AREA)/255
                phase=1 if k==0 else ((s-keys[k])/2+1)/9
                result=atlas.draw_stable(drive,s,b[43:403,640:1280],foreground,ego,phase)
                panel[:40]=0
                for x,im,label in ((0,p[40:,640:],"Previous road"),(640,result,"Locally balanced road")):
                    panel[40:,x:x+640]=im
                    cv2.putText(panel,label,(x+12,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(235,235,235),1,cv2.LINE_AA)
                cv2.putText(panel,f"{i/18:.2f} s",(1160,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(230,230,230),1,cv2.LINE_AA)
                writer.stdin.write(panel.tobytes())
                if i in (90,126,216,306):
                    cv2.imwrite(str(OUT/f"comparison_{i//18}s.jpg"),panel,[cv2.IMWRITE_JPEG_QUALITY,96])
                if i%90==0:
                    print("Frame",i,"held",atlas.held,"updated",atlas.updated,flush=True)
        finally:
            writer.stdin.close()
            base.release()
            previous.release()
            drive.close()
    if writer.returncode:
        raise RuntimeError(writer.returncode)
    tmp.replace(path)
    (OUT/"updates.json").write_text(json.dumps(dict(held=atlas.held,updated=atlas.updated)))


if __name__=="__main__":
    main()
