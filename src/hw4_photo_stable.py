"""Causal photo-road updates with local stripe registration, exposure matching and world-locked transitions."""
import json
import subprocess
from hw4_photo_road import (RoadTexture, FinalDrive, GROUND, VISIBLE, SOURCE, OUTPUT as OLD,
                            PREVIOUS, CELL, Renderer, outlines, cv2, np, imageio_ffmpeg)
from hw4_photo_lane_registration import displacement
from render_hw4_surface_locked import screen

OUT = OLD.with_name(OLD.name + "_aligned")


class StableTexture(RoadTexture):
    def __init__(self, drive, fits):
        super().__init__(drive)
        self.fits = fits
        self.front = np.zeros_like(self.color)
        self.front_score = np.zeros_like(self.score)
        self.bias = {}
        self.tiles = []

    def begin(self):
        self.last_color = self.color.copy()
        self.last_valid = (self.score > 0).astype("f")

    def source_world(self, cam, s, world, pos, rot):
        if cam != "left_pillar" or s not in self.fits:
            return world
        target = (world-pos) @ rot
        local = target.copy()
        for _ in range(5):
            local[:,0] = target[:,0]-displacement(local, self.fits[s])
        return local @ rot.T + pos

    def store(self, cam, region, grid, image, inside, quality):
        if not inside.any():
            return
        photo = cv2.remap(image, grid, None, cv2.INTER_LINEAR)
        if cam == "front":
            choose = inside & (quality > self.front_score[region])
            self.front[region][choose] = photo[choose]
            self.front_score[region][choose] = quality[choose]
        self.tiles.append((region,photo,inside,quality))

    def observe(self, drive, cam, s):
        super().observe(drive,cam,s)
        # A single camera exposure gets one colour offset, estimated only from
        # low-chroma road where both it and the front camera saw the same texels.
        samples = []
        if cam != "front":
            for region,photo,inside,_ in self.tiles:
                other = self.front[region][::6,::6].astype("i2")
                here = photo[::6,::6].astype("i2")
                shared = inside[::6,::6] & (self.front_score[region][::6,::6]>0)
                for patch in (other, here):
                    shared &= (np.ptp(patch,axis=2)<48)&(patch.min(axis=2)>55)&(patch.max(axis=2)<185)
                if shared.any():
                    samples.append((other-here)[shared])
            if samples:
                values = np.concatenate(samples)
                if len(values)>=64:
                    new = np.clip(np.median(values,axis=0),-30,30)
                    self.bias[cam] = .65*new + .35*self.bias.get(cam,new)
        for region,photo,inside,quality in self.tiles:
            # Retain a good observation until the replacement is materially better.
            take = inside & (quality > self.score[region]*1.55)
            if take.any():
                self.color[region][take] = np.rint(np.clip(photo[take]+self.bias.get(cam,0),0,255)).astype("u1")
                self.score[region][take] = quality[take]
        self.tiles.clear()

    def draw_stable(self,drive,s,base,foreground,ego,phase):
        world = GROUND[:,:,:2] @ drive.world_axes(s)[:2,:2].T + drive.pos[s-drive.first]
        grid = ((world-self.origin)/CELL).astype("f")
        def sample(color,valid):
            rgb = cv2.remap(color,grid,None,cv2.INTER_LINEAR)
            visible = cv2.remap(valid,grid,None,cv2.INTER_LINEAR)>.9999
            return np.where(visible[:,:,None],rgb,base)
        current = sample(self.color,self.valid)
        if phase < 1:
            previous = sample(self.last_color,self.last_valid)
            phase = phase*phase*(3-2*phase)
            current = cv2.addWeighted(previous,1-phase,current,phase,0)
        weight = ((VISIBLE & ~ego)*(1-foreground))[:,:,None]
        return np.rint(base+(current.astype("f")-base)*weight).astype("u1")


def main():
    data=json.loads((OUT/"lane_registration.json").read_text())
    drive=FinalDrive(2)
    atlas=StableTexture(drive,{int(k):np.array(v) for k,v in data["fits"].items()})
    renderer=Renderer()
    with np.load(SOURCE/"model.npz") as saved:
        g,keys,counts=[saved[k] for k in ("gaussians","frames","prefix_sizes")]
    raised=g[:,2]>.16
    ends=np.cumsum(raised)[counts-1]
    objects=g[raised].copy()
    objects[:,9:12]=1
    del g
    outline=np.zeros((360,640),np.uint8)
    cv2.fillConvexPoly(outline,outlines()[1],1)
    ego=cv2.dilate(outline,np.ones((3,3),np.uint8)).astype(bool)
    base_cap=cv2.VideoCapture(str(PREVIOUS/"hw4_lane_fragments_20s.mp4"))
    old_cap=cv2.VideoCapture(str(OLD/"hw4_road_texture_ab_20s.mp4"))
    out=OUT/"hw4_photo_road_stable_ab_20s.mp4"
    tmp=out.with_suffix(".partial.mp4")
    panel=np.zeros((400,1280,3),np.uint8)
    args=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-v","error","-f","rawvideo","-pix_fmt","bgr24",
          "-s","1280x400","-r","18","-i","-","-c:v","libx264","-crf","15","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as writer:
        try:
            for i,s in enumerate(drive.ids[::2]):
                k=keys.searchsorted(s,side="right")-1
                if keys[k]==s:
                    atlas.begin()
                    for cam in dict.fromkeys(["front",*drive.cams]):
                        atlas.observe(drive,cam,s)
                    atlas.valid=(atlas.score>0).astype("f")
                ok,b=base_cap.read()
                ok2,p=old_cap.read()
                if not ok or not ok2:
                    raise EOFError(i)
                eye,aim,_,_=drive.chase(s)
                occ=renderer.draw(objects[:ends[k]],eye,aim,737,background=(0,0,0))
                fg=cv2.resize(occ[:,:,0],(640,360),interpolation=cv2.INTER_AREA)/255
                phase=1 if k==0 else ((s-keys[k])/2+1)/9
                result=atlas.draw_stable(drive,s,b[43:403,640:1280],fg,ego,phase)
                panel[:40]=0
                for x,im,title in [(0,p[40:,640:],"Previous photo road"),(640,result,"Aligned + stable photo road")]:
                    panel[40:,x:x+640]=im
                    cv2.putText(panel,title,(x+12,28),cv2.FONT_HERSHEY_SIMPLEX,.72,(235,235,235),1,cv2.LINE_AA)
                cv2.putText(panel,f"{i/18:.2f} s",(1170,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(230,230,230),1,cv2.LINE_AA)
                writer.stdin.write(panel.tobytes())
                if i==126:
                    cv2.imwrite(str(OUT/"comparison_7s.jpg"),panel,[cv2.IMWRITE_JPEG_QUALITY,96])
                    diag=panel.copy()
                    for column,pair in [(0,("front","pillar")),(640,("front","aligned"))]:
                        for name,color in zip(pair,[(240,220,20),(30,115,255)]):
                            xy=np.asarray(data["diagnostic"][name])
                            uv=screen(np.c_[xy,np.zeros(len(xy))])+[column,40]
                            # Clip individual panels before drawing projected paths.
                            layer=diag[40:,column:column+640].copy()
                            cv2.polylines(layer,[np.rint(uv-[column,40]).astype("i4")],False,color,1,cv2.LINE_AA)
                            diag[40:,column:column+640]=layer
                    cv2.imwrite(str(OUT/"lane_centres_7s.jpg"),diag,[cv2.IMWRITE_JPEG_QUALITY,96])
                if i%90==0:
                    print("Frame",i,flush=True)
        finally:
            writer.stdin.close()
            for cap in (base_cap,old_cap):
                cap.release()
            drive.close()
    if writer.returncode:
        raise RuntimeError(writer.returncode)
    tmp.replace(out)


if __name__=="__main__":
    main()
