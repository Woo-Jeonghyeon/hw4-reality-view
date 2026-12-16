"""Pin high-quality front ground and admit lateral replacements at verified stripe edges."""
import json
from pathlib import Path
from hw4_temporal_road import OUT, DEST, RegisteredTexture, source_drive, cv2, np, export_tiles, export_viewer

def aligned_paint(a,b,visible):
    # On the metric 4 cm grid, both colours must support the same line within
    # two texels. Check local tangent agreement as well as symmetric coverage.
    if not (a.any() and b.any()):return np.zeros(a.shape,bool)
    def local(t):return cv2.boxFilter(t.astype('f'),-1,(15,15),normalize=False,borderType=cv2.BORDER_CONSTANT)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    a=a&visible;b=b&visible
    da=cv2.dilate(a.astype('u1'),kernel)>0;db=cv2.dilate(b.astype('u1'),kernel)>0
    na=local(a);nb=local(b)
    matches=(na>=8)&(nb>=8)&(local(a&db)>=.8*na)&(local(b&da)>=.8*nb)
    def normal(mask):
        heat=cv2.GaussianBlur(mask.astype('f'),(5,5),1.)
        gx=cv2.Sobel(heat,-1,1,0);gy=cv2.Sobel(heat,-1,0,1)
        vx=local(gx*gx-gy*gy);vy=local(2*gx*gy)
        length=np.hypot(vx,vy)
        return vx/(length+.001),vy/(length+.001),length/(local(gx*gx+gy*gy)+.001)
    x,y,c=normal(a);u,v,d=normal(b)
    return matches&(c>.45)&(d>.45)&(x*u+y*v>np.cos(np.deg2rad(24)))

class FrontPriority(RegisteredTexture):
    def __init__(self,drive,data,checked_points=None):
        super().__init__(drive,data)
        self.checked_points=checked_points
        self.checked=None
        self.locked=np.zeros_like(self.score,dtype=bool)
        self.stats={cam:dict(new=0,replaced=0,protected=0,edge_rejected=0) for cam in drive.cams}
    def observe(self,drive,cam,s):
        self.cam=cam
        if cam=="front" and self.checked_points is not None:
            xy=np.asarray(self.checked_points.get(str(s),[]),dtype="f").reshape(-1,2)
            indices=np.rint((xy-self.origin)/.04).astype(int)
            self.checked=np.zeros(self.score.shape,np.uint8)
            x,y=indices.T
            ok=(x>=0)&(y>=0)&(x<self.checked.shape[1])&(y<self.checked.shape[0])
            self.checked[y[ok],x[ok]]=1
            self.checked=cv2.dilate(self.checked,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
        super().observe(drive,cam,s)
    def apply_tiles(self,tiles):
        for tile in tiles:
            self.quality=tile[-1]
            super().apply_tiles([tile])
    def select_update(self,take,already,old_paint,new_paint,region,inside):
        take=super().select_update(take,already,old_paint,new_paint,region,inside)
        pinned=self.locked[region]
        stats=self.stats[self.cam]
        stats['protected']+=int((take&pinned).sum())
        take&=~pinned
        if self.cam=='front':
            # Reuse the existing incidence/distance quality. An observation at
            # the optical centre qualifies inside 23 m; edge views qualify closer.
            safe=cv2.erode(inside.astype('u1'),np.ones((5,5),'u1')).astype(bool)
            if self.checked is not None:
                safe &= self.checked[region].astype(bool)
            pinned|=take&safe&(self.quality>=1/23**2)
        elif (take&already).any():
            overlap=inside&already
            accepted=np.zeros_like(inside)
            for a,b in zip(old_paint,new_paint):
                accepted|=aligned_paint(a,b,overlap)
            stats['edge_rejected']+=int((take&already&~accepted).sum())
            take&=~already|accepted
        stats['new']+=int((take&~already).sum())
        stats['replaced']+=int((take&already).sum())
        return take

if __name__=='__main__':
    cv2.setNumThreads(2)
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');verify=parser.parse_args().verify
    dest=DEST/('surface_checked' if verify else 'front_priority');dest.mkdir(exist_ok=True)
    points=json.loads((dest/'road_support.json').read_text()) if verify else None
    d=source_drive()
    try:
        atlas=FrontPriority(d,json.loads((OUT/'road_tracks.json').read_text()),points)
        export_tiles(d,d.ids[::d.step],atlas,dest)
        report=dict(cameras=atlas.stats,locked_texels=int(atlas.locked.sum()),cell_m=.04)
        (dest/'policy.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)
        export_viewer(dest)
    finally:d.close()
