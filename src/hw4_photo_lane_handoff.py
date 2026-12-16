"""Compare a lane-aware photo replacement rule on a fixed 20 s ground-only GS replay."""
import json
from copy import copy

from hw4_colmap_gaussians import COLMAP, SEQS, inputs, cv2, np
from hw4_photo_exposure_optimized import RefinedTexture
from hw4_photo_lane_registration import measure
from hw4_photo_road import RoadTexture, CELL, GROUND
from evaluate_hw4_colmap_gaussians import Reader, pillar_samples, paint, writer, label_canvas
from compare_drive_gaussians import write_csv
from render_hw4_chase_ego_left42 import outlines

OUT=COLMAP/"registered_photo_ground"


def stripe_field(mask):
    # Local weighted centre and principal axis on the 4 cm square road grid.
    y,x=np.indices(mask.shape,dtype='f')
    yy,xx=y-y.mean(),x-x.mean()
    m=mask.astype('f')
    def moment(a):
        return cv2.boxFilter(a,-1,(19,19),normalize=False,borderType=cv2.BORDER_CONSTANT)
    n=moment(m);w=1/np.maximum(1,n)
    cx=moment(m*xx)*w;cy=moment(m*yy)*w
    vx=moment(m*xx*xx)*w-cx*cx;vy=moment(m*yy*yy)*w-cy*cy
    cov=moment(m*xx*yy)*w-cx*cy
    angle=.5*np.arctan2(2*cov,vx-vy)
    coherent=(n>=12)&(np.hypot(vx-vy,2*cov)>.60*(vx+vy))&(vx+vy>8)
    return cx,cy,angle,coherent


class LaneTexture(RefinedTexture):
    def select_update(self,take,already,old_paint,new_paint,region,inside):
        if not self.check_lanes:return take
        active=take&already
        if not active.any():return take
        y,x=np.where(active)
        area=np.s_[max(0,y.min()-18):y.max()+19,max(0,x.min()-18):x.max()+19]
        shared=(already&inside)[area].astype('u1')
        # Ignore colour edges made by the border of the observed image.
        safe=cv2.erode(shared,np.ones((7,7),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        if not safe.any():return take
        block=np.zeros_like(safe)
        for left,right in zip(old_paint,new_paint):
            o=left[area]&safe; n=right[area]&safe
            if not o.any():continue
            ox,oy,oa,ok=stripe_field(o)
            nx,ny,na,nk=stripe_field(n)
            across=np.abs(-(nx-ox)*np.sin(oa)+(ny-oy)*np.cos(oa))*CELL
            agrees=nk&(across<=.085)&(np.abs(np.cos(oa-na))>=np.cos(np.deg2rad(15)))
            # Require an established elongated reference nearby. Limit the hold
            # to the paint and its edges; new unobserved ground may always fill.
            guard=o&ok&~agrees
            if guard.any():
                block|=cv2.dilate(guard.astype('u1'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))>0
        held=active[area]&block
        self.held+=int(held.sum())
        take[area]&=~held
        return take


def run():
    OUT.mkdir(exist_ok=True)
    d,scene,keys,_=inputs();del scene
    cv2.setNumThreads(2)
    fits,_,_=measure(d)
    after=LaneTexture(d,fits)
    before=copy(after)
    before.check_lanes=False;after.check_lanes=True
    before.color=after.color.copy();before.score=after.score.copy();before.owner=after.owner.copy()
    cams=list(dict.fromkeys(["front",*d.cams]))
    reader=Reader("left_pillar",d.index["left_pillar"])
    basecap=cv2.VideoCapture(str(COLMAP/"lane_matched_ground/ground_fusion_20s.mp4"))
    assert basecap.get(5)==18 and basecap.get(7)==360
    ego=np.zeros((360,640),'u1');cv2.fillConvexPoly(ego,outlines()[1],1)
    ego=cv2.dilate(ego,np.ones((3,3),'u1')).astype(bool)
    heading=label_canvas(1280,38,[(10,4,"기존 사진 교체",20,(235,240,244)),(650,4,"차선 정합 확인 후 교체",20,(235,240,244))])
    out=OUT/"photo_lane_ab_20s.mp4";tmp=out.with_suffix(".partial.mp4")
    proc=writer(tmp,"1280x398");rows=[];events=[];sources={}
    try:
        for i,s in enumerate(SEQS):
            k=keys.searchsorted(s,side="right")-1
            if s==keys[k]:
                for atlas in (before,after):atlas.begin()
                for cam in cams:
                    # Share precisely the same projected source observations for A/B.
                    RoadTexture.observe(after,d,cam,s)
                    sources[after.next_owner]=[cam,int(s)]
                    previous=after.held
                    before.apply_tiles(after.tiles);after.apply_tiles(after.tiles);after.tiles.clear()
                    events.append(dict(key=int(s),camera=cam,held=after.held-previous))
                for atlas in (before,after):atlas.valid=(atlas.score>0).astype('f')
                if k%5==0:print("key",k,"withheld cells",after.held,flush=True)
            ok,frame=basecap.read();assert ok
            base=frame[38:,640:]
            phase=1 if k==0 else ((s-keys[k])/2+1)/9
            ims=[a.draw_stable(d,s,base,0.,ego,phase) for a in (before,after)]
            xy=pillar_samples(reader.read(s));r=dict(frame=i,samples=len(xy))
            for im,tag in zip(ims,("before","after")):
                dist=cv2.distanceTransform((~paint(im)[0]).astype('u1'),cv2.DIST_L2,5)
                r[tag]=int((dist[xy[:,1],xy[:,0]]<=4).sum()) if len(xy) else 0
            rows.append(r)
            panel=np.vstack((heading,np.hstack(ims)))
            cv2.putText(panel,f'{i/18:.2f} s',(1165,26),0,.6,(240,240,240),1,cv2.LINE_AA)
            proc.stdin.write(panel.tobytes())
            if i in (47,126,306):
                cv2.imwrite(str(OUT/f'ab_{i}.jpg'),panel,[cv2.IMWRITE_JPEG_QUALITY,97])
                world=GROUND[:,:,:2]@d.world_axes(s)[:2,:2].T+d.pos[s-d.first]
                grid=((world-before.origin)/CELL).astype('f')
                owner=[cv2.remap(a.owner,grid,None,cv2.INTER_NEAREST) for a in (before,after)]
                np.savez_compressed(OUT/f'seam_{i}.npz',before=ims[0],after=ims[1],old_owner=owner[0],new_owner=owner[1])
    finally:
        proc.stdin.close();proc.wait();basecap.release();reader.cap.release();d.close()
    assert proc.returncode==0 and len(rows)==360
    cap=cv2.VideoCapture(str(tmp));assert cap.get(5)==18 and sum(cap.read()[0] for _ in range(361))==360;cap.release();tmp.replace(out)
    write_csv(OUT/'pillar.csv',rows);write_csv(OUT/'updates.csv',events)
    (OUT/'owners.json').write_text(json.dumps(sources))
    print("TOTAL",after.held,{k:sum(r[k] for r in rows) for k in ("before","after","samples")},flush=True)
    from check_hw4_selective_density import check_panels
    check_panels(out,("before","after"),38,398,lambda i:f"ab_{i}.jpg")

if __name__=="__main__":
    run()
