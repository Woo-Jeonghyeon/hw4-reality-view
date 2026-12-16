"""Compare causal, locally sampled 2px road splats to 4px and the photo atlas."""
from collections import deque
import json
from time import perf_counter

from hw4_colmap_gaussians import COLMAP, SOURCE, HW, SEQS, cv2, np, inputs, load, source_sample
from hw4_photo_exposure_optimized import RefinedTexture
from hw4_photo_lane_registration import measure
from hw4_photo_road import GROUND, VISIBLE
from hw4_lane_fragments import dark_dips
from evaluate_hw4_colmap_gaussians import pillar_samples, Reader, outlines, label_canvas, writer, paint
from gaussian_view import Renderer, WIDTH, HEIGHT, pack
from compare_drive_gaussians import write_csv
from render_hw4_surface_locked import EYE, VIEW, FOCAL
import moderngl

OUT=COLMAP/'selective_2px'
CELL=.04
EMPTY=np.empty((0,13),np.float32)


def screen_cells(xyz,pos,rot):
    local=xyz.copy()
    local[:,:2]=(xyz[:,:2]-pos)@rot
    q=(local-EYE)@VIEW.T
    uv=np.rint([319.5,179.5]+q[:,:2]*[FOCAL,-FOCAL]/np.maximum(.01,q[:,2:])).astype('i4')
    return uv,(q[:,2]>.8)&((uv>=[0,0])&(uv<[640,360])).all(1)


def observed_quads(d,cam,s,group,masks):
    # Recover four adjacent measured 4px floor anchors in one source exposure.
    # Their registered world positions preserve the camera-specific road warp.
    view,im,valid=source_sample(d,cam,s,masks)
    points=group[np.abs(group[:,2])<.015,:3]
    uv,z=view.project(points)
    if cam in d.floor_cams:
        local=(points[:,:2]-d.pos[s-d.first])@d.world_axes(s)[:2,:2]
        raw=d.floor_uv(cam,s,local)
        m=d.models[cam]
        dist=(raw-[319.5,207.5])/m[0]
        uv=view.center+view.focal*dist/np.maximum(.01,1-m[5]*(dist**2).sum(1))[:,None]
    ij=np.rint((uv-2)/4).astype('i4')
    ok=(z>1.8)&(z<45)&(np.abs(uv-(ij*4+2)).max(1)<1.5)&((ij>=0)&(ij<[160,90])).all(1)
    grid=np.full((90,160,3),np.nan,'f')
    grid[ij[ok,1],ij[ok,0]]=points[ok]
    q=np.stack([grid[:-1,:-1],grid[:-1,1:],grid[1:,:-1],grid[1:,1:]],axis=2)
    good=np.isfinite(q).all(axis=(2,3))
    y,x=np.where(good)
    quad=q[y,x]
    # Avoid bridging disconnected surfaces or projecting under a vehicle.
    keep=(np.linalg.norm(quad[:,3]-quad[:,0],axis=1)<2.0)&(cv2.erode(valid.astype('u1'),np.ones((5,5),'u1'))[4*y+4,4*x+4]>0)
    return quad[keep],np.column_stack([4*x[keep]+2,4*y[keep]+2]),im


class RoadAdditions:
    def __init__(self):
        self.history=deque(maxlen=6)
        self.cells=set()
        self.groups=[]

    def add(self,alpha,pos,rot,ego):
        holes=(alpha<225)&VISIBLE&(~ego)&(GROUND[:,:,1]>-3)&(GROUND[:,:,1]<23)&(abs(GROUND[:,:,0])<8)
        margin=cv2.dilate(holes.astype('u1'),np.ones((11,11),'u1')).astype(bool)
        pieces=[]; ranks=[]
        for sources in reversed(self.history):
            for quad,uv,im in sources:
                pix,ok=screen_cells(quad.mean(1),pos,rot)
                idx=np.flatnonzero(ok)
                idx=idx[margin[pix[idx,1],pix[idx,0]]]
                if not len(idx):
                    continue
                q=quad[idx]
                du=((q[:,1]-q[:,0])+(q[:,3]-q[:,2]))*.25
                dv=((q[:,2]-q[:,0])+(q[:,3]-q[:,1]))*.25
                # Three missing phases of a nested 2px lattice, using original RGB.
                for xy,delta in [((q[:,0]+q[:,1])*.5,(2,0)),((q[:,0]+q[:,2])*.5,(0,2)),(q.mean(1),(2,2))]:
                    pix,good=screen_cells(xy,pos,rot)
                    j=np.flatnonzero(good)
                    j=j[holes[pix[j,1],pix[j,0]]]
                    if not len(j):
                        continue
                    u,v=(uv[idx[j]]+delta).T
                    pieces.append(pack(xy[j],du[j]*.72,dv[j]*.72,im[v,u,::-1]/255.,.87))
                    # Prefer a sufficiently resolved source footprint. Lower alpha
                    # has priority when the per-update allocation is exhausted.
                    ranks.append(alpha[pix[j,1],pix[j,0]].astype('f')+
                                 np.minimum(30,40*np.linalg.norm(dv[j],axis=1)))
        added=[]; reused=0
        if pieces:
            candidates=np.concatenate(pieces).astype('f',copy=False)
            cells=np.floor(candidates[:,:2]/CELL).astype(np.int64)
            code=(cells[:,0]<<32)|(cells[:,1]&0xffffffff)
            for j in np.argsort(np.concatenate(ranks),kind='stable'):
                token=int(code[j])
                if token in self.cells:
                    reused+=1
                    continue
                self.cells.add(token)
                added.append(j)
                if len(added)>=6000:
                    break
            group=candidates[added].astype('f')
        else:
            group=EMPTY
        self.groups.append(group)
        return len(group),reused


def raster(rnd,scene,eye,aim,bg=(.055,.063,.075)):
    rgb=rnd.draw(scene,eye,aim,737,background=bg)
    return cv2.resize(rgb[:,:,::-1],(640,360),interpolation=cv2.INTER_AREA)


def run():
    OUT.mkdir(exist_ok=True)
    d,base,keys,counts=inputs()
    patch=np.load(COLMAP/'asphalt_footprint/asphalt_patch.npz')
    base[np.ix_(patch['indices'],patch['columns'])]=patch['values']
    masks=load(HW/'vehicle_tracks20_contact/traffic_masks.json')
    records=load(SOURCE/'calibration.json')['groups']
    pairs={}
    offset=0
    for rec in records:
        end=offset+rec['splats']
        pairs[(rec['camera'],rec['frame'])]=(offset,end)
        offset=end
    assert offset==len(base)
    started=perf_counter()
    fits,_,_=measure(d)
    lane_setup_ms=(perf_counter()-started)*1000
    atlas=RefinedTexture(d,fits)
    raised=base[:,2]>.16
    raised_counts=np.cumsum(raised)[counts-1]
    objects=base[raised].copy()
    objects[:,9:12]=1
    ego=np.zeros((360,640),'u1')
    outline=outlines()[1]
    cv2.fillConvexPoly(ego,outline,1)
    ego=cv2.dilate(ego,np.ones((3,3),'u1')).astype(bool)
    rnd=Renderer()
    rnd.fb.release()
    rnd.fb=rnd.ctx.simple_framebuffer((WIDTH,HEIGHT),components=4)
    rnd.ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA,moderngl.ONE,moderngl.ONE_MINUS_SRC_ALPHA)
    reader=Reader('left_pillar',d.index['left_pillar'])
    additions=RoadAdditions()
    title=label_canvas(1920,40,[(12,5,'4px 기준',21,(235,240,244)),(652,5,'빈 노면만 2px · 관측 재사용',21,(235,240,244)),
                                  (1292,5,'사진 노면 · 같은 COLMAP 궤적',21,(235,240,244))])
    sub=label_canvas(1920,32,[(x+offset+8,3,t,16,(225,230,234)) for x in (0,640,1280)
                              for offset,t in [(0,'왼쪽 차선'),(320,'흰 점선 옆 노면')]])
    output=OUT/'hw4_4px_selective_2px_photo_20s.mp4'
    temp=output.with_suffix('.partial.mp4')
    proc=writer(temp,'1920x560')
    rows=[]; updates=[]
    cv2.setNumThreads(2)
    eye,aim,*_=d.chase(keys[0])
    for _ in range(3):
        raster(rnd,base[:counts[0]],eye,aim)
    try:
        for i,s in enumerate(SEQS):
            k=keys.searchsorted(s,side='right')-1
            n=counts[k]
            eye,aim,pos,rot=d.chase(s)
            if keys[k]==s:
                start=perf_counter()
                older=np.concatenate(additions.groups) if additions.groups else EMPTY
                current=np.concatenate([base[:n],older]) if len(older) else base[:n]
                raster(rnd,current,eye,aim)
                a=np.frombuffer(rnd.fb.read(components=4,alignment=1),np.uint8).reshape(HEIGHT,WIDTH,4)[::-1,:,3]
                alpha=cv2.resize(a,(640,360),interpolation=cv2.INTER_AREA)
                sources=[]
                for cam in d.cams:
                    bounds=pairs.get((cam,int(s)))
                    if bounds:
                        sources.append(observed_quads(d,cam,s,base[slice(*bounds)],masks))
                additions.history.append(sources)
                num,reused=additions.add(alpha,pos[:2],rot[:2,:2],ego)
                active=np.concatenate([base[:n],*additions.groups])
                update=(perf_counter()-start)*1000
                start=perf_counter()
                atlas.begin()
                for cam in dict.fromkeys(['front',*d.cams]):
                    atlas.observe(d,cam,s)
                atlas.valid=(atlas.score>0).astype('f')
                photo_update=(perf_counter()-start)*1000
                updates.append(dict(seq=int(s),added=num,cache_hits=reused,active_extra=len(active)-n,
                                    gs_ms=update,photo_ms=photo_update))
                if k%5==0:
                    print('key',k,'added',num,'cached',len(additions.cells),'update ms',round(update),'atlas',round(photo_update),flush=True)
            panels={}; row=dict(seq=int(s),time_s=i/18)
            # Rotate the draw order; all three pay their own sort, upload,
            # rasterization, framebuffer readback and final 640x360 resampling.
            for tag in np.roll(['base','local','photo'],i%3):
                start=perf_counter()
                img=raster(rnd,active if tag=='local' else base[:n],eye,aim)
                if tag=='photo':
                    occ=raster(rnd,objects[:raised_counts[k]],eye,aim,(0,0,0))
                    phase=1 if k==0 else ((s-keys[k])/2+1)/9
                    img=atlas.draw_stable(d,s,img,occ[:,:,0]/255,ego,phase)
                row[tag+'_ms']=(perf_counter()-start)*1000
                panels[tag]=img
            xy=pillar_samples(reader.read(s))
            row['lane_n']=len(xy)
            crops=[]
            for tag in ('base','local','photo'):
                img=panels[tag]
                row[tag+'_dark']=int((dark_dips(img)[166:227,340:394]>12).sum())
                dist=cv2.distanceTransform((~paint(img)[0]).astype('u1'),cv2.DIST_L2,5)
                row[tag+'_lane']=int((dist[xy[:,1],xy[:,0]]<=4).sum())
                cv2.polylines(img,[outline],True,(220,222,224),1,cv2.LINE_AA)
                crops.extend([cv2.resize(img[216:280,:160],(320,128)),cv2.resize(img[163:227,295:455],(320,128))])
            panel=np.vstack([title,np.hstack([panels[t] for t in ('base','local','photo')]),sub,np.hstack(crops)])
            cv2.putText(panel,f'{i/18:.2f} s',(1790,29),0,.65,(240,240,240),1,cv2.LINE_AA)
            proc.stdin.write(panel.tobytes())
            rows.append(row)
            if i in (126,306):
                cv2.imwrite(str(OUT/f'comparison_{i//18}s.png'),panel)
    finally:
        proc.stdin.close()
        proc.wait()
        reader.cap.release()
        d.close()
    assert proc.returncode==0 and len(rows)==360 and len(updates)==40
    temp.replace(output)
    write_csv(OUT/'frames.csv',rows)
    write_csv(OUT/'updates.csv',updates)
    extra=np.concatenate(additions.groups)
    assert len(np.unique(np.floor(extra[:,:2]/CELL).astype('i8'),axis=0))==len(extra)==len(additions.cells)
    np.savez_compressed(OUT/'extra.npz',gaussians=extra,keys=keys,counts=np.cumsum([len(g) for g in additions.groups]))
    report=dict(renderer=rnd.ctx.info['GL_RENDERER'],splats_added=len(extra),base_splats=len(base),
                lane_setup_ms=lane_setup_ms,views={},updates={})
    for tag in ('base','local','photo'):
        report['views'][tag]=dict(render_ms_p50_p95=np.percentile([r[tag+'_ms'] for r in rows],[50,95]).tolist(),
            dark_7_17=[rows[j][tag+'_dark'] for j in (126,306)],dark_mean=float(np.mean([r[tag+'_dark'] for r in rows])),
            yellow_7=rows[126][tag+'_lane']/rows[126]['lane_n'],
            yellow_all=sum(r[tag+'_lane'] for r in rows)/sum(r['lane_n'] for r in rows))
    for tag in ('gs','photo'):
        report['updates'][tag]=np.percentile([r[tag+'_ms'] for r in updates],[50,95]).tolist()
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    run()
