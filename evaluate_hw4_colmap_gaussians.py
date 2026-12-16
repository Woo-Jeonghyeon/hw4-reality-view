"""Identical-pose Gaussian-only chase replay and held-out raw camera checks."""
import json

from hw4_colmap_gaussians import OUT, SEQS, cv2, np, inputs
from compare_drive_gaussians import observed, session, write_csv
from gaussian_view import Renderer, WIDTH, HEIGHT
from hw4_lane_fragments import dark_dips
from measure_drive_markings import paint
from check_hw4_road_pixels import label_canvas
from validate_hw4_next20_yellow import Reader, detect
from render_hw4_surface_locked import screen
from render_hw4_chase_ego_left42 import outlines
from render_hw4_sides import writer
import moderngl


def heldout_render(rnd,scene,view):
    # Preserve the source camera's pitch and roll. Cull only outside a generous
    # margin so that points whose footprints cross the measured ROI survive.
    axes=np.array([view.axes[0],view.axes[2],-view.axes[1]],'f')
    local=(scene[:,:3]-view.eye.astype('f'))@axes.T
    z=local[:,1]
    keep=(z>.8)&(abs(local[:,0])*view.focal<z*390)&(abs(local[:,2])*view.focal<z*240)
    g=scene[keep].copy()
    g[:,:3]=local[keep]
    for k in (3,6):
        g[:,k:k+3]=g[:,k:k+3]@axes.T
    rgb=rnd.draw(g,np.zeros(3),np.array([0.,1.,0.]),view.focal*WIDTH/640,background=(.055,.063,.075))
    rgba=np.frombuffer(rnd.fb.read(components=4,alignment=1),np.uint8).reshape(HEIGHT,WIDTH,4)[::-1]
    im=cv2.resize(rgb[:,:,::-1],(640,360),interpolation=cv2.INTER_AREA)
    support=cv2.resize(rgba[:,:,3],(640,360),interpolation=cv2.INTER_AREA)>127
    return im,support


def heldout(d,scenes,keys,counts,rnd,outdir=OUT):
    detector=session('yolov8n-seg.onnx')
    rows=[]
    y,x=np.indices((360,640))
    for k in range(0,len(keys),2):
        # Odd source frame: excluded from the original seed fit, the new
        # Gaussian fit, the COLMAP SIFT input and its pose anchor images.
        s=int(keys[k])+9
        for cam in d.cams:
            ref=d.frame(cam,s)
            valid,_=observed(detector,ref)
            roi=valid&(y>190)&(y<310)&(x>72)&(x<568)
            view=d.view(cam,s)
            roi &= view.rays(d.uv)[:,:,2]<-.035
            pair=[heldout_render(rnd,g[:counts[k]],view) for g in scenes]
            common=roi&pair[0][1]&pair[1][1]
            line=paint(ref)[0]&common
            row=dict(seq=s,camera=cam,common=int(common.sum()),line=int(line.sum()))
            for tag,(im,ok) in zip(('old','new'),pair):
                row[tag+'_abs']=int(np.abs(ref.astype('i2')-im)[common].sum())
                guess=paint(im)[0]&common
                dist=cv2.distanceTransform((~guess).astype('uint8'),cv2.DIST_L2,5)
                row[tag+'_hits']=int((line&(dist<=2)).sum())
                row[tag+'_covered']=int((roi&ok).sum())
            rows.append(row)
    write_csv(outdir/'heldout.csv',rows)
    def total(k):
        return sum(r[k] for r in rows)
    return dict(images=len(rows),common_pixels=total('common'),yellow_pixels=total('line'),
                mae=[total(t+'_abs')/(3*total('common')) for t in ('old','new')],
                yellow_recall_2px=[total(t+'_hits')/total('line') for t in ('old','new')])


def pillar_samples(im):
    samples=[]
    for path in detect(im,'left_pillar'):
        uv=screen(np.c_[path,np.zeros(len(path))])
        for a,b in zip(uv[:-1],uv[1:]):
            if not np.isfinite([a,b]).all() or np.linalg.norm(a-b)>30:
                continue
            samples.extend(np.linspace(a,b,max(2,int(np.linalg.norm(a-b))+1)))
    if not samples:
        return np.empty((0,2),int)
    xy=np.unique(np.rint(samples).astype(int),axis=0)
    return xy[((xy>=[4,110])&(xy<=[315,350])).all(axis=1)]


def compare(drive,base,trained,keys,counts,outdir,title_right,filename):
    assert trained.shape==base.shape and np.isfinite(trained).all()
    scenes=(base,trained)
    rnd=Renderer()
    rnd.fb.release()
    rnd.fb=rnd.ctx.simple_framebuffer((WIDTH,HEIGHT),components=4)
    rnd.ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA,moderngl.ONE,moderngl.ONE_MINUS_SRC_ALPHA)
    title=label_canvas(1280,42,[(12,5,'COLMAP 궤적 · 기존 가우시안',21,(235,238,242)),
                               (652,5,title_right,21,(235,238,242))])
    foot=label_canvas(1280,36,[(12,3,'왼쪽 노란선 확대',17,(228,227,215)),
                              (333,3,'차선 옆 노면 확대',17,(228,227,215)),
                              (652,3,'왼쪽 노란선 확대',17,(228,227,215)),
                              (973,3,'차선 옆 노면 확대',17,(228,227,215))])
    out=outdir/filename
    temp=out.with_suffix('.partial.mp4')
    proc=writer(temp,'1280x566')
    rd=Reader('left_pillar',drive.index['left_pillar'])
    outline=outlines()[1]
    rows=[]
    try:
        for i,s in enumerate(SEQS):
            count=counts[keys.searchsorted(s,side='right')-1]
            eye,aim,*_=drive.chase(s)
            ims=[]; crops=[]
            xy=pillar_samples(rd.read(s))
            row=dict(time=i/18,seq=int(s),pillar_pixels=len(xy))
            for tag,g in zip(('old','new'),scenes):
                rgb=rnd.draw(g[:count],eye,aim,737,background=(.055,.063,.075))
                im=cv2.resize(rgb[:,:,::-1],(640,360),interpolation=cv2.INTER_AREA)
                row[tag+'_dark']=int((dark_dips(im)[166:227,340:394]>12).sum())
                dist=cv2.distanceTransform((~paint(im)[0]).astype('uint8'),cv2.DIST_L2,5)
                row[tag+'_lane_hits']=int((dist[xy[:,1],xy[:,0]]<=4).sum())
                cv2.polylines(im,[outline],True,(220,222,224),1,cv2.LINE_AA)
                ims.append(im)
                crops.extend([cv2.resize(im[216:280,0:160],(320,128)),
                              cv2.resize(im[163:227,295:455],(320,128))])
            panel=np.vstack([title,np.hstack(ims),foot,np.hstack(crops)])
            cv2.putText(panel,f'{i/18:.2f} s',(1150,29),0,.65,(240,240,240),1,cv2.LINE_AA)
            proc.stdin.write(panel.tobytes())
            rows.append(row)
            if i in (126,306):
                cv2.imwrite(str(outdir/f'comparison_{i//18}s.png'),panel)
            if i%90==0:
                print('replay',i,flush=True)
    finally:
        rd.cap.release()
        proc.stdin.close()
        proc.wait()
    assert len(rows)==360 and proc.returncode==0
    temp.replace(out)
    write_csv(outdir/'chase.csv',rows)
    print('held-out evaluation',flush=True)
    try:
        report=heldout(drive,scenes,keys,counts,rnd,outdir)
    finally:
        drive.close()
    report['dark_pixels_7s']=[rows[126][t+'_dark'] for t in ('old','new')]
    report['dark_pixels_17s']=[rows[306][t+'_dark'] for t in ('old','new')]
    report['pillar_lane_hits_and_samples_7s']=[rows[126][t+'_lane_hits'] for t in ('old','new')]+[rows[126]['pillar_pixels']]
    (outdir/'evaluation.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


def main():
    drive,base,keys,counts=inputs()
    with np.load(OUT/'model.npz') as saved:
        trained=saved['gaussians']
        np.testing.assert_array_equal(keys,saved['frames'])
        np.testing.assert_array_equal(counts,saved['prefix_sizes'])
    compare(drive,base,trained,keys,counts,OUT,'같은 궤적 · 재학습한 가우시안','hw4_colmap_gaussian_refit_ab_20s.mp4')


if __name__=='__main__':
    main()
