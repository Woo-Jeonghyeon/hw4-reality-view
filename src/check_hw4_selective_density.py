"""Decode the comparison and compare all three panels to unused front exposures."""
import json

from hw4_selective_density import OUT, GROUND, VISIBLE, inputs, cv2, np, SEQS, paint
from compare_drive_gaussians import session, observed, write_csv


def check_panels(video, tags, top, height, snapshot, report_name='source_checks'):
    destination=video.parent
    d,base,_,_=inputs()
    del base
    detector=session('yolov8n-seg.onnx')
    cap=cv2.VideoCapture(str(video))
    assert cap.get(5)==18 and cap.get(7)==360
    roi=VISIBLE&(abs(GROUND[:,:,0])<3.6)&(GROUND[:,:,1]>4)&(GROUND[:,:,1]<20)
    ids=np.argwhere(roi)
    y,x=ids.T
    ref_rows=[]
    for i,s in enumerate(SEQS):
        ok,panel=cap.read()
        assert ok and panel.shape==(height,640*len(tags),3)
        if i in (126,306):
            snap=cv2.imread(str(destination/snapshot(i)))
            assert np.abs(panel.astype('i2')-snap).mean()<4
        if i%9!=4 or i<9:
            continue
        # This earlier odd frame is absent from the COLMAP keyframes, the
        # Gaussian source keys, both augmentation branches and their caches.
        key=int(s)-15
        assert key%2==1
        image=d.frame('front',key)
        static,_=observed(detector,image)
        world=GROUND[roi]@d.world_axes(s).T+np.r_[d.pos[s-d.first],0]
        uv,z=d.view('front',key).project(world)
        valid=(z>1)&((uv>=[4,4])&(uv<=[635,355])).all(1)
        grid=np.full((360,640,2),-1,'f')
        grid[y[valid],x[valid]]=uv[valid]
        mask=(cv2.remap(static.astype('f'),grid,None,cv2.INTER_LINEAR)>.999)&roi
        mask=cv2.erode(mask.astype('u1'),np.ones((5,5),'u1')).astype(bool)
        if mask.sum()<100:
            continue
        ref=cv2.remap(image,grid,None,cv2.INTER_LINEAR)
        # Gradients near the border of the source-valid region are excluded.
        inner=cv2.erode(mask.astype('u1'),np.ones((13,13),'u1')).astype(bool)
        white=paint(ref)[1]&inner
        row=dict(time=i/18,pixels=int(mask.sum()),white=int(white.sum()))
        for index,tag in enumerate(tags):
            im=panel[top:top+360,640*index:640*(index+1)]
            diff=np.abs(im.astype('i2')-ref)
            row[tag+'_error']=int(diff[mask].sum())
            predicted=paint(im)[1]&inner
            metric=cv2.distanceTransform((~predicted).astype('u1'),cv2.DIST_L2,5)
            to_ref=cv2.distanceTransform((~white).astype('u1'),cv2.DIST_L2,5)
            row[tag+'_match']=int((white&(metric<=2)).sum())
            row[tag+'_pred']=int(predicted.sum())
            row[tag+'_correct']=int((predicted&(to_ref<=2)).sum())
        ref_rows.append(row)
    assert not cap.read()[0]
    cap.release()
    d.close()
    write_csv(destination/f'{report_name}.csv',ref_rows)
    def total(k):
        return sum(r[k] for r in ref_rows)
    report=dict(frames=len(ref_rows),pixels=total('pixels'),white_pixels=total('white'))
    for tag in tags:
        report[tag]=dict(rgb_mae=total(tag+'_error')/(3*total('pixels')),
                         white_recall_2px=total(tag+'_match')/total('white'),
                         white_precision_2px=total(tag+'_correct')/max(1,total(tag+'_pred')))
    (destination/f'{report_name}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


def main():
    check_panels(OUT/'hw4_4px_selective_2px_photo_20s.mp4',('base','local','photo'),
                 40,560,lambda i:f'comparison_{i//18}s.png')


if __name__=='__main__':
    main()
