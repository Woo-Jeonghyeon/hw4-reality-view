"""Paired fixed-rig replay and independent yellow-stripe test on identical observations."""
import csv
import json
from collections import deque

from hw4_sfm_trajectory import CAMS, MODELS, OUT, SEQS, SOURCE, indices, rotations
from gs_drive_inputs import cv2, np
from gaussian_view import Renderer
from validate_hw4_next20_yellow import Reader, detect, history_curves, measure, STATIONS
from validate_hw4_next20_markings import consecutive
from render_hw4_surface_locked import EYE, VIEW, screen
from render_hw4_chase_ego_left42 import outlines
from render_hw4_sides import writer
from check_hw4_road_pixels import label_canvas
from fit_hw4_left_yellow import PILLAR_MODEL
from render_hw4_road_pass import FRONT


def stripe_pair(history, side, s, poses):
    if not history or not side:
        return None
    before,after=poses
    def world(frame,p,path):
        org,rot=p[frame]
        return path@rot.T+org
    hist,age=history_curves([(k,[world(k,before,p) for p in paths]) for k,paths in history],s,before)
    state,pillar,_,ident=measure(side,hist,age)
    if state!='ok':
        return None
    station=STATIONS
    ref=hist[int(ident=='outer')]
    pillar_x=np.interp(station,pillar[:,1],pillar[:,0],left=np.nan,right=np.nan)
    for a,b in zip(pillar[:-1],pillar[1:]):
        if b[1]-a[1]>.35:
            pillar_x[(station>a[1])&(station<b[1])]=np.nan
    # Associate using baseline only. For each station both trials use the
    # exact same past exposures, raw stripe segment and current pillar sample.
    candidates=[[] for _ in station]
    for key,paths in history:
        pairs=[]
        for path in paths:
            values=[]
            for p in (before,after):
                org,rot=p[s]
                local=(world(key,p,path)-org)@rot
                local=local[np.argsort(local[:,1])]
                values.append(np.interp(station,local[:,1],local[:,0],left=np.nan,right=np.nan))
            pairs.append(values)
        pairs=np.array(pairs)
        for j in np.flatnonzero(np.isfinite(ref+pillar_x)):
            delta=np.abs(pairs[:,0,j]-ref[j])
            if not np.isfinite(delta).any():
                continue
            h=np.nanargmin(delta)
            if delta[h]<.45 and np.isfinite(pairs[h,1,j]):
                candidates[j].append(pairs[h,:,j])
    both=np.full((len(station),2),np.nan)
    for j,items in enumerate(candidates):
        if len(items)>=3:
            both[j]=np.median(items[-5:],axis=0)
    def project_line(x):
        return screen(np.c_[x,station,np.zeros(len(x))])
    uvs=[project_line(x) for x in (pillar_x,both[:,0],both[:,1])]
    visible=np.logical_and.reduce([((p>=[1,1]) & (p<=[638,358])).all(axis=1) for p in uvs])
    ii=consecutive(visible)
    if len(ii)<21:
        return None
    return [p[ii] for p in uvs]


def load_scene(poses):
    with np.load(SOURCE/'model.npz') as data:
        points,keys,counts=[data[k] for k in ('gaussians','frames','prefix_sizes')]
    with np.load(SOURCE.with_name(SOURCE.name+'_marking_preservation')/'longitudinal_scales.npz') as road:
        ids,gain=road['indices'],road['gain']
    fixed=points.copy()
    for start,end,k in zip(np.r_[0,counts[:-1]],counts,keys):
        (org,r),(org2,r2)=[p[k] for p in poses]
        a,b=np.searchsorted(ids,[start,end])
        rows=ids[a:b]
        forward=r[:,1]
        turn=r@r2.T
        for col in (3,6):
            v=points[rows,col:col+2]
            points[rows,col:col+2]=v+((v@forward)*(gain[a:b]-1))[:,None]*forward
            fixed[start:end,col:col+2]=points[start:end,col:col+2]@turn
        fixed[start:end,:2]=(points[start:end,:2]-org)@turn+org2
    return (points,fixed),keys,counts


def run(out=OUT,method='SfM'):
    cv2.setNumThreads(2)
    np.testing.assert_allclose(MODELS['front'],FRONT)
    np.testing.assert_allclose(MODELS['left_pillar'],PILLAR_MODEL)
    table=np.loadtxt(out/'trajectory.csv',delimiter=',',skiprows=1)
    np.testing.assert_array_equal(table[:,0],SEQS)
    poses=[{s:(p[:2],r) for s,p,r in zip(SEQS,arr,rotations(arr[:,2]))}
           for arr in (table[:,1:4],table[:,4:])]
    models,keys,counts=load_scene(poses)
    maps=indices()
    readers={c:Reader(c,maps[c]) for c in ('front','left_pillar')}
    rnd=Renderer()
    title=label_canvas(1280,44,[(14,7,'기존 주행정보 궤적',22,(236,240,245)),
                                (654,7,f'{method} 보정 궤적',22,(236,240,245))])
    foot=label_canvas(1280,38,[(16,6,'하늘색   과거 전방',18,(77,220,246)),
                               (220,6,'노란색   현재 왼쪽 필러',18,(255,211,68)),
                               (530,6,'아래는 같은 위치 확대 · 두 관측이 모두 있을 때만 선 표시',17,(214,224,232))])
    outline=outlines()[1]
    history=deque()
    output=out/f'hw4_{method.lower()}_chase_ab_20s.mp4'
    tmp=output.with_suffix('.partial.mp4')
    proc=writer(tmp,'1280x590')
    rows=[]
    try:
        for i,s in enumerate(SEQS):
            while history and s-history[0][0]>100:
                history.popleft()
            side=detect(readers['left_pillar'].read(s),'left_pillar')
            lines=stripe_pair(history,side,s,poses)
            front=detect(readers['front'].read(s),'front')
            if front:
                history.append((s,front))
            frames=[]; crops=[]; errors=[]
            center=[180,220] if lines is None else np.median(lines[0],axis=0)
            x,y=np.clip(np.rint(center).astype(int)-[140,32],[0,0],[360,296])
            count=counts[keys.searchsorted(s,side='right')-1]
            for j,(scene,p) in enumerate(zip(models,poses)):
                org,rot=p[s]
                eye=np.r_[org+rot@EYE[:2],EYE[2]]
                forward=VIEW[2]
                aim=eye+np.r_[rot@forward[:2],forward[2]]
                rgb=rnd.draw(scene[:count],eye,aim,737,background=(.055,.063,.075))
                im=cv2.resize(rgb[:,:,::-1],(640,360),interpolation=cv2.INTER_AREA)
                cv2.polylines(im,[outline],True,(220,222,224),1,cv2.LINE_AA)
                if lines is not None:
                    side_uv,front_uv=lines[0],lines[j+1]
                    for uv,color in ((front_uv,(246,220,77)),(side_uv,(68,211,255))):
                        cv2.polylines(im,[np.rint(uv*16).astype('i')],False,color,1,cv2.LINE_AA,4)
                    errors.append(float(np.median(np.linalg.norm(front_uv-side_uv,axis=1))))
                frames.append(im)
                crops.append(cv2.resize(im[y:y+64,x:x+280],(640,148),interpolation=cv2.INTER_LINEAR))
            panel=np.vstack((title,np.hstack(frames),np.hstack(crops),foot))
            cv2.putText(panel,f'{i/18:.2f} s',(1140,30),0,.7,(240,240,240),1,cv2.LINE_AA)
            for j,err in enumerate(errors):
                cv2.putText(panel,f'{err:.2f} px',(500+640*j,393),0,.57,(255,255,255),1,cv2.LINE_AA)
            rows.append([int(s),i/18,*(errors or [None,None])])
            proc.stdin.write(panel.tobytes())
            if s==624:
                cv2.imwrite(str(out/f'{method.lower()}_chase_7s.png'),panel)
            if i%60==0:
                print('chase',i,errors,flush=True)
    finally:
        proc.stdin.close()
        proc.wait()
        for rd in readers.values():
            rd.cap.release()
    assert proc.returncode==0 and len(rows)==360
    tmp.replace(output)
    with (out/'yellow_gap.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['seq','time_s','telemetry_gap_px','sfm_gap_px']);w.writerows(rows)


if __name__=='__main__':
    run()
