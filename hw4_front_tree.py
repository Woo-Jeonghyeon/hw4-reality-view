import json
from scipy.optimize import least_squares
from hw4_rear_corner import ROOT, ASSETS, read_asset, source_drive, cv2, np

OUT=ROOT/'front_tree'
REF=876
REF_UV=np.array([567.,67.])
TRAIN=list(range(822,904,6))
TEST=[842,854,866,878,890,902]
def flow(a,b,xy):
    opts=dict(winSize=(19,19),maxLevel=3,criteria=(3,35,.005))
    p=np.array(xy,'f').reshape(-1,1,2)
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    r,t,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    return q[:,0],(s[:,0]*t[:,0]>0)&(np.linalg.norm(r[:,0]-p[:,0],axis=1)<1)
def track(ims):
    p={REF:REF_UV}
    for seqs in (sorted((s for s in TRAIN if s<REF),reverse=True), sorted(s for s in TRAIN if s>REF)):
        prev=REF
        for s in seqs:
            q,ok=flow(ims[prev],ims[s],[p[prev]])
            assert ok[0],(s,q)
            p[s]=q[0];prev=s
    return p
def solve(d,p):
    vs=[d.view('front',s) for s in p]
    dirs=np.array([v.rays(np.array([uv]))[0] for v,uv in zip(vs,p.values())])
    dirs/=np.linalg.norm(dirs,axis=1)[:,None]
    a=np.eye(3)-dirs[:,:,None]*dirs[:,None,:]
    x=np.linalg.solve(a.sum(0),(a@np.array([v.eye for v in vs])[:,:,None]).sum(0)[:,0])
    return least_squares(lambda xyz: np.array([v.project(xyz[None])[0][0]-uv for v,uv in zip(vs,p.values())]).ravel(),x,loss='soft_l1').x

# Centre of the lower fork, read independently on six magnified source crops.
# Pixels are in the frozen 640 x 360 rectified front camera.
MARKS={842:(525.3,88.0),854:(537.2,84.2),866:(551.2,75.0),
       878:(569.7,67.2),890:(593.0,61.7),902:(623.5,49.8)}
SEED=894

def observed_depth(v,uv,d,observations):
    ray=v.rays(np.array([uv]))[0]
    def residual(z):
        p=(v.eye+ray*z[0])[None]
        return np.concatenate([d.view('front',s).project(p)[0][0]-q for s,q in observations.items()])
    result=least_squares(residual,[75.],bounds=([1.],[250.]),loss='soft_l1')
    return result.x[0],np.linalg.norm(residual(result.x).reshape(-1,2),axis=1)

def nearby_centers(points,groups,d,track_uv):
    start=0; relevant={}; coverage=[]
    for g in groups:
        stop=start+g['new']; s=g['seq']
        if g['camera']=='front' and s in track_uv:
            ids=np.arange(start+g['ground_low_kept'],stop)
            view=d.view('front',s)
            uv,z=view.project(points['xyz'][ids])
            r=np.linalg.norm(uv-track_uv[s],axis=1)
            coverage.append(dict(seq=s,count_within_6px=int(sum(r<=6)),nearest_px=float(r.min())))
            if s==SEED:
                relevant=ids,uv,z,r
        start=stop
    assert start==len(points)
    return relevant,coverage

def correct_centers(d,gray,points,ids,uv,z,roi):
    # Source annotation bounds the lower fork and its visible stem. The
    # resulting metric depth comes from separate image tracks for each centre.
    keep=np.array([cv2.pointPolygonTest(roi,tuple(map(float,p)),False)>=0 for p in uv])
    ix=np.flatnonzero(keep)
    view=d.view('front',SEED)
    tracks={SEED:uv[ix].astype('f')}
    flags={SEED:np.ones(len(ix),bool)}
    for steps in (sorted((s for s in TRAIN if s<SEED),reverse=True),sorted(s for s in TRAIN if s>SEED)):
        prev=SEED
        for s in steps:
            q,ok=flow(gray[prev],gray[s],tracks[prev])
            tracks[s]=q;flags[s]=flags[prev]&ok;prev=s
    index=[];new_depth=[];per_track=[]
    for k,j in enumerate(ix):
        obs={s:tracks[s][k] for s in TRAIN if flags[s][k]}
        if len(obs)<10:continue
        depth,err=observed_depth(view,uv[j],d,obs)
        if np.median(err)>4 or np.max(err)>9:continue
        index.append(j);new_depth.append(depth);per_track.append(float(np.median(err)))
    jj=np.array(index,int)
    if not len(jj):raise RuntimeError('No validated branch centres')
    sel=ids[jj]
    scale=np.array(new_depth)/z[jj]
    xyz=(view.eye+(points['xyz'][sel]-view.eye)*scale[:,None]).astype('f4')
    axes=(points['axes'][sel].astype('f')*scale[:,None]).astype('f2')
    return sel,xyz,axes,uv[jj],per_track

def sigma_px(view,xyz,axes):
    p=(xyz-view.eye)@view.axes.T
    a,b=axes.astype(float).reshape(-1,2,3).transpose(1,0,2)
    h=np.cross(a,b)
    h*= (.16*np.minimum(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))/np.maximum(1e-8,np.linalg.norm(h,axis=1)))[:,None]
    def jac(v):
        v=v@view.axes.T
        return view.focal*(v[:,:2]-p[:,:2]*v[:,2:]/p[:,2:])/p[:,2:]
    j=np.stack([jac(v) for v in [a,b,h]],axis=2)
    return np.sqrt(np.linalg.eigvalsh(j@j.transpose(0,2,1)+.36*np.eye(2)))

def write_review(d,old_xyz,new_xyz,landmark):
    import subprocess
    import imageio_ffmpeg
    path=OUT/'front_tree_review.mp4'
    temp=path.with_suffix('.partial.mp4')
    seqs=range(min(TRAIN),max(TEST)+1,2)
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24',
         '-s','1280x404','-r','18','-i','-','-c:v','libx264','-crf','16','-preset','veryfast',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for s in seqs:
            im=d.frame('front',s)
            view=d.view('front',s)
            pt=view.project(landmark[None])[0][0]
            x=int(np.clip(round(pt[0])-58,0,520)); y=int(np.clip(round(pt[1])-50,0,225))
            crop=cv2.resize(im[y:y+135,x:x+120],(320,360))
            left=im.copy();cv2.rectangle(left,(x,y),(x+119,y+134),(0,225,240),1)
            panels=[left]
            for xyz,colour in [(old_xyz,(55,75,255)),(new_xyz,(255,230,45))]:
                panel=crop.copy()
                def marker(p):
                    return tuple(np.rint((p-[x,y]+.5)*8/3-.5).astype(int))
                for uv in view.project(xyz)[0]:
                    cv2.drawMarker(panel,marker(uv),colour,cv2.MARKER_CROSS,14,1,cv2.LINE_AA)
                if s in MARKS:
                    cv2.drawMarker(panel,marker(np.array(MARKS[s])),(0,230,255),cv2.MARKER_DIAMOND,15,1,cv2.LINE_AA)
                panels.append(panel)
            header=np.zeros((44,1280,3),'u1')
            for xx,title in [(10,f'Front camera   {(s-372)/36:.2f} s   |   frame {s}'),
                             (648,'Original splat centres'),(968,'Depth-corrected centres')]:
                cv2.putText(header,title,(xx,29),0,.68,(240,240,240),1,cv2.LINE_AA)
            proc.stdin.write(np.vstack((header,np.hstack(panels))).tobytes())
    finally:
        proc.stdin.close();proc.wait()
    cap=cv2.VideoCapture(str(temp))
    try:
        assert proc.returncode==0 and cap.get(3)==1280 and cap.get(4)==404 and cap.get(5)==18
        assert sum(cap.read()[0] for _ in range(len(seqs)+1))==len(seqs)
    finally:cap.release()
    temp.replace(path)

def run():
    OUT.mkdir(exist_ok=True)
    d=source_drive()
    try:
        images={s:d.frame('front',s) for s in sorted(set(TEST+TRAIN))}
        gray={s:cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for s,im in images.items()}
        obs=track(gray);xyz=solve(d,obs)
        points,route=read_asset(ASSETS/'full_scene_no_sky.js')
        groups=json.loads((ROOT/'sky_scene/generation.json').read_text())['groups']
        (ids,uv,z,r),coverage=nearby_centers(points,groups,d,obs)
        assert set(TRAIN).isdisjoint(TEST) and len(TRAIN)==14
        roi=np.float32([[598.5,77.5],[598.5,64],[600.0,58],[601,54],[603.5,48],
                        [606,43],[605,50],[603,54],[603,56],[608,53],[612,51],
                        [609,54],[604,58],[602,64],[602,77.5]])
        sel,new_xyz,new_axes,seed_uv,track_fit=correct_centers(d,gray,points,ids,uv,z,roi)
        view=d.view('front',SEED)
        baseline_z=float(np.median(z[r<=6]))
        baseline=view.eye+view.rays(obs[SEED][None])[0]*baseline_z
        src_z=view.project(xyz[None])[1][0]
        pre_z=view.project(points['xyz'][sel])[1];post_z=view.project(new_xyz)[1]
        old_width=sigma_px(view,points['xyz'][sel],points['axes'][sel])
        new_width=sigma_px(view,new_xyz,new_axes)
        np.testing.assert_allclose(view.project(new_xyz)[0],seed_uv,atol=.001)
        np.testing.assert_allclose(old_width,new_width,atol=.012)
        # Comparative per-centre measurements use fresh bidirectional flow
        # from the acquisition image directly to evaluation exposures.
        pre_err=[];post_err=[];rows=[];panels=[]
        for s in TEST:
            v=d.view('front',s);obs2=np.array(MARKS[s]);p0=v.project(baseline[None])[0][0];p1=v.project(xyz[None])[0][0]
            q,ok=flow(gray[SEED],gray[s],seed_uv)
            e0=np.linalg.norm(v.project(points['xyz'][sel])[0]-q,axis=1)[ok]
            e1=np.linalg.norm(v.project(new_xyz)[0]-q,axis=1)[ok]
            pre_err.extend(e0);post_err.extend(e1)
            rows.append(dict(seq=s,t=(s-372)/36,raw_mp4_frame=d.index['front'][s],mark=obs2.tolist(),
                old_proxy_uv=p0.tolist(),fitted_uv=p1.tolist(),before_px=float(np.linalg.norm(p0-obs2)),
                after_px=float(np.linalg.norm(p1-obs2)),flow_matches=len(e0)))
            bounds=np.vstack([p0,p1,obs2]); cx,cy=np.rint((bounds.min(0)+bounds.max(0))/2).astype(int)
            x=int(np.clip(cx-64,0,512)); y=int(np.clip(cy-42,0,276))
            tile=cv2.resize(images[s][y:y+84,x:x+128],(384,252))
            for pt,colour,marker in [(obs2,(0,230,255),cv2.MARKER_DIAMOND),(p0,(55,75,255),cv2.MARKER_TILTED_CROSS),(p1,(255,230,50),cv2.MARKER_CROSS)]:
                cv2.drawMarker(tile,tuple(np.rint((pt-[x,y]+.5)*3-.5).astype(int)),colour,marker,17,2,cv2.LINE_AA)
            cv2.putText(tile,f'{(s-372)/36:.2f}s',(8,239),0,.6,(255,255,255),2,cv2.LINE_AA)
            panels.append(tile)
        header=np.zeros((38,1152,3),'u1')
        cv2.putText(header,'Held-out front frames    diamond = observed fork    red = previous local depth    cyan = triangulated fork',(10,26),0,.61,(240,240,240),1,cv2.LINE_AA)
        cv2.imwrite(str(OUT/'heldout_fork.jpg'),np.vstack([header,np.hstack(panels[:3]),np.hstack(panels[3:])]))
        pic=images[REF].copy();cx,cy=REF_UV.astype(int)
        cv2.rectangle(pic,(cx-18,cy-19),(cx+18,cy+19),(0,230,255),2)
        cv2.putText(pic,'Front   14.00s   #876',(10,28),0,.65,(255,255,255),2,cv2.LINE_AA)
        zoom=cv2.resize(images[REF][cy-30:cy+30,cx-30:cx+30],(360,360))
        cv2.drawMarker(zoom,(182,182),(0,225,255),cv2.MARKER_DIAMOND,15,1,cv2.LINE_AA)
        cv2.imwrite(str(OUT/'front_fork.jpg'),np.hstack([pic,zoom]))
        np.savez_compressed(OUT/'front_tree_depth_patch.npz',indices=sel,xyz=new_xyz,axes=new_axes)
        stats=dict(source='full_scene_no_sky.js',source_seq=SEED,source_mp4_frame=d.index['front'][REF],
            reference_seq=REF,train=TRAIN,train_pixels={s:uv0.tolist() for s,uv0 in obs.items()},world_xyz_m=xyz.tolist(),
            reference_depth_m=float(d.view('front',REF).project(xyz[None])[1][0]),sampling=coverage,
            fork_depth_at_seed_m=float(src_z),fork_proxy_depth_before_m=baseline_z,held_out=rows,
            local_patch_centers=len(sel),centers_old_depth_m=pre_z.tolist(),centers_new_depth_m=post_z.tolist(),
            center_test_pairs=len(pre_err),center_median_before_px=float(np.median(pre_err)),
            center_median_after_px=float(np.median(post_err)),center_train_median_px=track_fit,
            projected_sigma_median_px=np.median(old_width,axis=0).tolist(),
            fork_test_median_px=[float(np.median([row[k] for row in rows])) for k in ('before_px','after_px')])
        (OUT/'front_tree_report.json').write_text(json.dumps(stats,indent=2))
        write_review(d,points['xyz'][sel],new_xyz,xyz)
        print(json.dumps({k:v for k,v in stats.items() if k not in ('train_pixels','held_out','sampling')},indent=1))
    finally:d.close()
if __name__=='__main__':run()
