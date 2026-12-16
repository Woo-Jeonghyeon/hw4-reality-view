"""Local whole-palm multi-view depth experiment on the unmodified 9 s sky-masked scene."""
import json
import subprocess
from unittest.mock import patch

from scipy.optimize import least_squares
import hw4_rear_corner as rig
import imageio_ffmpeg
from hw4_rear_corner import ROOT, ASSETS, Scene, read_asset, source_drive, cv2, np
from hw4_front_tree import solve, flow
from hw4_palm_check import camera, proj, samples

OUT=ROOT/'front_tree'
KEYS=[624,642,660,678,696]
# Each tuple marks the centre near the top of the visible stem, the centre of
# its contact, and the inner half-width of the stem, on rectified source frames.
STEMS={624:(257,155,256,201,2.1),642:(244,154,243.5,204,2.8),
       660:(222,145,222,207,4.1),678:(179,127,178,216,5.1),696:(78,100,74,242,7.0)}
# Independent observations kept out of both the geometry and the flow chains.
TEST={670:(202,143,201,212),686:(148,119,146,225)}
# Overlap of central crowns is ambiguous in the distant views. Confirm leaf
# membership in the clearer 9 s exposure where the next stem is to the right.
LEAF_REF=np.float32([[7,0],[92,0],[104,28],[100,47],[92,68],[85,86],
                     [80,99],[68,99],[62,79],[51,66],[41,45],[24,37],[5,20]])
LEAF_REGIONS={696:LEAF_REF,678:np.float32([[141,54],[152,35],[170,27],[190,32],
    [201,56],[195,84],[184,111],[178,124],[163,108],[150,85]]),
    660:np.float32([[200,94],[208,78],[222,72],[236,78],[240,97],[235,119],
    [224,140],[215,132],[205,114]])}
FRAMES=[s for s in range(612,697,2) if s not in TEST]
COLS=[(35,214,255),(76,224,104),(255,190,38)] # base, stem, foliage
def center_x(stem,y):
    tx,ty,bx,by=stem[:4]
    return bx+(tx-bx)*(by-y)/(by-ty)
def fit_axis(d,foot):
    def points(theta,h):
        return np.c_[foot[0]+theta[0]+h*theta[2],foot[1]+theta[1]+h*theta[3],foot[2]+h]
    h=np.arange(.25,2.2,.25)
    def residual(theta):
        values=[]
        for s in KEYS:
            uv,_=d.view('front',s).project(points(theta,h))
            values.extend(uv[:,0]-center_x(STEMS[s],uv[:,1]))
        return values
    theta=least_squares(residual,[0.,0.,0.,0.],loss='soft_l1').x
    return points(theta,np.array([0.]))[0],np.r_[theta[2:],1.]
def cylinder_depth(view,rays,foot,axis,radius):
    # Intersect the image ray with the visible side of the inclined trunk.
    n=axis/np.linalg.norm(axis)
    perp=rays-(rays@n)[:,None]*n
    off=view.eye-foot;off-=np.dot(off,n)*n
    a=(perp*perp).sum(1);b=perp@off;c=off@off-radius**2
    disc=b*b-a*c
    return (-b-np.sqrt(np.maximum(0,disc)))/a,disc
def track_depth(d,images,s,uv):
    tracks={s:uv.astype('f')};valid={s:np.ones(len(uv),bool)}
    for seqs in [sorted((t for t in FRAMES if t<s),reverse=True),sorted(t for t in FRAMES if t>s)]:
        last=s
        for t in seqs:
            q,ok=flow(images[last],images[t],tracks[last])
            tracks[t]=q
            valid[t]=valid[last]&ok&(q[:,0]>4)&(q[:,0]<635)&(q[:,1]>4)&(q[:,1]<355)
            last=t
    # Solve scalar ray depth in the acquisition camera using all consistent
    # image rays. Reweight twice by reprojection error to reject bad tracks.
    v=d.view('front',s);rays=v.rays(uv)
    times=np.array(sorted(tracks))
    aa=[];bb=[]
    for t in times:
        vt=d.view('front',t);q=(tracks[t]-vt.center)/vt.focal
        direction=rays@vt.axes.T;offset=(v.eye-vt.eye)@vt.axes.T
        aa.append(direction[:,:2]-q*direction[:,2:])
        bb.append(q*offset[2]-offset[:2])
    a=np.array(aa);b=np.array(bb)
    valid_mat=np.array([valid[t] for t in times]);weights=valid_mat.astype(float)
    for _ in range(3):
        z=(weights*(a*b).sum(2)).sum(0)/np.maximum(1e-10,(weights*(a*a).sum(2)).sum(0))
        xyz=v.eye+rays*z[:,None]
        err=np.array([np.linalg.norm(d.view('front',t).project(xyz)[0]-tracks[t],axis=1) for t in times])
        weights=valid_mat/np.maximum(1,err/1.5)
    good=valid_mat&(err<3)
    span=np.max(np.where(good,times[:,None],-999),axis=0)-np.min(np.where(good,times[:,None],999),axis=0)
    trusted=(good.sum(0)>=6)&(span>=12)&(good.sum(0)>=.75*valid_mat.sum(0))
    return xyz,z,trusted,tracks,valid
def mask_polygon(uv,poly):
    return np.array([cv2.pointPolygonTest(poly,tuple(p.astype(float)),False)>=0 for p in uv])
def groups_for_tree(rows):
    start=0
    for g in rows:
        stop=start+g['new']
        if g['seq'] in KEYS and g['camera']=='front':
            yield g['seq'],np.arange(start+g['ground_low_kept'],stop)
        start=stop
def edits(d,pts,rows,foot,axis):
    frames={s:d.frame('front',s) for s in FRAMES}
    imgs={s:cv2.cvtColor(v,cv2.COLOR_BGR2GRAY) for s,v in frames.items()}
    all_ids=[];all_pos=[];all_ratio=[];all_kind=[];all_seq=[];sources=[];doubt=0
    for s,ids in groups_for_tree(rows):
        v=d.view('front',s);uv,z=v.project(pts['xyz'][ids])
        tx,ty,bx,by,hw=STEMS[s];x,y=uv.T
        stem=(y>=ty)&(y<=by-1)&(abs(x-center_x(STEMS[s],y))<=hw)
        zj,disc=cylinder_depth(v,v.rays(uv),foot,axis,.20)
        st=np.flatnonzero(stem&(disc>=0)&(zj>0))
        # Search a broad canopy window, then accept only locally trackable
        # leaf samples that triangulate close to this trunk and stay within
        # the visible near crown in the independent source annotation at 9 s.
        refdepth=v.project(foot[None])[1][0]
        rr=v.focal*2.45/refdepth
        cand=np.flatnonzero((abs(x-tx)<rr)&(y<ty+2)&(y>=4)&(y>by-v.focal*6.8/refdepth)&~stem)
        leaf=np.empty(0,int);ld=np.empty(0)
        if len(cand):
            xyz,dep,good,q,tracked=track_depth(d,imgs,s,uv[cand])
            zheight=xyz[:,2]-foot[2]
            dist=np.linalg.norm(xyz[:,:2]-(foot[:2]+zheight[:,None]*axis[:2]),axis=1)
            inside=np.zeros(len(cand),bool)
            for ref,poly in LEAF_REGIONS.items():
                if ref==s:continue
                coords=np.clip(np.rint(q[ref]).astype(int),[0,0],[639,359])
                inside |= tracked[ref]&mask_polygon(q[ref],poly)&(imgs[ref][coords[:,1],coords[:,0]]<133)

            # Sky gaps visible between the fronds have high grey intensity.
            good &= inside&(dist<2.3)&(zheight>1.8)&(zheight<6.8)
            leaf=cand[good];ld=dep[good];doubt+=len(cand)-len(leaf)
        ix=np.r_[st,leaf];depth=np.r_[zj[st],ld]
        new=v.eye+v.rays(uv[ix])*depth[:,None]
        kind=np.r_[np.where(y[st]>by-(by-ty)*.25,0,1),np.full(len(leaf),2)].astype(int)
        all_ids.extend(ids[ix]);all_pos.extend(new);all_ratio.extend(depth/z[ix]);all_kind.extend(kind);all_seq.extend([s]*len(ix))
        im=frames[s].copy()
        for j in cand:
            cv2.circle(im,tuple(np.rint(uv[j]).astype(int)),1,(140,110,130),-1)
        for p,k in zip(uv[ix],kind):cv2.circle(im,tuple(np.rint(p).astype(int)),1,COLS[k],-1)
        if s in samples:
            x0=int(np.clip(bx-84,0,470));tile=cv2.resize(im[:255,x0:x0+168],(252,382))
            cv2.putText(tile,f'{(s-372)/36:.1f} s',(6,372),0,.63,(255,255,255),1,cv2.LINE_AA);sources.append(tile)
        print(s,'stem',len(st),'leaves',len(leaf),'candidates',len(cand),flush=True)
    cv2.imwrite(str(OUT/'palm_registered_sources.jpg'),np.hstack(sources))
    return (np.array(all_ids,int),np.array(all_pos,'f'),np.array(all_ratio),np.array(all_kind),np.array(all_seq),doubt)

def validate(d,orig,fixed,ids,kind,src,rows,foot):
    measurements={}
    for angle in [-20,0,20]:
        eye,b=camera(d,angle);xs=[[],[]]
        for s,group in groups_for_tree(rows):
            if s not in samples:continue
            lo,top,hi,bot=samples[s][1]
            uv,_=d.view('front',s).project(orig['xyz'][group])
            inside=(uv[:,0]>=lo)&(uv[:,0]<=hi)&(uv[:,1]>=top)&(uv[:,1]<=bot)
            for j,data in enumerate((orig,fixed)):
                xs[j].append(float(np.median(proj(data['xyz'][group[inside]],eye,b)[:,0])))
        measurements[angle]=dict(median_x=xs,spread_px=[float(np.ptp(x)) for x in xs])
    hold=[];panels=[]
    for s,m in TEST.items():
        v=d.view('front',s);im=d.frame('front',s)
        u0,z0=v.project(orig['xyz'][ids]);u1,z1=v.project(fixed['xyz'][ids])
        keep=(kind<2)&(z0>0)&(z1>0)&(u1[:,1]>=m[1]+3)&(u1[:,1]<=m[3]-4)
        row={'seq':s,'samples':int(keep.sum())};pair=[]
        for name,u in [('before',u0),('after',u1)]:
            dx=abs(center_x(m,u[keep,1])-u[keep,0])
            row[name]=float(np.median(dx))
            pic=im.copy()
            for pt in u[keep]:
                cv2.circle(pic,tuple(np.rint(pt).astype(int)),1,(0,200,255) if name=='before' else (255,220,25),-1)
            cv2.line(pic,(m[0],m[1]),(m[2],m[3]),(255,255,255),1)
            x0=m[2]-80
            pair.append(cv2.resize(pic[62:242,x0:x0+160],(240,270)))
        panels.append(np.hstack(pair));hold.append(row)
    cv2.imwrite(str(OUT/'palm_heldout_stem.jpg'),np.hstack(panels))
    return measurements,hold
def verify_leaves_and_neighbours(d,original,corrected,ids,kind,src,groups):
    # The two previously withheld images are sampled only for scoring.
    # Reach them along an interleaved odd-frame path independent of the
    # even-frame paths used to estimate depth. A round trip rejects drift.
    seqs=sorted(set(range(min(KEYS)+1,max(KEYS),2))|set(KEYS)|set(TEST))
    gray={s:cv2.cvtColor(d.frame('front',s),cv2.COLOR_BGR2GRAY) for s in seqs}
    results={}
    for t in TEST:
        before=[];after=[]
        for s in np.unique(src[kind==2]):
            sel=ids[(src==s)&(kind==2)]
            view=d.view('front',int(s)); uv=view.project(original['xyz'][sel])[0]
            between=[k for k in range(min(s,t)+1,max(s,t),2) if k%2==1]
            path=[s]+(between if t>s else between[::-1])+[t]
            q=uv.astype('f');valid=np.ones(len(sel),bool)
            for a,b in zip(path,path[1:]):
                q,ok=flow(gray[a],gray[b],q);valid &= ok
            target=q.copy()
            for a,b in zip(path[::-1],path[-2::-1]):
                q,ok=flow(gray[a],gray[b],q);valid &= ok
            valid &= np.linalg.norm(q-uv,axis=1)<1.25
            test_view=d.view('front',t)
            for data,errors in [(original,before),(corrected,after)]:
                delta=test_view.project(data['xyz'][sel])[0]-target
                errors.extend(np.linalg.norm(delta[valid],axis=1))
        if before:
            results[int(t)]=dict(pairs=len(before),median_before=float(np.median(before)),
                                 median_after=float(np.median(after)))
    controls={}
    # Interior strips on other, visibly distinct trunks in each original.
    for s,g in groups_for_tree(groups):
        boxes={660:(240,155,246,194),678:(191,147,197,197),696:(116,137,122,205)}
        if s not in boxes:continue
        u,v=d.view('front',s).project(original['xyz'][g])[0].T
        l,t,r,b=boxes[s];selection=g[(u>=l)&(u<=r)&(v>=t)&(v<=b)]
        assert len(selection) and not np.intersect1d(selection,ids).size
        controls[s]=len(selection)
    return results,controls

def observed_fronds(d,foot,axis,existing):
    from scipy.spatial import cKDTree
    frames={s:d.frame('front',s) for s in FRAMES}
    gray={s:cv2.cvtColor(v,cv2.COLOR_BGR2GRAY) for s,v in frames.items()}
    seen=cKDTree(existing)
    cells=set();chunks=[];sources=[]
    for s in [678,660,696]:
        im=frames[s];view=d.view('front',s)
        mask=np.zeros(im.shape[:2],'u1')
        cv2.fillPoly(mask,[LEAF_REGIONS[s].astype('i4')],1)
        y,x=np.where((mask[::2,::2]>0)&(gray[s][::2,::2]<133))
        uv=np.c_[x*2,y*2].astype(float)
        xyz,z,good,tracks,valid=track_depth(d,gray,s,uv)
        support=np.zeros(len(uv),bool)
        for ref,poly in LEAF_REGIONS.items():
            if ref==s:continue
            q=tracks[ref];xx,yy=np.clip(np.rint(q).astype(int),[0,0],[639,359]).T
            support |= valid[ref]&mask_polygon(q,poly)&(gray[ref][yy,xx]<133)
        h=xyz[:,2]-foot[2]
        r=np.linalg.norm(xyz[:,:2]-(foot[:2]+h[:,None]*axis[:2]),axis=1)
        take=good&support&(h>1.8)&(h<6.8)&(r<2.3)&(seen.query(xyz)[0]>.065)
        chosen=[]
        for i in np.flatnonzero(take):
            cell=tuple(np.floor(xyz[i]/.05).astype(int))
            if cell not in cells:
                cells.add(cell);chosen.append(i)
        if not chosen:continue
        ii=np.array(chosen)
        # Two-pixel sampling footprint; RGB comes from the acquisition image.
        rad=(1.35*z[ii]/view.focal)[:,None]
        spl=np.empty(len(ii),dtype=[('xyz','<f4',3),('axes','<f2',6),('rgba','u1',4)])
        spl['xyz']=xyz[ii]
        spl['axes']=np.hstack([rad*view.axes[0],rad*view.axes[1]])
        xx,yy=uv[ii].astype(int).T
        spl['rgba'][:,:3]=im[yy,xx,::-1];spl['rgba'][:,3]=215
        chunks.append(spl);sources.extend([s]*len(ii))
    return np.concatenate(chunks),np.array(sources)

def render(d,a,b,foot):
    old=Scene(a);new=Scene(b,old.ctx);cuts=[];frames={};overlap={}
    video=OUT/'palm_whole_orbit_9s.mp4';tmp=video.with_suffix('.partial.mp4')
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24',
         '-s','960x398','-r','18','-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    angles=list(range(0,-21,-1))+list(range(-19,21))+list(range(19,-1,-1))
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        with patch.object(rig,'orbit',lambda angle:camera(d,angle)):
            for angle in angles:
                if angle not in frames:
                    eye,basis=camera(d,angle);root=proj(foot[None],eye,basis)[0]
                    # A common crop of the full 640 x 360 framebuffer, with
                    # enough room above the foot to show the entire crown.
                    x=int(np.clip(round(root[0])-140,0,352));y=int(np.clip(round(root[1])-187,0,144))
                    before=old.draw(angle);after=new.draw(angle)
                    dif=np.any(before!=after,axis=2)
                    overlap[angle]=int(dif.sum())
                    pair=[cv2.resize(im[y:y+216,x:x+288],(480,360)) for im in (before,after)]
                    head=np.zeros((38,960,3),'u1')
                    for left,t in [(6,f'Original    9.00 s    {angle:+d} deg'),(486,'Multi-view depth    same view')]:
                        cv2.putText(head,t,(left,26),0,.62,(235,235,235),1,cv2.LINE_AA)
                    frames[angle]=np.vstack([head,np.hstack(pair)])
                proc.stdin.write(frames[angle].tobytes())
    finally:proc.stdin.close();proc.wait()
    cap=cv2.VideoCapture(str(tmp))
    try:
        assert proc.returncode==0 and cap.get(3)==960 and cap.get(4)==398 and cap.get(5)==18
        assert sum(cap.read()[0] for _ in range(len(angles)+1))==len(angles)
        assert all(v>0 for v in overlap.values())
    finally:cap.release()
    tmp.replace(video)
    cv2.imwrite(str(OUT/'palm_whole_angles.jpg'),np.vstack([frames[t] for t in (-20,0,20)]))
    return len(angles)
def run():
    d=source_drive()
    try:
        pts,route=read_asset(ASSETS/'full_scene_no_sky.js');p=pts[:int(route[162,3])]
        rows=json.loads((ROOT/'sky_scene/generation.json').read_text())['groups']
        foot=solve(d,{s:np.array(STEMS[s][2:4]) for s in KEYS})
        axis_base,axis=fit_axis(d,foot)
        ids,xyz,scale,kind,src,rejected=edits(d,p,rows,axis_base,axis)
        assert len(set(ids))==len(ids) and np.isfinite(xyz).all() and np.all(scale>0)
        corrected=p.copy();corrected['xyz'][ids]=xyz
        corrected['axes'][ids]=p['axes'][ids].astype('f')*scale[:,None]
        for s in np.unique(src):
            g=ids[src==s];v=d.view('front',int(s))
            np.testing.assert_allclose(v.project(p['xyz'][g])[0],v.project(corrected['xyz'][g])[0],atol=.002)
        other=np.ones(len(p),bool);other[ids]=False
        assert np.array_equal(p[other],corrected[other])
        metrics,test=validate(d,p,corrected,ids,kind,src,rows,foot)
        leaf_test,neighbours=verify_leaves_and_neighbours(d,p,corrected,ids,kind,src,rows)
        extra,extra_src=observed_fronds(d,axis_base,axis,xyz[kind==2])
        final=np.concatenate((corrected,extra))
        nf=render(d,p,final,foot)
        np.savez_compressed(OUT/'palm_whole_patch.npz',indices=ids,xyz=xyz,axes=corrected['axes'][ids],kind=kind,source_seq=src,additional_splats=extra,additional_source=extra_src)
        report=dict(source='full_scene_no_sky.js',fixed_scene_seq=696,foot_xyz=foot.tolist(),axis=axis.tolist(),
                    base_stem_leaf_counts=np.bincount(kind,minlength=3).tolist(),unassigned_leaf_candidates=rejected,
                    leaf_test=leaf_test,adjacent_stem_controls=neighbours,added_observed_leaves=len(extra),keyframes=KEYS,base_comparison=metrics,heldout_stem_centerline=test,orbit_frames=nf)
        (OUT/'palm_whole_report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)
    finally:d.close()
if __name__=='__main__':run()
