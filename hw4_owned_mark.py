"""Give a registered connected road marking one photographic owner in world coordinates."""
import base64
import json
from scipy.ndimage import distance_transform_edt, gaussian_filter
from pathlib import Path
from hw4_temporal_road import OUT, DEST, source_drive, indices, Reader, np, cv2

STEP=.04
RESULT=OUT/'owned_mark'
SCRATCH=Path('.orbit-review/owned-mark')

def ideal(uv,m):
    x=(uv-[319.5,207.5])/m[0]
    return x/np.maximum(.01,1-m[5]*(x*x).sum(-1,keepdims=True))*m[0]+[319.5,207.5]

def raw(x,m):
    q=(x-[319.5,207.5])/m[0]
    return q*(2/(1+np.sqrt(np.maximum(.01,1+4*m[5]*(q*q).sum(-1,keepdims=True)))))*m[0]+[319.5,207.5]

def perspective(x,H):
    q=x@H[:,:2].T+H[:,2]
    return q[...,:2]/np.where(abs(q[...,2:])>.0001,q[...,2:],.0001)

def pigment(im):
    b,g,r=im.astype('f').transpose(2,0,1)
    return (r-g>2)&(g-b>13)&(r>85)&((r+g)*.5-b>21)

def mask(im,objects):
    valid=np.ones(im.shape[:2],'u1')
    for obj in objects:cv2.fillPoly(valid,[np.asarray(obj['poly'],'i4')],0)
    valid=cv2.erode(valid,np.ones((13,13),'u1'))
    valid[:204]=0;valid[:,:6]=0;valid[:,-6:]=0;valid[-6:]=0
    return valid

def warp(im,grid,nearest=False):
    return cv2.remap(im,grid.astype('f'),None,cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)

def homography(a,b,va,vb,m):
    gray=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (a,b)]
    paint_mask=cv2.dilate(pigment(a).astype('u1'),np.ones((13,13),'u1'))*va
    pts=cv2.goodFeaturesToTrack(gray[0],1800,.001,3,mask=paint_mask,blockSize=5)
    if pts is None:return None
    def flow(i,j,p):
        return cv2.calcOpticalFlowPyrLK(gray[i],gray[j],p,None,winSize=(21,21),maxLevel=4)
    q,ok,_=flow(0,1,pts);rev,back,_=flow(1,0,q)
    u,v=np.rint(q[:,0]).astype(int).T
    good=(ok[:,0]>0)&(back[:,0]>0)&(np.linalg.norm(pts-rev,axis=2)[:,0]<.85)&(vb[np.clip(v,0,415),np.clip(u,0,639)]>0)
    paint_end=cv2.dilate(pigment(b).astype('u1'),np.ones((13,13),'u1'))
    good&=paint_end[np.clip(v,0,415),np.clip(u,0,639)]>0
    p,q=pts[good,0],q[good,0]
    if len(p)<10:return None
    H,keep=cv2.findHomography(ideal(p,m),ideal(q,m),cv2.RANSAC,1.6,maxIters=4000)
    if H is None or keep.sum()<10:return None
    return H

def select_component(photo,valid,seeds):
    yellow=pigment(photo)&valid
    _,labels,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(yellow.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1')))
    near=cv2.dilate(seeds,np.ones((15,15),'u1')).astype(bool)
    ids=labels[near & yellow]
    if not len(ids):return np.zeros_like(valid)
    idx=np.bincount(ids).argmax()
    return (labels==idx)&valid if stats[idx,cv2.CC_STAT_AREA]>=40 else np.zeros_like(valid)

def dilate(m,n):
    return cv2.dilate(m.astype('u1'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*n+1,2*n+1))).astype(bool)

def build(d,cam,end,track,read,masks):
    start=end-d.step
    # Local grid includes the old and the displaced outline, plus road shoulders.
    support=np.vstack([track['source'],track['target']])
    lo=np.floor((support.min(0)-4.5)/STEP)*STEP
    hi=support.max(0)+4.5
    xx,yy=np.meshgrid(np.arange(lo[0],hi[0],STEP),np.arange(lo[1],hi[1],STEP))
    world=np.dstack([xx,yy]);shape=xx.shape
    m=d.models[cam]
    # Compare both geo-referenced track ends in their own cameras. The
    # later image can see ground that was underneath the first camera.
    M=np.vstack([track['matrix'],[0.,0.,1.]])
    probes=[]
    for anchor,points in [(start,world),(end,perspective(world,np.linalg.inv(M)))]:
        xyz=points.reshape(-1,2)
        local=(xyz-d.pos[anchor-d.first])@d.world_axes(anchor)[:2,:2]
        uv=d.floor_uv(cam,anchor,local).reshape(*shape,2)
        depth=d.view(cam,anchor).project(np.c_[xyz,np.zeros(len(xyz))])[1].reshape(shape)
        visible=(depth>.2)&(uv[:,:,0]>=5)&(uv[:,:,0]<634)&(uv[:,:,1]>=204)&(uv[:,:,1]<410)
        probes.append((anchor,visible,ideal(uv,m)))
    seeds=np.zeros(shape,'u1');sx,sy=np.rint((np.array(track['target'])-lo)/STEP).astype(int).T;seeds[sy,sx]=1
    train=sorted(set(range(start,end+1,2))|{end})
    held=[s for s in range(start+1,end) if s%2 and s%3 and s not in train]
    seqs=sorted(train+held);imgs={s:read.read(s) for s in seqs}
    valid={s:mask(imgs[s],masks.get(str(s),masks.get(str(s-1),[]))) for s in seqs}
    H={start:np.eye(3)}
    for a,b in zip(train,train[1:]):
        step=homography(imgs[a],imgs[b],valid[a],valid[b],m)
        if step is None:break
        H[b]=step@H[a];H[b]/=H[b][2,2]
    probes=[p for p in probes if p[0] in H]
    if not probes:return None
    anchor,forward,anchor_uv=probes[-1]
    if len(probes)>1:
        ref,seen,ref_uv=probes[0]
        ref_in_anchor=perspective(ref_uv,H[anchor])
        overlap=seen&forward&np.isfinite(ref_in_anchor).all(2)
        if overlap.any():
            # Preserve the earlier georeferenced floor inside its measured
            # footprint. Extend the measured discrepancy continuously to the
            # other camera footprint, reducing its influence away from overlap.
            dist,nearest=distance_transform_edt(~overlap,return_indices=True)
            delta=(ref_in_anchor-anchor_uv)[tuple(nearest)]
            delta=gaussian_filter(delta,sigma=(1,1,0))
            anchor_uv=anchor_uv+delta*np.exp(-dist[:,:,None]*STEP/1.5)
            anchor_uv[seen]=ref_in_anchor[seen]
            forward=forward|seen
    x0=perspective(anchor_uv,np.linalg.inv(H[anchor]))
    cand=[]
    for s in train:
        if s not in H:continue
        grid=raw(perspective(x0,H[s]),m)
        photo=warp(imgs[s],grid);allowed=forward & (warp(valid[s].astype('f'),grid)>.999)
        comp=select_component(photo,allowed,seeds)
        if not comp.any():continue
        cand.append(dict(seq=s,photo=photo,valid=allowed,component=comp,grid=grid))
    if len(cand)<3:return None
    valid_n=np.sum([c['valid'] for c in cand],axis=0)
    votes=np.sum([dilate(c['component'],2) for c in cand],axis=0)
    # Require repeat observations; separate disconnected yellow curb caps and paint.
    consensus=(votes>=2)&(votes>=.5*valid_n)
    count,lab,stats,_=cv2.connectedComponentsWithStats(consensus.astype('u1'))
    labels=lab[dilate(seeds>0,8)&consensus]
    if not len(labels):return None
    consensus=lab==np.bincount(labels).argmax()
    for c in cand:
        gray=cv2.cvtColor(c['photo'],cv2.COLOR_BGR2GRAY)
        grad=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
        edge=dilate(c['component'],1)&~c['component']&consensus
        seen=c['component']&consensus
        fraction=float((dilate(seen,2)&consensus).sum()/consensus.sum())
        density=np.sqrt(abs(np.gradient(c['grid'][:,:,0],axis=1)*np.gradient(c['grid'][:,:,1],axis=0)-np.gradient(c['grid'][:,:,0],axis=0)*np.gradient(c['grid'][:,:,1],axis=1)))
        c['coverage']=fraction;c['quality']=fraction*(.8+.1*(float(np.median(density[seen]))/(float(np.median(density[seen]))+1.5))+.1*(float(np.mean(grad[edge]))/(float(np.mean(grad[edge]))+90))) if edge.any() and seen.any() else 0.
    owner=max(cand,key=lambda c:c['quality'])
    if owner['coverage']<.8:return None
    # Include measured bare pavement where the older displaced duplicate landed.
    displaced=np.median(np.array(track['source'])-np.array(track['target']),axis=0)/STEP
    shift=np.float32([[1,0,displaced[0]],[0,1,displaced[1]]])
    previous=cv2.warpAffine(consensus.astype('u1'),shift,shape[::-1])>0
    region=dilate(consensus|previous,12)
    src=owner['photo']
    agree=np.sum([c['valid'] & (abs(c['photo'].astype('i2')-src.astype('i2')).max(2)<24) for c in cand if c is not owner],axis=0)
    # A separately observed wide yellow face, unconfirmed texture and height edges
    # are left to the existing scene. Never texture an occluded source pixel.
    outside_paint=pigment(src)&~dilate(consensus,3)
    good=region&owner['valid']&(agree>=2)&~dilate(outside_paint,2)
    # Reject high-parallax boundaries: neither a curb edge nor its top is a paint sample.
    gray=cv2.cvtColor(src,cv2.COLOR_BGR2GRAY);dy=cv2.Sobel(gray,cv2.CV_32F,0,1);dx=cv2.Sobel(gray,cv2.CV_32F,1,0)
    nonpaint_edge=(np.hypot(dx,dy)>115)&~dilate(consensus,5)
    good &= ~dilate(nonpaint_edge,2)
    dist=cv2.distanceTransform(good.astype('u1'),cv2.DIST_L2,5)
    alpha=np.rint(255*np.clip(dist/3.,0,1)).astype('u1')
    # Feather on the asphalt. Paint observed by the owner and two other frames stays opaque.
    alpha[good & dilate(consensus,1)]=255
    if np.count_nonzero(alpha)<100:return None
    texture=np.dstack([src,alpha]);texture[alpha==0]=0
    success,png=cv2.imencode('.png',texture);assert success
    # A held exposure is never used to choose the owner, estimate H or construct alpha.
    # Predict its projection by interpolating the adjacent training projections.
    checks=[]
    truth_votes=np.zeros(shape,"u1");truth_count=np.zeros(shape,"u1")
    for s in held:
        a=max(k for k in train if k<s);b=min(k for k in train if k>s)
        if a not in H or b not in H:continue
        t=(s-a)/(b-a)
        testgrid=raw((1-t)*perspective(x0,H[a])+t*perspective(x0,H[b]),m)
        check=warp(imgs[s],testgrid)
        observed=region&forward&(warp(valid[s].astype('f'),testgrid)>.999)
        truth_votes+=(pigment(check)&observed).astype('u1');truth_count+=observed.astype('u1')
        ok=observed&(alpha>=250)
        focus=dilate(consensus,3)&ok
        if focus.sum()<80:continue
        test_y=pigment(check);owner_y=pigment(src)
        iou=(test_y&owner_y&focus).sum()/max(1,((test_y|owner_y)&focus).sum())
        edge_mask=cv2.morphologyEx(owner_y.astype('u1'),cv2.MORPH_GRADIENT,np.ones((3,3),'u1')).astype(bool)&focus&cv2.erode(ok.astype('u1'),np.ones((3,3),'u1')).astype(bool)
        observed_edges=cv2.morphologyEx(pigment(imgs[s]).astype('u1'),cv2.MORPH_GRADIENT,np.ones((3,3),'u1'))>0
        dt=cv2.distanceTransform((~observed_edges).astype('u1'),cv2.DIST_L2,5)
        errors=warp(dt,testgrid)[edge_mask]
        if not errors.size:continue
        checks.append(dict(seq=s,iou=round(float(iou),3),edge_p90_px=round(float(np.percentile(errors,90)),2),pixels=int(focus.sum())))
        if s==held[len(held)//2]:
            example=imgs[s].copy();u,v=np.rint(testgrid[edge_mask]).astype(int).T;example[np.clip(v,0,415),np.clip(u,0,639)]=[255,215,0];cv2.imwrite(str(RESULT/'heldout_overlay.jpg'),example)
    np.savez_compressed(SCRATCH/'heldout.npz',count=truth_count,votes=truth_votes,lo=lo,step=STEP)
    cv2.imwrite(str(SCRATCH/'texture.png'),texture)
    return dict(start=end,rect=[*(lo-STEP/2),shape[1]*STEP,shape[0]*STEP],image=base64.b64encode(png).decode()),dict(camera=cam,anchor=anchor,owner=owner['seq'],locked_at=end,candidates=[(c['seq'],round(c['coverage'],3),round(c['quality'],3)) for c in cand],heldout=checks,opaque=int((alpha==255).sum()),confirmed_paint=int((consensus&(alpha==255)).sum()),consensus_area=int(consensus.sum()))

def main():
    cv2.setNumThreads(2);RESULT.mkdir(exist_ok=True);SCRATCH.mkdir(exist_ok=True)
    tracks=json.loads((OUT/'road_tracks.json').read_text())
    masks=json.loads((DEST.parents[3]/'vehicle_tracks20_contact/traffic_masks.json').read_text())
    d=source_drive();maps=indices();patches=[];reports=[]
    try:
        for cam,observations in tracks.items():
            if not any(observations.values()):continue
            r=Reader(cam,maps[cam])
            try:
                for seq,groups in observations.items():
                    for model in groups:
                        item=build(d,cam,int(seq),model,r,masks[cam])
                        if item:
                            patch,report=item;patches.append(patch);reports.append(report)
            finally:r.cap.release()
    finally:d.close()
    print(json.dumps(reports),flush=True)
    if not patches:raise RuntimeError('No supported marking owner')
    (RESULT/'patches.js').write_text('window.ownedMarkPatches='+json.dumps(patches,separators=(',',':'))+';',encoding='ascii')
    (RESULT/'source_check.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
