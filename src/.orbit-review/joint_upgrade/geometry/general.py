"""Training-only ridge triangulation with per-splat observation provenance.

Run after rig.py, support.py and track.py. All lengths are metres in the fixed COLMAP
world coordinate system. Height slices are local search neighborhoods, not surfaces.
Neither mesh nor level-specific colors are emitted. Each Gaussian starts with
measured RGB and calibrated rays that matched at two or more distinct times.
"""
from build import *
from functools import lru_cache

@lru_cache(maxsize=None)
def ridges(c):
    return prep(c)

def reprojection_check(t):
    """Leave each detected training bearing out and predict its azimuth from the others."""
    arr,rays,eyes=ridges(t.source)
    ids=[]
    for k in t.frames:
        take=np.flatnonzero((arr[:,0]==k)&(arr[:,6]==t.sign))
        q=t.xy-eyes[take]
        dot=np.einsum('ij,ij->i',q,rays[take])
        err=np.abs(np.arctan2(cross(q,rays[take]),dot))
        ids.append(take[err.argmin()])
    o=eyes[ids];d=rays[ids];normal=np.column_stack([d[:,1],-d[:,0]])
    r=(o*normal).sum(1)
    pred=[];size=[]
    for j in range(len(o)):
        keep=np.arange(len(o))!=j
        a=normal[keep];h=a.T@a
        if np.linalg.cond(h)>600:continue
        q=np.linalg.solve(h,a.T@r[keep])-o[j]
        if q@d[j]<=0:continue
        pred.append(abs(np.arctan2(q@normal[j],q@d[j]))*K[t.source][0])
        size.append(np.clip(t.width/np.linalg.norm(q)*K[t.source][0],2,50))

    if not pred:return 100.,100.,0.,len(pred)
    return float(np.median(pred)),float(np.median(np.array(pred)/size)),float(np.mean(np.array(pred)<.55*np.array(size)+2)),len(pred)

def verify(t):
    # Search all three input cameras for independent temporal and cross-camera observations.
    # A camera contributes only if the material was visible in its calibrated field.
    obs=[entry for c in CAMS for entry in measures(t,c,span=75)]
    if len(obs)<3:return None
    xyz,params,d,wt,scores,sem,rgb,valid=refine(t,obs)
    row=valid[:,:,24]&(sem[:,:,24]!=254)
    boundary=(HEIGHT<3.3)[None,:]
    support=(scores>14)&STATIC[sem[:,:,24]]&row
    seen=(row&boundary).sum(axis=1)
    agrees=(support&boundary).sum(axis=1)>=np.maximum(12,.34*seen)
    source=np.array([c==t.source for k,c,r in obs])
    strong=agrees&source
    aux=agrees&~source
    ratio=strong.sum()/max(1,(source&(seen>=35)).sum())
    core=(support[source].sum(axis=0)>=2)&(HEIGHT<3.7)
    z=HEIGHT[core]
    if not len(z):return None
    measure=dict(source_inliers=int(strong.sum()),source_visible=int((source&(seen>=35)).sum()),
                 other_inliers=int(aux.sum()),other_visible=int((~source&(seen>=35)).sum()),
                 inlier_fraction=float(ratio),core_m=float(len(z)*.045),
                 z_span_m=float(np.ptp(z)),tilt=np.round(params[2:],6).tolist(),
                 correction_m=np.round(params[:2],6).tolist())
    return measure,(t,obs,xyz,params,d,wt,scores,sem,rgb,valid)

def select_track(t,e):
    if t.width>.68 or t.strength<11:return 'weak-ridge'
    if e['source_inliers']<3 or e['inlier_fraction']<.46:return 'weak-temporal-support'
    if e['core_m']<1. or e['z_span_m']<1.05:return 'short-visible-run'
    if e['other_inliers']<1 and (e['source_inliers']<5 or e['inlier_fraction']<.58):return 'no-independent-support'
    if t.separation<.40:return 'small-parallax'
    if not e['other_inliers'] and e['leave_out_normalized']>.30:return 'weak-unilateral'
    if e['leave_out_count']<3 or (e['leave_out_normalized']>.50 and e['leave_out_median_px']>4):
        return 'poor-bearing-transfer'
    if e['leave_out_success']<.50:return 'unstable-correspondence'
    return 'ok'

def associations(data,seeds,metadata):
    tr,obs,xyz,params,d,wt,scores,sem,rgb,valid=data
    seedrow=metadata[:,1].astype(int)
    size=len(seeds)
    source=np.array([c==tr.source for k,c,_ in obs])
    detected=(scores>12)&STATIC[sem[:,:,24]]&valid[:,:,24]
    low=(HEIGHT<3.3)[None,:]
    seen=(valid[:,:,24]&(sem[:,:,24]!=254)&low).sum(axis=1)
    include=(detected&low).sum(axis=1)>=np.maximum(12,.28*seen)
    # Preserve each camera pixel that would support the TRACED position using
    # unfitted training color. Never let a fit check on the seed itself suffice.
    sup=np.zeros((size,len(obs)),bool)
    records=[]
    for j in np.flatnonzero(include):
        k,c,u=obs[j]
        assert c in SPLIT[k]['cameras']
        uv,z=proj(k,c,seeds[:,:3].astype(float))
        x,y=np.rint(uv).astype(int).T
        ok=(x>1)&(x<638)&(y>1)&(y<339)&(z>1.5)
        samples=cache(c)[k][y.clip(0,415),x.clip(0,639)]
        err=np.abs(samples[:,:3]-255*seeds[:,9:12]).mean(axis=1)
        test=ok&STATIC[samples[:,3]]&(wt[j,seedrow]>.06)&(err<24)
        sup[:,j]=test
        ii=np.flatnonzero(test)
        if len(ii):
            records.append(np.column_stack([ii,np.full(len(ii),k),np.full(len(ii),CAMS.index(c)),
                uv[ii],z[ii],samples[ii],err[ii],wt[j,seedrow[ii]]]))
    if not records:return None
    rows=np.vstack(records)
    # Angle diversity from actual supporting cameras, requiring distinct timestamps.
    keys=np.array([k for k,c,r in obs])
    samples=np.array([camera(k,c)[0] for k,c,r in obs])
    eye_delta=samples[:,:2]-np.array(tr.xy)
    bearings=np.arctan2(eye_delta[:,1],eye_delta[:,0])
    ref=bearings[source][0]
    separation=np.angle(np.exp(1j*(bearings-ref)))
    lo=np.where(sup&source,separation[None,:],1e3).min(axis=1)
    hi=np.where(sup&source,separation[None,:],-1e3).max(axis=1)
    dt=np.where(sup,keys[None,:],-1).max(axis=1)-np.where(sup,keys[None,:],1e3).min(axis=1)
    good=(sup[:,source].sum(1)>=2)&(dt>0)&(hi-lo>.05)
    # Reject unsupported isolated points far from adjacent observed heights.
    count=np.bincount(seedrow[good],minlength=N)
    good&=np.convolve(count>0,np.ones(7),mode='same')[seedrow]>=3
    if good.sum()<45:return None

    used=rows[good[rows[:,0].astype(int)]].copy()
    new_id=np.cumsum(good)-1
    used[:,0]=new_id[used[:,0].astype(int)]
    colors=used[:,6:9]
    # Use only directly supporting train pixels. Normalize radiance once.
    denom=np.bincount(used[:,0].astype(int))
    if np.min(denom)<2:raise AssertionError('insufficient rows')
    out=seeds[good].copy()
    out[:,9:12]=np.stack([np.bincount(used[:,0].astype(int),weights=channel) for channel in colors.T],axis=1)/(255*denom[:,None])
    info=np.column_stack([sup[good].sum(1),sup[good][:,source].sum(1),sup[good][:,~source].sum(1),
           (hi-lo)[good],metadata[good,-1]])
    return out,info,used

def duplicate(t,others):
    # A single ridge can yield both front-camera and side-camera hypotheses.
    # Suppress nearby or nearly coincident hypotheses in shared views.
    for ref in others:
        if ref.sign!=t.sign:continue
        delta=np.linalg.norm(np.subtract(ref.xy,t.xy))
        if delta<max(.24,.75*(t.width+ref.width)):return True
        if delta>max(1.8,4*(t.width+ref.width)):continue
        overlap=[]
        for track in (ref,t):
            c=track.source
            for k in track.frames:
                a=np.array(t.xy)-camera(k,c)[0][:2]
                b=np.array(ref.xy)-camera(k,c)[0][:2]
                lateral=abs(cross(a,b))/max(np.linalg.norm(a),np.linalg.norm(b))
                overlap.append(lateral<.58*(t.width+ref.width))
        if np.mean(overlap)>.58:return True
    return False

def make_general(tag):
    stats=[];proposals=[]
    start=time.time()
    for c in CAMS:
        for i,t in enumerate(tracks(c)):
            if t.width>.68 or t.strength<11:continue
            err,ratio,ok,n=reprojection_check(t)
            if n<3 or (err>5 and ratio>.6):continue
            row=verify(t)
            if row is None:continue
            e,data=row
            e.update(dict(leave_out_median_px=err,leave_out_normalized=ratio,leave_out_success=ok,leave_out_count=n))
            status=select_track(t,e)
            note=dict(track=asdict(t),input_index=i,checks=e,status=status)
            stats.append(note)
            if status!='ok':continue
            initial=new_seeds(*data)
            if initial is None:
                note['status']='weak-candidates';continue
            res=associations(data,*initial)
            if res is None:
                note['status']='weak-observations';continue
            extra,meta,assoc=res
            if np.ptp(extra[:,2])<1.05:
                note['status']='short-height';continue
            note['count']=len(extra)
            note['z']=[float(extra[:,2].min()),float(extra[:,2].max())]
            note['xy']=np.mean(extra[:,:2],axis=0).tolist()
            quality=t.strength*min(1.,t.separation/.65)*min(1.,e['source_inliers']/6)*(1.+.4*(e['other_inliers']>0))/(1.+ratio)
            proposals.append((quality,t,note,extra,meta,assoc))
            print('proposal',c,i,t.frames[0],t.sign,len(extra),round(quality,2),flush=True)
        print(c,'seconds',round(time.time()-start,2),flush=True)
    result=[];metadata=[];associated=[];accepted=[];report=[];offset=0
    for _,t,note,extra,meta,assoc in sorted(proposals,key=lambda x:-x[0]):
        if duplicate(t,accepted):
            note['status']='duplicate';continue
        accepted.append(t)
        result.append(extra)
        metadata.append(np.column_stack((np.full(len(extra),len(report)),meta)))
        assoc[:,0]+=offset
        associated.append(assoc)
        note['offset']=offset
        offset+=len(extra)
        report.append(note)
    out=np.vstack(result)
    assert np.isfinite(out).all()
    intids=np.vstack(metadata).astype('f')
    photo=np.vstack(associated).astype('f')
    photo=photo[np.argsort(photo[:,0],kind='stable')]
    assert len(intids)==len(out)
    assert np.array_equal(np.bincount(photo[:,0].astype(int)),intids[:,1].astype(int))
    np.savez_compressed(HERE/(tag+'_evidence.npz'),metadata=intids,observations=photo,
        cameras=CAMS,metadata_columns=['track','n_total','n_primary','n_other','angle_rad','quality'],
        observation_columns=['seed','frame','camera','u','v','depth','r','g','b','class','err_initial_rgb','contrast_weight'])
    (HERE/(tag+'_report.json')).write_text(json.dumps(report,indent=1))
    (HERE/(tag+'_candidates.json')).write_text(json.dumps(stats,indent=1))
    np.save(HERE/(tag+'.npy'),out)
    print('done',len(accepted),'tracks',out.shape,len(photo),'observations',time.time()-start,'s')
if __name__=='__main__':
    make_general(sys.argv[1] if len(sys.argv)>1 else 'seeds_v2')
