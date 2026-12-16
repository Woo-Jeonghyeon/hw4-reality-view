"""Select jointly supported, raw-image-derived splat seeds (no overlay or object mesh)."""
from evidence import *

def new_seeds(tr,obs,xyz,params,d,wt,scores,sem,rgb,valid):
    normals=np.array([o[2] for o in obs])[:,:2]
    source=np.array([c==tr.source for k,c,_ in obs])
    low=(HEIGHT<3.3)[None,:]
    valid_row=valid[:,:,24]&(sem[:,:,24]!=254)
    sup=(scores>12)&STATIC[sem[:,:,24]]&valid_row
    count=(sup&low).sum(axis=1)
    seen=(valid_row&low).sum(axis=1)
    accept=(count>=np.maximum(12,.28*seen))
    # Triangulate row residuals across the accepted angular baselines.
    # Damped updates leave under-constrained directions unchanged.
    a=normals
    weight=wt*accept[:,None]*np.where(source[:,None],1.,.35)
    cov=np.einsum('ik,ij,il->kjl',weight,a,a)+np.eye(2)[None]*1.5
    rhs=np.einsum('ik,ij->kj',weight*d,a)
    delta=np.linalg.solve(cov,rhs[:,:,None])[:,:,0]
    delta=cv2.GaussianBlur(delta,(1,7),0)
    xyz=xyz.copy()
    xyz[:,:2]+=delta
    xyz[:,2]=HEIGHT
    # Only emit pixels supported by both the calibrated local coordinates and
    # two or more independent views. Do not connect or extrapolate missing rows.
    cols=tr.width*OFF
    possibles=[]
    track_side=np.flatnonzero(accept&source)
    for j in track_side:
        k,c,right=obs[j]
        # Generate candidates from measured rays inside a single resolved silhouette.
        keep=valid[j]&STATIC[sem[j]]&(np.abs(cols[None,:]-d[j,:,None])<.41*tr.width)
        keep&=np.abs(cols[None,:])<.52*tr.width
        keep&=(wt[j,:,None]>.12)&(scores[j,:,None]>7)
        ri,ci=np.nonzero(keep[:,::2])
        ci*=2
        if not len(ri):continue
        offset=cols[ci]-delta[ri]@right[:2]
        points=xyz[ri]+right*offset[:,None]
        color=rgb[j,ri,ci]
        eye,R=camera(k,c)
        depth=(points-eye)@R[2]
        px=depth/K[c][0]
        # Approximate the scene projection footprint of the local sensor samples.
        width=np.clip(np.maximum(.88*tr.width/6.,px*.77),.019,.07)
        tall=np.maximum(px*.75,.038)
        a=right*width[:,None]
        b=np.r_[params[2:],1.]*tall[:,None]
        possibles.append(np.c_[points,a,b,color,np.full(len(ri),j),ri])
    if not possibles:return None
    cloud=np.vstack(possibles)
    points=cloud[:,:3]
    aff=np.zeros((len(points),len(obs)))
    valid_view=np.zeros(aff.shape,bool)
    sem_view=np.zeros(aff.shape,bool)
    photos=np.zeros((len(points),len(obs),3),'f')
    for j in np.flatnonzero(accept):
        k,c,right=obs[j]
        uv,z=proj(k,c,points)
        x,y=np.rint(uv).astype(int).T
        ok=(x>1)&(x<638)&(y>1)&(y<339)&(z>1.5)
        samples=cache(c)[k][y.clip(0,415),x.clip(0,639)]
        pix=samples[:,:3].astype(float)
        err=np.mean(abs(pix-cloud[:,9:12]),axis=1)
        valid_view[:,j]=ok&(samples[:,3]!=254)
        sem_view[:,j]=ok&STATIC[samples[:,3]]
        strength=wt[j,cloud[:,13].astype(int)]
        aff[:,j]=np.exp(-(err/25.)**2)*sem_view[:,j]*(strength>.06)
        photos[:,j]=pix
    votes=(aff>.4).sum(axis=1)
    sidevotes=(aff[:,source]>.4).sum(axis=1)
    support=sem_view[:,source].sum(axis=1)
    seen=valid_view[:,source].sum(axis=1)
    passed=(votes>=2)&(sidevotes>=2)&(support>=seen*.42)
    # Reliable contrast and similar colors across multiple calibrated images give
    # the candidate a chance to survive joint photometric refinement.
    if not passed.any():return None
    cloud=cloud[passed]
    aff=aff[passed]
    photos=photos[passed]
    votes=votes[passed]
    support=support[passed]
    near=aff[:,source].sum(axis=1)
    far=aff[:,~source].sum(axis=1)
    quality=near+.35*far
    # Merge only at a fraction of angular width, not the baseline global .095m.
    step=np.clip(tr.width/6,.028,.060)
    cells=np.floor(cloud[:,:3]/[step,step,.042]).astype(np.int64)
    order=np.argsort(-quality)
    _,idx=np.unique(cells[order],axis=0,return_index=True)
    select=order[idx]
    p=cloud[select,:12].copy()
    colors=(photos*aff[:,:,None]).sum(axis=1)/np.maximum(aff.sum(axis=1,keepdims=True),.1)
    p[:,9:12]=colors[select]/255.
    # Initial opacity is closer to the original scene's seeds, then trained normally.
    alpha=.17+.17*np.minimum(quality[select]/5,1.)
    seeds=np.column_stack((p,alpha)).astype('f')
    metadata=np.column_stack((cloud[select,12:14],votes[select],near[select],far[select],quality[select]))
    return seeds,metadata

def make(cams,tag):
    groups=[];scores=[];report=[]
    start=time.time()
    for c in cams:
        for i,t in enumerate(tracks(c)):
            # Fast rejection of broad, weak or distant hypotheses.
            if t.sign<0 or t.strength<10 or t.width>.66: continue
            result=summarize_score(t)
            if result is None or not result[0]:continue
            support=result[1]
            if support[2]==0 and (support[0]<5 or t.strength<20):continue
            generated=new_seeds(*result[2])
            if generated is None: continue
            extra,meta=generated
            if len(extra)<50:continue
            if np.ptp(extra[:,2])<1.:continue
            assert extra.shape[1]==13 and np.isfinite(extra).all() and (extra[:,2]>.18).all()
            groups.append(extra)
            scores.append(np.column_stack((np.full(len(extra),len(report)),meta)))
            rec=dict(track=asdict(t),support=[float(x) for x in support],source_views=[[int(k),cam] for k,cam,axis in result[2][1]],count=len(extra),z=[float(extra[:,2].min()),float(extra[:,2].max())],xy=np.mean(extra[:,:2],axis=0).tolist())
            report.append(rec)
            print(c,i,t.frames[0], np.round(t.xy,2),len(extra),np.round(rec['z'],2),np.round(np.median(extra[:,9:12]*255,axis=0)),np.round(np.median(meta[:,2:5],axis=0),2),flush=True)
    if not groups:raise RuntimeError('No robust static tracks')
    out=np.vstack(groups)
    np.save(HERE/(tag+'_metadata.npy'),np.vstack(scores))
    (HERE/(tag+'_report.json')).write_text(json.dumps(report,indent=1))
    np.save(HERE/(tag+'.npy'),out)
    print('done:',out.shape,'seconds',time.time()-start)
if __name__=='__main__':
    make(CAMS[:2],sys.argv[1] if len(sys.argv)>1 else 'seeds')
