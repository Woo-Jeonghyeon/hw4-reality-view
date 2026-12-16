"""Straighten the near stripe and register historical paint across the upper-left gap."""
import subprocess
from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d


from render_hw4_chase_yellow_join import (
    AX, BASE, DST, FFMPEG, FRONT, H, OUTPUT as PREVIOUS, PILLAR_MODEL,
    POSES, ROOT, SEQS, W, footprint_mask, label_canvas, outlines, photo,
    planes, project, sample_source, screen_surface, smooth,
)
from render_hw4_registered_history import history_inputs
from refine_hw4_history_seams import extra_objects

OUTPUT = ROOT/"hw4_chase_straight_paint_5s.mp4"
REG = np.s_[100:224,42:302]


def chroma(im):
    b,g,r=im.astype("f").transpose(2,0,1)
    return (g+r)*.5-b


def stripe_trace(im, lat, protect):
    rows=np.arange(H)
    score=chroma(im)
    elig=(abs(lat-2.7)<.95)&~protect
    peak=np.where(elig,score,-100).argmax(axis=1)
    ix=np.clip(peak[:,None]+np.arange(-5,6),0,W-1)
    weights=np.maximum(0,score[rows[:,None],ix]-.45*score[rows,peak,None])
    center=(ix*weights).sum(axis=1)/np.maximum(weights.sum(axis=1),.0001)
    ok=(score[rows,peak]>19)&(peak>3)&(center>3)
    return center,ok


def straighten(im,lat,protected,seq):
    rows=np.arange(H)
    center,ok=stripe_trace(im,lat,protected)
    high=ok&(rows>=126)&(rows<=154)
    low=ok&(rows>=283)&(rows<=320)
    if seq<434 or high.sum()<8 or low.sum()<8:
        return im,np.zeros((H,W),bool),None
    # Two observed banks anchor one straight line in the chase camera.
    # Equal bank weights keep the more densely sampled near end from dominating.
    ends=np.array([[np.median(rows[z]),np.median(center[z])] for z in (high,low)])
    k,b=np.polyfit(ends[:,0],ends[:,1],1)
    target=k*rows+b
    selected=ok&(rows>=117)&(rows<=334)&(abs(center-target)<16)
    if selected.sum()<85:return im,np.zeros((H,W),bool),None
    actual=np.interp(rows,rows[selected],center[selected])
    actual=gaussian_filter1d(median_filter(actual,3),1)
    diff=actual-target
    xx=np.arange(W,dtype="f")[None,:]
    dist=abs(xx-target[:,None])
    # Include the adjacent curb in the same translation, tapering only on asphalt.
    radius=np.clip((rows-85)*.17,5,41)[:,None]
    strength=smooth((radius+8-dist)/8)*smooth((rows-118)/15)[:,None]*smooth((335-rows)/16)[:,None]
    strength*=~protected
    mx=(xx+strength*diff[:,None]).astype("f")
    my=np.broadcast_to(rows[:,None],mx.shape).astype("f")
    out=cv2.remap(im,mx,my,cv2.INTER_LINEAR)
    mask=(strength>0)&(abs(diff[:,None])>.015)
    return out,mask,target


def feature(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype("f")
    return np.dstack((gray-cv2.GaussianBlur(gray,(1,17),3),chroma(im)))


def correspondences(ref,src,valid,bank,lat):
    # Match real stripe ridges at both banks in short vertical cross sections.
    # White paint uses local luminance contrast; yellow uses chroma contrast.
    rf,sf=feature(ref),feature(src)
    points=[]
    for x in range(5,bank.shape[1]-5,3):
        for channel in (0,1):
            sig=rf[:,x,channel]
            cutoff=5 if channel==0 else 18
            peaks=np.flatnonzero(bank[:,x] & (sig>cutoff)&
                       (sig>=np.roll(sig,1))&(sig>np.roll(sig,-1)))
            for y in peaks:
                if channel==0 and rf[y,x,1]>21:continue
                if y<5 or y>len(sig)-6:continue
                m=19
                lo,hi=max(0,y-m-4),min(len(sig),y+m+5)
                tpl=rf[y-4:y+5,x-3:x+4,channel].copy()
                strip=sf[lo:hi,x-3:x+4,channel].copy()
                if tpl.std()<2.2:continue
                scores=cv2.matchTemplate(strip,tpl,cv2.TM_CCOEFF_NORMED).ravel()
                cand=np.arange(lo+4,hi-4)
                good=valid[cand,x] & (sf[cand,x,channel]>(4 if channel==0 else 15))
                scores=np.where(good,scores,-1)-.003*abs(cand-y)
                j=scores.argmax()
                if scores[j]>.65:
                    points.append((x,y,cand[j]-y,scores[j],channel))
    return points


def register(ref,src,valid,banks,lat):
    sets=[correspondences(ref,src,valid,m,lat) for m in banks]
    if any(len(s)<4 for s in sets):return None
    X=[];Y=[];weights=[]
    for group in sets:
        pts=np.asarray(group)
        weight=pts[:,3]**3*(1+3*pts[:,4])
        weights.extend(weight/weight.sum())
        X.extend(np.stack((np.ones(len(pts)),(pts[:,0]-125)/50,(pts[:,1]-55)/50),axis=1))
        Y.extend(pts[:,2])
    X=np.array(X);Y=np.array(Y);weights=np.array(weights)
    # Deterministic three-point fits handle arrows and transverse hatch marks
    # that are ambiguous in one bank. Require support from both banks.
    rng=np.random.default_rng(841)
    ids=rng.choice(len(Y),(160,3),replace=True,p=weights/weights.sum())
    good=abs(np.linalg.det(X[ids]))>.025
    if not good.any():return None
    models=np.linalg.solve(X[ids[good]],Y[ids[good],None].reshape(-1,3,1))[:,:,0]
    models=models[(abs(models[:,1])<22)&(abs(models[:,2])<20)&(abs(models[:,0])<22)]
    if not len(models):return None
    err=abs(X@models.T-Y[:,None])
    quality=np.maximum(0,1-(err/3.0)**2)
    split=len(sets[0])
    per=np.array([weights[:split]@quality[:split],weights[split:]@quality[split:]])
    pick=np.argmax(per.min(axis=0)+.25*per.sum(axis=0))
    if per[:,pick].min()<.22:return None
    good=err[:,pick]<3.
    w=weights[good]**.5
    model=np.linalg.lstsq(X[good]*w[:,None],Y[good]*w,rcond=None)[0]
    return model,per[:,pick].min()


def bank_line(xs,ys):
    xs=np.asarray(xs);ys=np.asarray(ys)
    if len(xs)<6 or np.ptp(xs)<6:return None
    # Keep the longitudinal ridge when transverse hatch marks enter the window.
    dx=xs[:,None]-xs
    dx=np.where(abs(dx)>4,dx,np.nan)
    slope=(ys[:,None]-ys)/dx
    slopes=slope[np.isfinite(slope)]
    if not len(slopes):return None
    m=np.median(slopes);b=np.median(ys-m*xs)
    good=abs(ys-m*xs-b)<2.2
    if good.sum()<5:return None
    return np.polyfit(xs[good],ys[good],1),xs[good]


def straighten_upper(im,ref,vis,dist,lat,st):
    original=feature(ref);xx=np.arange(lat.shape[1])
    yy,gridx=np.indices(lat.shape,dtype="f")
    for channel,lower,upper,threshold in ((1,-1.3,1.15,17),(0,-5.5,-2.8,4.2)):
        near=(lat>lower)&(lat<upper)&(st>18)&(yy+100>118)
        # Only current-camera observations define the ends of the new segment.
        ends=[];samples=[]
        for bank,quantile in zip(vis,(80,20)):
            mask=near&bank&(dist>2)&(dist<24)
            strength=np.where(mask,original[:,:,channel],-100)
            peaks=strength.argmax(axis=0);score=strength[peaks,xx]
            use=score>threshold
            if channel==0:use &= original[peaks,xx,1]<21
            fit=bank_line(xx[use],peaks[use])
            if fit is None:break
            poly,col=fit
            xend=np.percentile(col,quantile)
            ends.append((xend,np.polyval(poly,xend)))
            samples.append((poly,col))
        if len(ends)!=2 or ends[1][0]-ends[0][0]<12:continue
        (x0,y0),(x1,y1)=ends
        target=y0+(y1-y0)*(xx-x0)/(x1-x0)
        value=feature(im)[:,:,channel]
        window=(abs(yy-target[None,:])<9)&near
        strength=np.where(window,value,-100)
        peaks=strength.argmax(axis=0)
        ii=np.clip(peaks[:,None]+np.arange(-2,3),0,len(yy)-1)
        weights=np.maximum(0,value[ii,xx[:,None]]-.45*value[peaks,xx,None])
        center=np.sum(ii*weights,axis=1)/np.maximum(.001,weights.sum(axis=1))
        good=(strength[peaks,xx]>threshold)&(xx>=x0-15)&(xx<=x1+15)
        if good.sum()<5:continue
        drift=np.interp(xx,xx[good],center[good]-target[good])
        drift=gaussian_filter1d(median_filter(drift,5),1.4)
        weight=smooth((xx-x0+16)/16)*smooth((x1+16-xx)/16)
        weight=weight[None,:]*smooth((10-abs(yy-target[None,:]))/5)
        im=cv2.remap(im,gridx,(yy+weight*drift[None,:]).astype("f"),cv2.INTER_LINEAR)
        # Only two continuously observed boundaries qualify for interpolation:
        # the far-side yellow stripe and the neighbouring solid white boundary.
        # Keep dashed/diagonal marks and arrows as photographed in the keyframe.
        slope=(y1-y0)/(x1-x0)
        if not -1.5<slope<-.10 or any(abs(poly[0]-slope)>.48 for poly,col in samples):
            continue
        profiles=[]
        off=np.arange(-7,8,dtype="f")
        for poly,col in samples:
            my=np.polyval(poly,col)[:,None]+off[None,:]
            mx=np.broadcast_to(col[:,None],my.shape)
            obs=cv2.remap(ref,mx.astype("f"),my.astype("f"),cv2.INTER_LINEAR)
            section=np.median(obs,axis=0)
            background=np.linspace(section[:3].mean(axis=0),section[-3:].mean(axis=0),len(off))
            profiles.append(section-background)
        t=np.clip((xx-x0)/(x1-x0),0,1)
        pred=(1-t[:,None,None])*profiles[0]+t[:,None,None]*profiles[1]
        # Reuse existing paint when aligned; transfer measured paint contrast
        # where the previous photograph lacks its centre. Keep the base asphalt.
        lane=feature(im)[:,:,channel]
        centerrows=np.clip(np.rint(target).astype(int),1,im.shape[0]-2)
        level=np.max(lane[centerrows[:,None]+[-1,0,1],xx[:,None]],axis=1)
        reference_level=np.array([np.max((pr[:,1]+pr[:,2])*.5-pr[:,0]) if channel==1 else np.max(pr.mean(axis=1)) for pr in profiles])
        if reference_level.min()<(11 if channel==1 else 5):continue
        if channel==1:level=level-9
        quality=(1-t)*reference_level[0]+t*reference_level[1]
        missing=smooth((.92*quality-level)/np.maximum(.5*quality,1))
        disp=(yy-target[None,:]).clip(-7,7)
        j=np.floor(disp+7).astype(int).clip(0,13);frac=(disp+7-j)[:,:,None]
        boost=pred[xx[None,:],j]*(1-frac)+pred[xx[None,:],j+1]*frac
        active=(weight*missing[None,:]*smooth((6-abs(yy-target[None,:]))/2)*
                smooth((4-dist)/3)*near)
        im=np.clip(im.astype("f")+active[:,:,None]*np.maximum(boost,-3),0,255).astype("uint8")
    return im


@lru_cache(maxsize=1)
def early_sources():
    return history_inputs()


def upper_patch(seq,base,p,ground,protected,previous_key=None):
    if seq<420:return None
    ref=base[REG];p=p[REG];g=ground[REG]
    pos,rot=POSES[seq]
    world=p[:,:,:2]@rot.T+pos
    st,lat=(world@AX.T).transpose(2,0,1)
    vis=[]
    for cam,m in (("left_pillar",PILLAR_MODEL),("front",FRONT)):
        uv,z=project(m,p);vis.append((z>0)&np.all((uv>=0)&(uv<=[639,415]),axis=2))
    hole=~(vis[0]|vis[1]);dist=cv2.distanceTransform((~hole).astype("uint8"),cv2.DIST_L2,5)
    area=g&(st>17)&(lat> -13)&(lat<1.65)
    banks=[m&(dist>3)&(dist<25)&area for m in vis]
    if not (hole&area).any() or any(m.sum()<100 for m in banks):return None
    yy,xx=np.indices(g.shape,dtype="f")
    best=None
    poses,sources=early_sources()
    options=[("front",key) for key in range(max(192,(seq-138+5)//6*6),seq,6)]
    for cam,key in options:
        # Use historical front road texture when it covers both banks.
        past,r=poses[key]
        model=FRONT if cam=="front" else PILLAR_MODEL
        uv,z=project(model,np.dstack(((world-past)@r,p[:,:,2])))
        ok=(z>0)&np.all((uv>[2,2])&(uv<[637,413]),axis=2)
        u,v=uv.transpose(2,0,1)
        ok &= ~extra_objects(cam,key,u,v)
        region=hole&area
        cover=ok[region].mean()
        if cover<.28:continue
        shot=photo(cam,key) if key>=372 else sources[cam,key]
        src=sample_source(shot,uv)
        fit=register(ref,src,ok,banks,lat)
        if fit is None:continue
        model,quality=fit
        # Favour a recent, fully covered photograph over a blurry distant one.
        my=yy+model[0]+model[1]*(xx-125)/50+model[2]*(yy-55)/50
        available=cv2.remap(ok.astype("f"),xx,my.astype("f"),cv2.INTER_LINEAR)>.999
        coverage=available[region].mean()
        score=quality-3*(1-coverage)-.0014*(seq-key)+.075*((cam,key)==previous_key)-.05*(cam=="left_pillar")
        if best is None or score>best[0]:
            best=score,(cam,key),src,ok,model
    if best is None:
        restored=straighten_upper(ref.copy(),ref,vis,dist,lat,st)
        mask=np.zeros((H,W),bool)
        mask[REG]=np.any(restored!=ref,axis=2) & area & (dist<3)
        mask[protected]=False
        if not mask.any():return None
        out=base.copy();out[REG][mask[REG]]=restored[mask[REG]]
        return out,mask,None
    _,key,src,ok,model=best
    my=(yy+model[0]+model[1]*(xx-125)/50+model[2]*(yy-55)/50).astype("f")
    rgb=cv2.remap(src,xx,my,cv2.INTER_LINEAR)
    available=cv2.remap(ok.astype("f"),xx,my,cv2.INTER_LINEAR)>.999
    # Interpolate only within the observed road-marking area. Keep vehicles,
    # the skyline, and the nearer median stripe in the existing chase image.
    alpha=smooth((lat+12)/2)*smooth((1.5-lat)/.65)*smooth((st-17)/1.5)
    alpha*=smooth((yy+100-117)/12)*smooth((3.5-dist)/3.5)*available*g
    alpha*=~protected[REG]
    # Colour-match low frequencies on the two banks, using asphalt only.
    common=available & area & (dist>1)&(dist<12)&(feature(rgb)[:,:,0]<4)&(chroma(rgb)<18)
    gains=[]
    for m in vis:
        use=common&m
        gains.append(np.median(ref[use].astype("f")-rgb[use],axis=0).clip(-25,25) if use.sum()>10 else np.zeros(3))
    dl=cv2.distanceTransform((~vis[0]).astype("uint8"),cv2.DIST_L2,5)
    dr=cv2.distanceTransform((~vis[1]).astype("uint8"),cv2.DIST_L2,5)
    mix=(dl/np.maximum(dl+dr,1))[:,:,None]
    rgb=np.clip(rgb+(1-mix)*gains[0]+mix*gains[1],0,255)
    alpha*=smooth(cv2.distanceTransform(available.astype("uint8"),cv2.DIST_L2,3)/5)
    raw=np.rint(ref*(1-alpha[:,:,None])+rgb*alpha[:,:,None]).astype("uint8")
    out=base.copy();out[REG]=straighten_upper(raw,ref,vis,dist,lat,st)
    mask=np.zeros((H,W),bool);mask[REG]=np.any(out[REG]!=ref,axis=2)
    out[protected]=base[protected];mask[protected]=False
    return out,mask,key


def run():
    cv2.setNumThreads(2)
    p,g=screen_surface()
    body=footprint_mask(outlines()[1])>0
    protected=cv2.dilate(body.astype("uint8"),np.ones((7,7),np.uint8))>0
    args=[FFMPEG,"-v","error"]
    dec=args+["-i",str(PREVIOUS),"-f","rawvideo","-pix_fmt","yuv420p","-"]
    enc=args+["-y","-f","rawvideo","-pix_fmt","yuv420p","-s","640x360","-r","18","-i","-","-an","-c:v","libx264","-qp","0","-preset","veryfast","-movflags","+faststart",str(OUTPUT)]
    updated=[];targets={}
    with subprocess.Popen(dec,stdout=subprocess.PIPE) as reader, subprocess.Popen(enc,stdin=subprocess.PIPE) as writer:
        try:
            for seq in SEQS:
                raw=reader.stdout.read(W*H*3//2)
                yuv=np.frombuffer(raw,np.uint8).reshape(H*3//2,W)
                base=cv2.cvtColor(yuv,cv2.COLOR_YUV2BGR_I420)
                pos,r=POSES[seq];lat=((p[:,:,:2]@r.T+pos)@AX.T)[:,:,1]
                frame,mask,line=straighten(base,lat,protected,seq)
                if line is not None:targets[int(seq)]=(lat,line)
                upper=upper_patch(int(seq),frame,p,g,protected,updated[-1][1] if updated else None)
                if upper is not None:
                    frame,change,key=upper;mask|=change;updated.append((seq,key))
                if not mask.any():
                    writer.stdin.write(raw);continue
                chrom=mask.reshape(H//2,2,W//2,2).any(axis=(1,3))
                for old,new,sel in zip(planes(yuv),planes(cv2.cvtColor(frame,cv2.COLOR_BGR2YUV_I420)),(mask,chrom,chrom)):
                    old[sel]=new[sel];writer.stdin.write(old.tobytes())
        finally:
            writer.stdin.close();reader.stdout.close()
        if writer.wait() or reader.wait():raise RuntimeError("encoding failed")
    caps=[cv2.VideoCapture(str(path)) for path in (PREVIOUS,OUTPUT)]
    errors=[[],[]]
    for seq in SEQS:
        items=[c.read() for c in caps]
        assert all(ok for ok,_ in items)
        a,b=[im for _,im in items];assert np.array_equal(a[body],b[body])
        if seq in targets and seq>492:
            lat,line=targets[seq]
            traces=[stripe_trace(im,lat,protected) for im in (a,b)]
            valid=traces[0][1]&traces[1][1]&(np.arange(H)>160)&(np.arange(H)<282)
            for e,(center,_) in zip(errors,traces):e.extend(abs(center[valid]-line[valid]))
        if seq==550:
            panels=[]
            for title,im in zip(("수정 전","수정 후"),(a,b)):
                header=label_canvas(390,35,[(10,3,title,19,(235,237,232))])
                crop=cv2.resize(im[92:286,97:292],(390,388),interpolation=cv2.INTER_NEAREST)
                panels.append(np.vstack((header,crop)))
            assert cv2.imwrite(str(DST/"straight_paint_comparison.png"),np.hstack(panels))
    assert all(not c.read()[0] and c.get(5)==18 for c in caps)
    print("upper corrected",len(updated),"last sources",updated[-5:],"straightened",len(targets),
          "median/p90 pixel residual before/after",[np.percentile(e,[50,90]).tolist() for e in errors])


if __name__=="__main__":
    run()
