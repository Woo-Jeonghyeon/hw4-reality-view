"""Fit a right-pillar road projection from matched paint corners in reserved source frames."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from refit_hw4_public import ground
import check_hw4_road_pixels as diag

TRAIN=((372,400),(372,408),(372,412),(376,402),(376,408),(382,412))
RIGHT=diag.CAMS[1]

def to_world(points):
    x,y=np.asarray(points).T
    return diag.road_xy(diag.LATERAL[0]+diag.PIX*x,diag.NORMAL[0]-diag.PIX*y)@diag.AX

def source_uv(m,s,world):
    pos,rot=diag.POSES[s]
    xy=(world-pos)@rot
    return diag.project(m,np.c_[xy,np.zeros(len(xy))])[0]

def pairs(a_s,b_s):
    a,va=diag.patch("front",a_s);b,vb=diag.patch(RIGHT,b_s)
    a=diag.enhanced(a,va);b=diag.enhanced(b,vb)
    common=cv2.erode((va&vb).astype('uint8'),np.ones((27,27),np.uint8))
    common&=np.uint8((diag.LAT>5)&(diag.LAT<14)&(diag.NORM>.0-diag.true_width-.35)&(diag.NORM<.45))
    src=cv2.goodFeaturesToTrack(a,120,.012,6,mask=common,blockSize=7)
    if src is None:return None
    lk=dict(winSize=(35,35),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,35,.02))
    # Seed below half a stripe period to avoid matching the next identical bar.
    initial=src.copy();initial[:,:,0]+=.31/diag.PIX
    dst,ok,_=cv2.calcOpticalFlowPyrLK(a,b,src,initial,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**lk)
    back,valid,_=cv2.calcOpticalFlowPyrLK(b,a,dst,src.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**lk)
    src,dst,back=src[:,0],dst[:,0],back[:,0]
    err=dst-src;rounded=np.rint(dst).astype(int)
    sel=ok.ravel().astype(bool)&valid.ravel().astype(bool)&(np.linalg.norm(back-src,axis=1)<1.8)
    sel&=(abs(err[:,0]*diag.PIX-.31)<.72)&(abs(err[:,1]*diag.PIX)<1.4)
    sel&=cv2.erode(vb.astype('uint8'),np.ones((19,19),np.uint8))[rounded[:,1].clip(0,len(b)-1),rounded[:,0].clip(0,b.shape[1]-1)]>0
    src,dst=src[sel],dst[sel]
    if len(src)<5:return None
    matrix,inlier=cv2.estimateAffine2D(dst,src,method=cv2.RANSAC,ransacReprojThreshold=4.2)
    if matrix is None:return None
    use=inlier.ravel().astype(bool)
    if use.sum()<5:return None
    # Reject fits supported by just one bar or one transverse edge.
    if np.ptp(src[use,0])<65 or np.ptp(src[use,1])<24:return None
    return to_world(src[use]),source_uv(diag.MODELS[RIGHT],b_s,to_world(dst[use]))

def fit():
    orig=diag.MODELS[RIGHT].copy()
    batches=[]
    for f,r in TRAIN:
        p=pairs(f,r)
        if p is not None:batches.append((r,*p))
        print("correspondences",f,r,0 if p is None else len(p[0]),flush=True)
    if len(batches)<2:raise ValueError("insufficient camera observations")
    from road_paint_bars import correspondences
    bars=[]
    for fs,rs in TRAIN:
        samples=correspondences(fs,rs)
        if samples:
            _,norm,lat,target,slope,_,_=np.array(samples).T
            uv=source_uv(orig,rs,diag.road_xy(lat,norm)@diag.AX)
            bars.append((rs,uv,norm,target,slope))
    borders=[]
    for fs,rs in TRAIN:
        row=diag.pair_stats(fs,rs)
        if not row:continue
        lat=np.array([r["lateral_m"] for r in row]);observed=np.array([r["pillar_normal_m"] for r in row])
        uv=source_uv(orig,rs,diag.road_xy(lat,observed)@diag.AX)
        front=np.array([r["front_normal_m"] for r in row])
        # Linearize locally along the measured front border, in road meters.
        deriv=np.zeros(len(row))
        for k,r in enumerate(row):
            ids=[j for j,x in enumerate(row) if x["edge"]==r["edge"] and abs(lat[j]-lat[k])<2.1]
            if len(ids)>1:deriv[k]=np.polyfit(lat[ids]-lat[k],front[ids],1)[0]
        borders.append((rs,uv,lat,front,deriv))
    idx=list(range(8));sigma=np.array([40,2.5,2,2,.12,.10,.32,.32])
    def params(v):
        m=orig.copy();m[idx]+=v*sigma
        return m
    def residual(v):
        errs=[]
        for s,world,uv in batches:
            pos,rot=diag.POSES[s]
            delta=((ground(params(v),uv)@rot.T+pos-world)@diag.AX.T)@diag.LATERAL_AXIS
            errs.extend(delta/.50)
        for rs,uv,lat,front,deriv in borders:
            pos,rot=diag.POSES[rs]
            road=((ground(params(v),uv)@rot.T+pos)@diag.AX.T)-diag.ORIGIN
            lateral=road@diag.LATERAL_AXIS; normal=road@diag.NORMAL_AXIS
            errs.extend((normal-front-deriv*(lateral-lat))/.12)
        for rs,uv,norm,target,slope in bars:
            pos,rot=diag.POSES[rs]
            road=((ground(params(v),uv)@rot.T+pos)@diag.AX.T)-diag.ORIGIN
            errs.extend((road@diag.LATERAL_AXIS-target-slope*(road@diag.NORMAL_AXIS-norm))/.13)
        return np.r_[errs,1.7*v]
    v=least_squares(residual,np.zeros(len(idx)),bounds=(-2.5,2.5),loss='soft_l1',f_scale=1.5).x
    return params(v),[(r,len(points)) for r,points,_ in batches]

def check_edges(model,stats):
    """Use the exact same held-out right image points before and after the fit."""
    prior=diag.MODELS[RIGHT];all_rows=[]
    for pair in stats.values():
        s=pair['right_seq'];fs=pair['front_seq'];pos,rot=diag.POSES[s]
        a,va=diag.patch('front',fs)
        edges=diag.observed_edges(a,va,'front',fs)
        for r in pair["rows"]:
            old=diag.road_xy(np.asarray(r["lateral_m"]),np.asarray(r["pillar_normal_m"]))
            uv=source_uv(prior,s,(old@diag.AX)[None])
            new=(ground(model,uv)@rot.T+pos)@diag.AX.T-diag.ORIGIN
            lat=(new@diag.LATERAL_AXIS).item();norm=(new@diag.NORMAL_AXIS).item()
            edge=edges[0 if r["edge"]=="far" else 1]
            # Interpolate only between nearby visible front edge pixels.
            valid=np.flatnonzero(np.isfinite(edge)&(abs(diag.LATERAL-lat)<.3))
            if len(valid)<2 or lat<diag.LATERAL[valid[0]] or lat>diag.LATERAL[valid[-1]]:continue
            clean=np.abs(edge[valid]-np.median(edge[valid]))<.22
            if clean.sum()<2:continue
            valid=valid[clean]
            if lat<diag.LATERAL[valid[0]] or lat>diag.LATERAL[valid[-1]]:continue
            ref=float(np.interp(lat,diag.LATERAL[valid],edge[valid]))
            all_rows.append(dict(front=fs,right=s,edge=r["edge"],before_m=r["gap_m"],after_m=abs(norm-ref)))
    return all_rows


def check_bars(model):
    from road_paint_bars import correspondences
    rows=[]
    for f,s in diag.PAIRS:
        for bar,n,lat,target,slope,lo,hi in correspondences(f,s):
            old=diag.road_xy(np.asarray(lat),np.asarray(n))
            uv=source_uv(diag.MODELS[RIGHT],s,(old@diag.AX)[None])
            pos,rot=diag.POSES[s];new=(ground(model,uv)@rot.T+pos)@diag.AX.T-diag.ORIGIN
            l2=(new@diag.LATERAL_AXIS).item();n2=(new@diag.NORMAL_AXIS).item()
            if lo<=n2<=hi:
                rows.append(dict(front=f,right=s,bar=int(bar),before_m=abs(lat-target),
                                 after_m=abs(l2-target-slope*(n2-n))))
    return rows

def main():
    import json
    cv2.setNumThreads(2)
    stats=diag.summary_rows()
    prior_coverage=diag.simultaneous_coverage()
    f,r=374,404
    front,vf=diag.patch('front',f)
    original,valid=diag.patch(RIGHT,r)
    before=diag.split_color(front,vf,original,valid,True)
    model,batches=fit()
    results=check_edges(model,stats)
    bar_results=check_bars(model)
    report={}
    for a,b in diag.PAIRS:
        data=[x for x in results if (x['front'],x['right'])==(a,b)]
        report[f'{a}/{b}']={'stations':len(data)}
        if not data:continue
        for k in ('before_m','after_m'):
            report[f'{a}/{b}'][k]=float(np.median([x[k] for x in data]))
    diag.MODELS[RIGHT]=model
    diag.patch.cache_clear()
    refined,vr=diag.patch(RIGHT,r)
    after=diag.split_color(front,vf,refined,vr,True)
    post_coverage=diag.simultaneous_coverage()
    take=slice(*np.searchsorted(diag.LATERAL,[5.5,13.8]))
    def panel(im):return cv2.resize(im[:,take],(580,380),interpolation=cv2.INTER_LINEAR)
    # The two anaglyphs have the same zoom and canvas coordinates.
    title=(241,244,242);muted=(188,200,202)
    head=diag.label_canvas(1160,66,[(15,4,'실제 횡단보도 픽셀의 정합',27,title),
            (16,40,'전방 374번과 오른쪽 필러 404번 · 0.83초 간격 · 모든 패널은 동일한 도로 좌표와 축척',16,muted)])
    row1=diag.label_canvas(1160,38,[(15,5,'전방 원본을 평면에 투영',18,title),(595,5,'오른쪽 필러 원본을 평면에 투영 · 보정 전',18,title)])
    row2=diag.label_canvas(1160,39,[(15,6,'기존 보정으로 겹친 결과',18,title),(595,6,'교차로 국소 보정 후',18,title)])
    foot=diag.label_canvas(1160,47,[(15,10,'분홍 = 전방    초록 = 오른쪽 필러    흰색 = 두 영상의 밝은 페인트가 겹침    어두운 영역 = 공동 관측 없음',16,muted)])
    out=np.vstack((head,row1,np.hstack((panel(front),panel(original))),row2,np.hstack((panel(before),panel(after))),foot))
    cv2.imwrite(str(diag.DST/'crosswalk_pixel_before_after.png'),out)
    all_stats=dict(prior_simultaneous=prior_coverage,local_refit_simultaneous=post_coverage,
        matched_corners_per_training_pair=batches,local_right_model=model.tolist(),
        evaluated_pairs=report,raw_checks=results,bar_center_checks=bar_results,
        notes="Distances are perpendicular to the long paint borders in the estimated road plane. Same physical crossing, separate check frames. No external ground truth.")
    (diag.DST/'measurements.json').write_text(json.dumps(all_stats,indent=2))
    print(report,post_coverage,flush=True)
    diag.render_video()
if __name__=="__main__":main()
