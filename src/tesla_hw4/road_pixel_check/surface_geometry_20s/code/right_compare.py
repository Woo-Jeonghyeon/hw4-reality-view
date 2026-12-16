"""Paired comparison of WebGL output. Keep detection rate and precision separate."""
from right_eval import *
from lane_sources import elevation
from render_review import EYE
from pathlib import Path


def pct(x):return round(float(100*np.mean(x)),3) if len(x) else None


def matched_jumps(before,after):
    assert np.allclose(before[:,:5],after[:,:5])
    ok=(before[:,5]>=10)&(after[:,5]>=10)
    a,b=before[ok],after[ok]
    order=np.lexsort((a[:,0],a[:,1]))
    a,b=a[order],b[order]
    p=(np.diff(a[:,0])==1)&(np.diff(a[:,1])==0)
    def motion(u):
        d=abs(np.diff(u[:,6]))[p]
        return dict(n=int(p.sum()),jumps=int((d>.10).sum()),jump_pct=pct(d>.10),
                    median_cm=round(float(100*np.median(abs(u[:,6]))),2),
                    p90_cm=round(float(100*np.percentile(abs(u[:,6]),90)),2),
                    jitter_p95_cm=round(float(100*np.percentile(d,95)),2))
    return [motion(a),motion(b)]


def series(before,after):
    result={}
    for i,kind in enumerate(NAMES):
        mask=before[:,2]==i
        a,b=before[mask],after[mask]
        result[kind]=matched_jumps(a,b)
        for tag,msk in [('at_577',a[:,0]==173),('close',a[:,4]<=4.),('approach',a[:,4]>4.)]:
            result[kind+'_'+tag]=[stats(a[msk]),stats(b[msk])]
        for key,rows in [('old',a),('new',b)]:
            yes=(rows[:,5]>=10)&(abs(rows[:,6])<=.15)
            totals=np.bincount(rows[:,0].astype(int),minlength=600)
            hits=np.bincount(rows[yes,0].astype(int),minlength=600)
            result[kind+'_'+key+'_per_frame']=np.divide(hits,totals,out=np.full(600,-1.),where=totals>0)
        x=result.pop(kind+'_old_per_frame');y=result.pop(kind+'_new_per_frame')
        allowed=(x>=0)&(y>=0)
        result[kind+'_changes']=dict(better=int((y[allowed]>x[allowed]).sum()),equal=int((y[allowed]==x[allowed]).sum()),
          worse=int((y[allowed]<x[allowed]).sum()),frame_average_pct=[pct(x[allowed]),pct(y[allowed])])
    return result


def common(name='rightRoad'):
    base=np.load(RDIR/'laneFusion_scores.npz')['paint']
    b=np.load(RDIR/(name+'_scores.npz'))['paint']
    r=series(base,b)
    print(name,[(key,r[key],r[key+'_changes']) for key in NAMES],flush=True)
    (RDIR/(name+'_paired.json')).write_text(json.dumps(r,indent=2))
    return r


def height_check(name='rightRoad'):
    # Report the same references in a lifted 3D frame as a sensitivity check.
    # The principal metric compares the XY footprint used by both atlas passes.
    a=refs()['ref'].copy();z=np.zeros(len(a))
    for j in np.unique(a[:,0]).astype(int):
        keep=a[:,0]==j
        z[keep]=elevation(j,a[keep,2:])
    both=[]
    for mode in ['laneFusion',name]:
        rows=[]
        for k in range(len(SEQ)):
            ids,q=pick(k,a,2)
            if not len(ids):continue
            camera_z=z[ids]
            xy=EYE[:2]+(q-EYE[:2])*(EYE[2]/(EYE[2]-camera_z))[:,None]
            im=cv2.imread(str(STUDY/mode/f'{k:03}.png'))
            ok,peak,pos=cross_sections(im,xy)
            rows.append(np.c_[np.full(len(ids),k),ids,a[ids,1],xy,peak,pos][ok])
        p=np.vstack(rows)
        both.append({kind:stats(p[p[:,2]==i]) for i,kind in enumerate(NAMES)})
    print('Height sensitivity',[[a[what]['hit_pct'] for what in NAMES] for a in both])
    (RDIR/(name+'_zcheck.json')).write_text(json.dumps(both,indent=2))


if __name__=='__main__':
    common(*sys.argv[1:])
    height_check(*sys.argv[1:])
