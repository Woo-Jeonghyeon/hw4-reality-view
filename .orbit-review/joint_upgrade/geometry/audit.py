"""Independent checks that every emitted splat has measured static training support."""
from general import *
from collections import Counter

def audit(tag):
    a=np.load(HERE/(tag+'.npy'))
    r=json.loads((HERE/(tag+'_report.json')).read_text())
    errors=np.array([reprojection_check(Track(**o['track'])) for o in r])
    out=dict(seeds=len(a),tracks=len(r),dark=sum(row['track']['sign']>0 for row in r),
             primary_counts=dict(Counter(row['track']['source'] for row in r)),
             median_leave_one_out_px=float(np.median(errors[:,0])),
             normalized_median=float(np.median(errors[:,1])),
             high_uncertainty=int(np.sum(errors[:,1]>.5)))
    assert a.dtype==np.float32 and a.shape[1]==13 and np.isfinite(a).all()
    assert np.all((a[:,9:13]>=0)&(a[:,9:13]<=1))
    assert (a[:,2]>.18).all()
    path=HERE/(tag+'_evidence.npz')
    if not path.exists():return out
    data=np.load(path)
    meta=data['metadata'];obs=data['observations'];index=obs[:,0].astype(int)
    assert np.min(np.bincount(index))>=2
    assert np.all(meta[:,2]>=2) and np.all(meta[:,4]>.05-1e-6)
    tally=np.zeros(len(a),int)
    times=np.zeros_like(tally)
    err_max=0
    for key in np.unique(obs[:,1]*10+obs[:,2]):
        k,c=divmod(int(key),10)
        cam=CAMS[c]
        assert SPLIT[k]['split']=='fit' and cam in SPLIT[k]['cameras']
        keep=(obs[:,1]==k)&(obs[:,2]==c)
        ii=index[keep]
        assert len(np.unique(ii))==len(ii)
        uv,z=proj(k,cam,a[ii,:3].astype(float))
        err_max=max(err_max,np.abs(uv-obs[keep,3:5]).max())
        assert np.max(abs(z-obs[keep,5]))<1e-4
        x,y=np.rint(uv).astype(int).T
        original=image(cam,k)[y,x]
        assert np.array_equal(original,obs[keep,6:10])
        assert STATIC[original[:,3]].all()
        tally[ii]+=1
    assert err_max<1e-4
    tm=np.unique(index*1000+obs[:,1].astype(int))
    times=np.bincount(tm//1000)
    assert np.min(times)>=2
    expected=np.stack([np.bincount(index,weights=col) for col in obs[:,6:9].T],1)
    expected/=255*tally[:,None]
    assert np.max(abs(a[:,9:12]-expected))<1e-5
    out.update(dict(observations=len(obs),mean_views_per_seed=float(tally.mean()),min_timestamps=int(times.min()),
                    min_primary_baseline_deg=float(np.rad2deg(meta[:,4].min())),both_cameras=int((meta[:,3]>0).sum()),
                    observed_by_camera={c:int((obs[:,2]==j).sum()) for j,c in enumerate(CAMS)},
                    angle_median_deg=float(np.rad2deg(np.median(meta[:,4]))),max_reproject_delta_px=float(err_max)))
    return out
if __name__=='__main__':
    for tag in sys.argv[1:] or ['seeds','seeds_v2']:
        result=audit(tag)
        (HERE/(tag+'_audit.json')).write_text(json.dumps(result,indent=2))
        print(tag,result)
