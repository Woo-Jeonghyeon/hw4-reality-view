"""Audit recorded exposures skipped by the 30 fps UI. This never resamples the tracker."""
from hw4_detection_audit import *
def main():
    existing=set(timeline())
    start=min(existing)
    readers=camera_readers()
    extra=sorted(set(range(start,start+36*20))-existing)
    assert len(extra)==120
    print('extra',len(extra),'gap',605 in extra,flush=True)
    missing=[(c,s) for s in extra for c in CAMS if s not in readers[c].mapping]
    print('unavailable',missing[:12],len(missing),flush=True)
    raw={}
    try:
        for k,s in enumerate(extra):
            raw[s]={c:readers[c].read(s) for c in CAMS if s in readers[c].mapping}
            if s==605:np.savez_compressed(D/'source605.npz',**raw[s])
            if k%40==0:print('input',s,flush=True)
    finally:
        for r in readers.values():r.cap.release()
    for tag in 'nsm':
        net=session(tag,1)
        output={}
        for s,images in raw.items():
            output[s]={c:detect(net,img) for c,img in images.items()}
        with gzip.open(D/(tag+'_extra.json.gz'),'wt') as fp:
            json.dump(output,fp,separators=(',',':'))
        print(tag,sum(len(d) for a in output.values() for d in a.values()),'boxes',sum(len(z) for z in output.values()),'frames',flush=True)
        del net
def merge():
    """Check that no exposure was skipped in any camera or evaluated twice."""
    from hw4_detection_score import csv_out
    tags='nsm'
    all_runs={}
    seq=timeline()
    for tag in tags:
        current=dict(zip(seq,detections(tag)))
        with gzip.open(D/(tag+'_extra.json.gz'),'rt') as fp:
            supplement={int(k):v for k,v in json.load(fp).items()}
        assert not set(current)&set(supplement)
        current.update(supplement)
        assert set(current)==set(range(seq[0],seq[0]+720))
        assert all(set(row)==set(CAMS) for row in current.values())
        all_runs[tag]=current
    rows=[dict(seq=s,viewer_frame=seq.index(s) if s in seq else '',camera=cam,
               **{tag:len(all_runs[tag][s][cam]) for tag in tags})
          for s in sorted(all_runs['n']) for cam in CAMS]
    csv_out(D/'frame_counts_36hz.csv',rows)
    totals={tag:sum(r[tag] for r in rows) for tag in tags}
    print('36Hz',len(rows),totals)
    (D/'all_observations.json').write_text(json.dumps(totals))

if __name__=='__main__':
    cv2.setNumThreads(2)
    if "--merge-only" not in sys.argv:main()
    merge()
