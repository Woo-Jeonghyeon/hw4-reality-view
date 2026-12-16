"""Camera-referenced temporal stability on shared points, including missed marks."""
from right_eval import *
from render_review import lookup


def temporal_frame(k,a,b,data):
    # One withheld physical observation per pair of adjacent output frames.
    j=np.clip(round((k-1)/3)*3+1,1,len(SEQ)-2)
    elements=[]
    d=data['tex']
    for shift in [-9,0,9]:
        # Only actual samples, never shifted on the ground: select another
        # exposure to include their approach and departure.
        near=j+shift
        if near<1 or near>len(SEQ)-2:continue
        lo,hi=np.searchsorted(d[:,0],[near,near+1])
        pts=d[lo:hi,1:3]
        q0=local_from_world(k-1,pts)
        q1=local_from_world(k,pts)
        uv0,g0=sample_uv(q0)
        uv1,g1=sample_uv(q1)
        ok=g0&g1&(q1[:,0]>3.35)&(q1[:,0]<9.15)&(q1[:,1]>-4.)&(q1[:,1]<9.)
        if not ok.any():continue
        p=lookup(a,uv0[ok]).astype('f')
        t=lookup(b,uv1[ok]).astype('f')
        delta=np.abs(t-p).mean(1)
        l=q1[ok]
        elements.append(np.c_[np.full(len(l),k),l,delta,p.mean(1),t.mean(1)])
    return np.vstack(elements) if elements else np.empty((0,6))


def measure(name,transform=None):
    data=refs()
    series=[]
    for k in range(len(SEQ)):
        im=cv2.imread(str(STUDY/(name if transform is None else 'laneFusion')/f'{k:03}.png'))
        if transform is not None:im=transform(im,k)
        if k:series.append(temporal_frame(k,last,im,data))
        last=im
    a=np.vstack(series)
    def summary(q):
        return dict(n=len(q),mad=round(float(q[:,3].mean()),3),p95=round(float(np.percentile(q[:,3],95)),2),
                    p99=round(float(np.percentile(q[:,3],99)),2),jump20_pct=round(float((q[:,3]>20.).mean()*100),3))
    out=dict(all=summary(a),near=summary(a[a[:,2]<4.]),approach=summary(a[a[:,2]>=4.]))
    print(name,out,flush=True)
    (RDIR/(name+'_temporal.json')).write_text(json.dumps(out,indent=2))
    return out


if __name__=='__main__':
    for name in sys.argv[1:]:measure(name)
