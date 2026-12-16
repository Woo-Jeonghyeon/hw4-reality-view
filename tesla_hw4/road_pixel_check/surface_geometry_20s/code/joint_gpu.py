"""Metric cross sections on actual 640x360 WebGL captures, fixed per observation.

The held-out pillar pixels are back-projected using an independent height
hypothesis for BOTH panels. This is sensitivity analysis, not laser measurements.
Registered witnesses use the earlier, deliberately displaced photo-road mapping.
"""
from clip import SEQ,cv2,np,source_clock,intersect,to_ego
from joint_geometry import WORK
from right_eval import refs
from lane_sources import elevation
from lane_metrics import chase_uv
import json

SCAN=np.arange(-22,23)*.025
DIR=WORK/'frames'

def evidence():
    a=np.load(WORK/'curves.npz')
    groups={}
    with source_clock(True):
        for key in ('solid','curb'):
            raw=a[key+'_holdout']
            obs=raw[raw[:,1]==1]
            assert np.all(obs[:,0]%3==1)
            for h in (-.03,.0,.03):
                witnesses=[]
                for k in np.unique(obs[:,0]).astype(int):
                    ij=obs[obs[:,0]==k,2:4]
                    xyz=intersect(k,'right_pillar',ij,h)
                    local=to_ego(k,xyz)
                    ok=(local[:,1]>-1.3)&(local[:,1]<6.1)&(local[:,0]>3.)
                    witnesses.extend(np.c_[np.full(len(xyz),k),xyz][ok])
                groups[key+'_'+str(round(h*100))]=np.asarray(witnesses)
    registered=refs()['ref']
    assert np.all(registered[:,0]%3==1)
    for kind,name in enumerate(['dash_registered','solid_registered']):
        b=registered[registered[:,1]==kind]
        h=np.zeros(len(b))
        for k in np.unique(b[:,0]).astype(int):
            keep=b[:,0]==k
            h[keep]=elevation(k,b[keep,2:4])
        groups[name]=np.c_[b[:,0],b[:,2:4],h]
    return groups

def scores(rgb,kind):
    y=rgb.mean(2)
    if kind=='curb':
        # asphalt falling edge. Integrate a short distance on each side.
        d=np.zeros_like(y)
        for step in (2,3,4):
            d+=np.roll(y,step,1)-np.roll(y,-step,1)
        d/=3
        d[:,abs(SCAN)>.35]=0
    else:
        base=np.maximum(y[:,SCAN<-.38].mean(1),y[:,SCAN>.38].mean(1))
        d=y-base[:,None]
        d[(abs(SCAN)>.35)|(np.ptp(rgb,axis=2)>=44)|(y<=110)]=0.
    peak=d.max(1)
    pos=SCAN[d.argmax(1)]
    weight=np.maximum(d-np.maximum(peak*.4,5.)[:,None],0)*(abs(SCAN[None,:]-pos[:,None])<.20)
    offset=(weight*SCAN).sum(1)/np.maximum(weight.sum(1),1.e-6)
    return peak,offset

def rates(a):
    if not len(a):return {}
    visible=a[:,2]>=10
    err=abs(a[:,3])
    good=visible&(err<=.15)
    b=a[visible]
    b=b[np.lexsort((b[:,0],b[:,1]))]
    pairs=(np.diff(b[:,0])==1)&(np.diff(b[:,1])==0)
    jump=abs(np.diff(b[:,3]))[pairs]
    return dict(frames=len(np.unique(a[:,0])),witnesses=len(np.unique(a[:,1])),n=len(a),
        visible=int(visible.sum()),within15cm=int(good.sum()),hit_pct=round(100*float(good.mean()),2),
        median_cm=round(float(np.median(err[visible])*100),2) if len(b) else None,
        p90_cm=round(float(np.percentile(err[visible],90)*100),2) if len(b) else None,
        jumps10cm=int((jump>.10).sum()),pairs=len(jump),
        jump_pct=round(float((jump>.10).mean()*100),3) if len(jump) else None,
        median_contrast=round(float(np.median(a[:,2])),2))

def pair(k):
    im=cv2.imread(str(DIR/f'{k:03}.png'))
    if im is None or im.shape!=(360,1280,3):raise ValueError(f'Invalid GPU capture at {k}')
    return np.hsplit(im,2)

def scan(k,g,images,kind):
    ids=np.flatnonzero(abs(g[:,0]-k)<=26)
    if not len(ids):return
    q=to_ego(k,g[ids,1:4])
    chosen=(q[:,1]>=-4.7)&(q[:,1]<8.8)&(q[:,0]>2.65)
    q=q[chosen]
    xyz=q[:,None,:]+np.stack([SCAN,0*SCAN,0*SCAN],1)
    uv=chase_uv(xyz)
    ok=((uv[...,0]>1)&(uv[...,0]<638)&(uv[...,1]>1)&(uv[...,1]<358)).all(1)
    ids=ids[chosen][ok]
    if not len(ids):return
    cols=[np.full(len(ids),k),ids]
    for image in images:
        rgb=cv2.remap(image,uv[ok],None,cv2.INTER_LINEAR).astype('f')
        cols.extend(scores(rgb,kind))
    return np.column_stack(cols)

def measure():
    g=evidence()
    hits={n:[] for n in g}
    delta=[]
    for k in range(len(SEQ)):
        images=pair(k)
        d=cv2.absdiff(*images).max(2)>3
        delta.append(int(d.sum()))
        for name,points in g.items():
            row=scan(k,points,images,name.split('_')[0])
            if row is not None:hits[name].append(row)
    report=dict(frames=len(SEQ),changed_over_12_pixels=int((np.array(delta)>12).sum()),
        changed_p50=int(np.median(delta)),max_change=int(max(delta)),
        note='Two panels from the same WebGL render at every display tick. Repeated samples per held-out witness. Raw right pillar at fixed z in cm and legacy registered floor separately. Hit requires >=10/255 contrast and within 15 cm. Thresholds are visual proxies, not surveyed 3D accuracy.')
    for name,rows in hits.items():
        p=np.vstack(rows)
        before=p[:,:4];after=p[:,[0,1,4,5]]
        report[name]={'before':rates(before),'after':rates(after)}
        print(name,[(r['hit_pct'],r['median_cm'],r['jump_pct']) for r in report[name].values()],flush=True)
        same=(p[:,2]>=10)&(p[:,4]>=10)
        report[name]['common_visible']=[rates(t[same]) for t in (before,after)]
        report[name]['by_2s']=[[rates(t[(t[:,0]>=k)&(t[:,0]<k+60)]) for t in (before,after)] for k in range(0,len(SEQ),60)]
    (WORK/'joint_gpu.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__':measure()
