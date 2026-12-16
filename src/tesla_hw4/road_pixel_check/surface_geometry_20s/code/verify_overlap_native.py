"""Cross-check hand alignment on native road texture, using no front guide.
Find matching pillar/repeater patches twice (mutual NCC, independent uniqueness).
These are appearance-based checks, not surveyed landmarks or corrections.
"""
import os
os.environ['OPENCV_FFMPEG_THREADS']='2'
from pillar_manual_alignment import *
from compare_projection_cuts import bounds
from time import perf_counter
from functools import lru_cache
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

WORK=D/'native_pairs'
WORK.mkdir(exist_ok=True)
RR='right_repeater'
PPM=120
CELL=.32
# y positive forward. Keep the two road planes in ego orientation.
X0,Y0,W,H=-7.7,2.35,int(7.1*PPM),int(6.6*PPM)
def to_xy(q,cam):
    x0=X0 if cam in (LP,LR) else -X0-W/PPM
    return np.asarray(q)*[1/PPM,-1/PPM]+[x0,Y0]

@lru_cache(maxsize=8)
def grid(cam,w,h):
    pix=np.stack(np.meshgrid(np.arange(W),np.arange(H)),-1)
    q=to_xy(pix,cam)
    uv,z=project(MODELS[cam],np.dstack([q,np.zeros((H,W))]))
    u,v=uv.transpose(2,0,1)
    valid=(z>.4)&(u>8)&(u<631)&(v>205)&(v<407)
    if cam==LR:valid&=u>42
    if cam==RR:valid&=u<597
    return ((uv+.5)*[w/640,h/416]-.5).astype('f'),valid,uv.astype('f')

def prep(cam,raw,k):
    h,w=raw.shape[:2]
    m,mask,sensor=grid(cam,w,h)
    rgb=cv2.remap(raw,m,None,cv2.INTER_LINEAR)
    if k is not None and cam in (LP,RP):
        label=labels(k,cam)
        road=cv2.remap((label==6).astype('u1'),sensor,None,cv2.INTER_NEAREST)
        mask=mask&(road>0)
    gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    signal=cv2.GaussianBlur(gray,(9,9),1.6).astype('f')
    low=cv2.GaussianBlur(signal,(0,0),15)
    band=signal-low
    inside=cv2.distanceTransform(mask.astype('u1'),cv2.DIST_L2,3)
    return signal,band,inside,gray

def corners(a,limit):
    signal,band,inside,_=a
    resp=cv2.cornerMinEigenVal(signal,13,ksize=3)
    contrast=cv2.blur(abs(band),(31,31))
    ok=(inside>40)&(contrast>2)&(resp>1.5)
    ok[:46]=ok[-46:]=False;ok[:,:46]=ok[:,-46:]=False
    shape=resp*ok
    y,x=np.nonzero((shape==cv2.dilate(shape,np.ones((27,27),'u1')))&ok)
    idx=np.argsort(-shape[y,x])
    taken=[]
    for i in idx:
        if all((x[i]-u)**2+(y[i]-v)**2>=(PPM*CELL)**2 for u,v in taken):
            taken.append((int(x[i]),int(y[i])))
        if len(taken)==limit:break
    return taken

def seek(a,b,p,rad,du,dv):
    x,y=p
    signal=a[1]
    patch=signal[y-rad:y+rad+1,x-rad:x+rad+1]
    if patch.shape!=(rad*2+1,rad*2+1) or patch.std()<2.7:return
    x0,x1=max(x-du-rad,0),min(x+du+rad+1,W)
    y0,y1=max(y-dv-rad,0),min(y+dv+rad+1,H)
    mat=cv2.matchTemplate(b[1][y0:y1,x0:x1],patch,cv2.TM_CCOEFF_NORMED)
    m=b[2][y0+rad:y1-rad,x0+rad:x1-rad] < .98*rad
    mat[m]=-1
    _,best,_,(u,v)=cv2.minMaxLoc(mat)
    if best<.61:return
    cv2.circle(mat,(u,v),max(24,int(.74*rad)),-1,-1)
    alt=cv2.minMaxLoc(mat)[1]
    if best-alt<.04:return
    return (int(x0+u+rad),int(y0+v+rad)),best,best-alt

def matches(a,b,limit):
    for x,y in corners(a,limit):
        r=35
        m=seek(a,b,(x,y),r,176,198)
        if not m:continue
        q,score,margin=m
        v=seek(b,a,q,r,176,198)
        if not v or np.linalg.norm(np.array(v[0])-[x,y])>5:continue
        z=seek(a,b,(x,y),24,165,184)
        if not z or np.linalg.norm(np.array(z[0])-q)>4:continue
        yield [x,y,*q,min(score,v[1]),min(margin,v[2]),z[1]]

def record(rows,side,path):
    if not rows:return
    cam=LP if not side else RP
    other=LR if not side else RR
    a=np.array(rows)
    p=to_xy(a[:,1:3],cam);q=to_xy(a[:,3:5],other)
    data=np.column_stack([a[:,0],p,q,a[:,5:]])
    np.savetxt(path,data,fmt='%.6f',delimiter=',',header='k,x1,y1,x2,y2,ncc,margin,small_ncc')
    return data

def inside(cam,xy):
    uv,z=project(MODELS[cam],np.c_[xy,np.zeros(len(xy))])
    return bounds(cam,uv,z,np.linalg.norm(xy,axis=1))

def check(data,side,conf,verbose=False):
    cam=LP if not side else RP
    other=LR if not side else RR
    frames=data[:,0].astype(int)
    p=data[:,1:3];q=data[:,3:5]
    def project_both(cam,xy):
        a=apply_h(xy,G)
        adjusted=apply_h(a,conf.get(cam,Adjust()).matrix())
        return np.stack([a,adjusted],1)
    def shown(t):
        return np.all((t[...,0]>=0)&(t[...,0]<640)&(t[...,1]>=110)&(t[...,1]<358),axis=1)
    left=project_both(cam,p);right=project_both(other,q)
    value=left-right
    d=np.linalg.norm(value,axis=-1)
    on=inside(cam,p)&inside(other,q)&shown(left)&shown(right)
    qual=(data[:,5]>=.76)&(data[:,6]>.075)&(data[:,7]>=.74)
    summary={}
    for name,ok in [('all',np.ones(len(d),bool)),('strong',qual),('crop',on),('strict',on&qual)]:
        target=d[ok]
        if not len(target):continue
        ids=np.unique(frames[ok])
        by_frame=np.array([np.median(d[(frames==k)&ok],axis=0) for k in ids])
        summary[name]=dict(n=int(ok.sum()),frames=len(ids),p50=np.median(by_frame,0).round(2).tolist(),
                            p90=np.percentile(by_frame,90,axis=0).round(2).tolist(),
                            improved=int((by_frame[:,1]<by_frame[:,0]).sum()),
                            signed_xy=np.median(value[ok],axis=0).round(2).tolist())
        if verbose:print(name,summary[name],flush=True)
    return summary
def paths(tag):
    return [WORK/(tag+'_'+c+'.csv') for c in [LP,RP]]
def held():
    from clip import duckdb,HW
    values=duckdb.sql("""select frame_seq_no, max(t_s)-min(t_s) from read_parquet(?)
        where clip_id='clip_00' and camera in ('left_pillar','left_repeater','right_pillar','right_repeater')
        group by frame_seq_no having count(distinct camera)=4 order by frame_seq_no""",
        params=[str(HW/'data/camera_frames.parquet')]).fetchall()
    speed=dict(duckdb.sql("""select frame_seq_no,vehicle_speed_mps from read_parquet(?)
         where clip_id='clip_00' and vehicle_speed_mps is not null""",
         params=[str(HW/'data/telemetry.parquet')]).fetchall())
    assert max(v for _,v in values)<.001
    known=set(SEQ)
    return [int(s) for s,_ in values if s not in known and speed.get(s,0)>1.]

def run(indices,tag,limit=32):
    print('Checking',len(indices),'frames',flush=True)
    readers=open_sources()
    start=perf_counter()
    rows=[[],[]]
    try:
        for i,k in enumerate(indices):
            for side,(cam,rep) in enumerate([(LP,LR),(RP,RR)]):
                s= k if tag=='held' else int(SEQ[k])
                a,b=[prep(c,readers[c].read_native(s),None if tag=='held' else k) for c in (cam,rep)]
                result=list(matches(a,b,limit))
                rows[side].extend([[k,*r] for r in result])
                if result and tag=='test':
                    canvas=np.hstack([a[3],b[3]])
                    canvas=cv2.cvtColor(canvas,cv2.COLOR_GRAY2BGR)
                    for x,y,u,v,*_ in result:
                        cv2.circle(canvas,(x,y),12,(0,215,255),2)
                        cv2.circle(canvas,(u+W,v),12,(255,235,0),2)
                    cv2.imwrite(str(WORK/f'test_{side}_{k}.jpg'),cv2.resize(canvas,(1024,476)))
            if (i+1)%20==0 or tag=='test':
                print(tag,k,[len(e) for e in rows],round(perf_counter()-start,1),flush=True)
                for side,path in enumerate(paths(tag)):record(rows[side],side,path)
    finally:
        for reader in readers.values():reader.cap.release()
    for side,path in enumerate(paths(tag)):record(rows[side],side,path)

def report(tag):
    result={}
    for side,path in enumerate(paths(tag)):
        if not path.exists():continue
        a=np.loadtxt(path,delimiter=',',ndmin=2)
        result[[LP,RP][side]]=check(a,side,HAND,True)
    (WORK/(tag+'_scores.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',action='store_true')
    p.add_argument('--test',action='store_true')
    p.add_argument('--held',action='store_true')
    p.add_argument('--limit',type=int,default=32)
    args=p.parse_args()
    if args.held:
        if args.run:run(held(),'held',args.limit)
        report('held')
    elif args.test:
        run([26,44,79,112,217,256,340,379,412,456,497,521,580],'test',args.limit)
        report('test')
    else:
        if args.run:run(range(len(SEQ)),'all',args.limit)
        report('all')
