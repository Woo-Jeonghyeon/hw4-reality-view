"""Compare unchanged and corrected GPU pixels using the same withheld HW4 witnesses.

A reference is a road-labelled camera observation, never our displayed texture.
This measures reprojection consistency with the camera, not surveyed accuracy.
"""
from right_road import *
from clip import POSE,ROT
from right_marks import marks
from lane_metrics import chase_uv
from render_review import lookup
import json,sys

NAMES=('dash','solid')
SCAN=np.arange(-22,23)*.025
ALONG=np.arange(-10,11)*.08


def reference():
    rows=[];tex=[];ends=[];dark=[]
    src=marks()
    raw=rectified()
    with source_clock(True):
        for j in frame_split()[1]:
            bev=raw[j,1]
            lum=cv2.cvtColor(bev[:,:,:3],cv2.COLOR_BGR2GRAY).astype('f')
            valid=bev[:,:,3]==6
            margin=bev[:,:,4]
            for p in src[j][1]:
                x,y,s,w=p.T
                length=np.ptp(y)
                mid=np.median(x)
                slope=np.polyfit(y,x,1)[0]
                if not .11<=np.median(w)<=.36 or abs(slope)>.24:continue
                if (3.1<mid<6.6 and .64<=length<=2.32 and np.median(s)>24 and y[0]>-1.32 and y[-1]<7.7):
                    group=0
                    # Require pavement beyond both endpoints to exclude clipped marks.
                    if not np.all(np.diff(y)<.22):continue
                    section=np.array([.25,.50,.75])*length+y[0]
                elif (mid>4.45 and mid<9.3 and length>=4. and np.median(s)>=17):
                    group=1
                    section=np.arange(0.,6.01,.50)
                    section=section[(section>=y.min()+.12)&(section<y.max()-.12)]
                else:continue
                for a in section:
                    b=np.interp(a,y,x)
                    i,h=round((b-XMIN)/DX),round((a-YMIN)/DY)
                    if not np.all(valid[h,i-7:i+8]) or margin[h,i]<8:continue
                    if np.interp(a,y,s)<15:continue
                    q=world_from_local(j,np.array([b,a]))
                    rows.append([j,group,*q])
                if group==0:
                    for m,direction in [(0,-1),(-1,1)]:
                        k=int(round((y[m]-YMIN)/DY));i=int(round((x[m]-XMIN)/DX))
                        off=np.arange(2,6)*direction
                        region=k+off
                        if not np.all(valid[region,i]) or np.min(margin[region,i])<7:continue
                        inside=np.median(lum[k-off,i])
                        outside=np.median(lum[region,i])
                        if inside-outside<20:continue
                        q=world_from_local(j,[x[m],y[m]+direction*DY*.5])
                        vec=world_from_local(j,[slope*direction,direction])-POSE[j,:2]
                        ends.append([j,*q,*vec])
            # Road texture including asphalt shoulders. Exclude projected grass
            # and boundaries close to a semantic edge from these references.
            clear=cv2.erode(valid.astype('u1'),np.ones((5,7),'u1'))>0
            xx,yy=uniform_grid()
            sample=clear&(margin>8)&(xx>=3.45)&(xx<=9.4)&(yy>=-.4)&(yy<=5.6)
            a,b=np.where(sample[::6,::7])
            a,b=a*6,b*7
            xy=np.stack((xx[a,b],yy[a,b]),1)
            tex.extend(np.c_[np.full(len(a),j),world_from_local(j,xy),bev[a,b,:3]])
            # Dark, narrow asphalt strokes must not be converted to white.
            m=sample&(xx<6.3)&(yy>=.1)&(lum<108)&(np.minimum(np.roll(lum,8,axis=1),np.roll(lum,-8,axis=1))-lum>26)
            n,ind,stat,cen=cv2.connectedComponentsWithStats(m.astype('u1'),8)
            for a in range(1,n):
                i,h,width,height,size=stat[a]
                if not (5<=height<=40 and width<14 and size>=13):continue
                ih,iw=np.where(ind==a);t=np.argmin((ih-cen[a,1])**2+(iw-cen[a,0])**2)
                q=world_from_local(j,[xx[ih[t],iw[t]], yy[ih[t],iw[t]]])
                dark.append([j,*q])
    return dict(ref=np.array(rows),tex=np.array(tex),ends=np.array(ends).reshape(-1,5),dark=np.array(dark).reshape(-1,3))


def refs():
    path=RDIR/'witnesses.npz'
    if not path.is_file():np.savez(path,**reference())
    return dict(np.load(path))


def sample_uv(q):
    uv=chase_uv(np.concatenate((q,np.zeros((*q.shape[:-1],1))),-1))
    valid=(uv[...,0]>1)&(uv[...,0]<638)&(uv[...,1]>1)&(uv[...,1]<358)
    return uv,valid


def cross_sections(image,q):
    points=q[:,None,:]+np.stack((SCAN,SCAN*0),1)
    uv,good=sample_uv(points)
    color=cv2.remap(image,uv,None,cv2.INTER_LINEAR).astype('f')
    lum=color.mean(2)
    light=np.maximum(lum[:,SCAN<-.38].mean(1),lum[:,SCAN>.38].mean(1))
    diff=lum-light[:,None]
    central=(abs(SCAN)<.36)&(color.max(2)-color.min(2)<44)&(lum>110)
    diff[~central]=-100
    peak=diff.max(1)
    loc=SCAN[diff.argmax(1)]
    w=np.maximum(diff-np.maximum(peak*.40,5.)[:,None],0.)*(abs(SCAN[None,:]-loc[:,None])<.20)
    center=(w@SCAN)/np.maximum(w.sum(1),1.e-6)
    return good.all(1),peak,center


def pick(k,data,physical=1,range_=(-4.7,8.8)):
    ids=np.flatnonzero(abs(data[:,0]-k)<=26)
    if not len(ids):return ids,np.empty((0,2))
    q=local_from_world(k,data[ids,physical:physical+2])
    ok=(q[:,1]>=range_[0])&(q[:,1]<range_[1])&(q[:,0]>2.65)
    return ids[ok],q[ok]


def frame_score(k,im,data):
    result={}
    ref=data['ref'];ids,q=pick(k,ref,2)
    if len(ids):
        valid,peak,center=cross_sections(im,q)
        result['paint']=np.c_[np.full(len(ids),k),ids,ref[ids,1],q,peak,center][valid]
    for key in ['dark','ends']:
        d=data[key]
        ids,q=pick(k,d)
        if not len(ids):continue
        if key=='dark':
            uv,ok=sample_uv(q)
            tone=lookup(im,uv).mean(1)
            result[key]=np.c_[np.full(len(ids),k),ids,q,tone][ok]
        else:
            tangent=d[ids,3:5]@ROT[k]
            uv,ok=sample_uv(q[:,None,:]+tangent[:,None,:]*ALONG[:,None])
            profile=cv2.remap(im,uv,None,cv2.INTER_LINEAR).mean(2)
            grad=profile[:,:-3]-profile[:,3:]
            delta=ALONG[np.argmax(grad,axis=1)]+.12
            result[key]=np.c_[np.full(len(ids),k),ids,q,grad.max(1),delta][ok.all(1)]
    # Nearest held-out exposure per display, unique per sampled road point.
    j=np.clip(round((k-1)/3)*3+1,1,len(SEQ)-2)
    d=data['tex']
    i0,i1=np.searchsorted(d[:,0],[j,j+1])
    r=d[i0:i1]
    if len(r):
        q=local_from_world(k,r[:,1:3]);uv,ok=sample_uv(q)
        c=lookup(im,uv).astype('f')
        residual=abs(c-r[:,3:]).mean(1)
        result['tex']=np.c_[np.full(len(q),k),q,residual][ok]
    return result


def stats(p):
    if not len(p):return {}
    visible=p[:,5]>=10
    good=visible&(abs(p[:,6])<=.15)
    close=p[visible]
    e=abs(close[:,6])
    a=close[np.lexsort((close[:,0],close[:,1]))]
    mask=(np.diff(a[:,0])==1)&(np.diff(a[:,1])==0)
    jump=abs(np.diff(a[:,6]))[mask]
    return dict(frames=len(np.unique(p[:,0])),witnesses=len(np.unique(p[:,1])),n=len(p),visible=int(visible.sum()),
                within15cm=int(good.sum()),hit_pct=round(float(100*good.mean()),2),
                median_cm=round(float(np.median(e)*100),2) if len(e) else None,
                p90_cm=round(float(np.percentile(e,90)*100),2) if len(e) else None,
                median_contrast=round(float(np.median(p[:,5])),2),
                jumps10cm=int((jump>.10).sum()),pairs=len(jump),
                jump_pct=round(float((jump>.10).mean()*100),2) if len(jump) else None)


def summarise(all_):
    p=all_['paint']
    report={}
    for i,name in enumerate(NAMES):
        a=p[p[:,2]==i]
        report[name]=stats(a)
        report[name+'_bins']=[stats(a[(a[:,0]>=start)&(a[:,0]<start+120)]) for start in range(0,600,120)]
        report[name+'_ranges']=[stats(a[(a[:,4]>=lo)&(a[:,4]<hi)]) for lo,hi in [(-5.,0.),(0.,4.),(4.,8.8)]]
    t=all_['tex'];d=all_.get('dark',np.empty((0,5)));ep=all_.get('ends',np.empty((0,6)))
    report['road']=dict(frames=len(np.unique(t[:,0])),points=len(t),mae=round(float(t[:,3].mean()),3),p90=round(float(np.percentile(t[:,3],90)),3))
    if len(d):report['dark']=dict(n=len(d),intact_pct=round(float((d[:,4]<118).mean()*100),2),white_pct=round(float((d[:,4]>165).mean()*100),2))
    if len(ep):report['endpoint']=dict(n=len(ep),matched_pct=round(float(((ep[:,4]>=12)&(abs(ep[:,5])<.28)).mean()*100),2))
    return report


def evaluate(name,transform=None,frames=None,details=True):
    data=refs()
    all_={}
    for k in range(len(SEQ)) if frames is None else frames:
        im=cv2.imread(str(STUDY/(name if transform is None else 'laneFusion')/f'{k:03}.png'))
        assert im is not None and im.shape==(360,640,3)
        if transform is not None:im=transform(im,k)
        for key,a in frame_score(k,im,data).items():all_.setdefault(key,[]).append(a)
    all_={k:np.vstack(v) for k,v in all_.items()}
    report=summarise(all_)
    if details:np.savez(RDIR/(name+'_scores.npz'),**all_)
    (RDIR/(name+'_results.json')).write_text(json.dumps(report,indent=2))
    print(name,*(report.get(key,{}) for key in ('dash','solid','endpoint','road','dark')),flush=True)
    return report


if __name__=='__main__':
    for name in sys.argv[1:]:evaluate(name)
