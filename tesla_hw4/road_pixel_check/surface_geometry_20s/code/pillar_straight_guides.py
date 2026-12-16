"""Same-exposure guides for the three physical rigs, following left-seam/guides.py.
No fitting of the rigs, world-space history, paint synthesis or time carry-over.
Run with --render-raw once to rebuild the temporary, lossless six-camera cuts.
"""
from pillar_symmetry_movie import (PillarCuts, RegisteredFloor, open_sources, SEQ, CACHE,
    OUT, cv2, np, imageio_ffmpeg, subprocess, Image, ImageDraw, font, BG)
from functools import lru_cache
from pathlib import Path
from clip import MODELS
from compare_projection_cuts import xy, ROAD
from refit_hw4_public import ground
from dataclasses import dataclass
import json
import argparse

@lru_cache(maxsize=1)
def mirrored_rigs():
    # Manual comparison only needs the physical model at index zero.
    from fit_pillar_mirror import rig_candidates
    return rig_candidates()

def __getattr__(key):
    if key=='M':return mirrored_rigs()
    raise AttributeError(key)

WORK = CACHE/'pillar_symmetry'/'mirror'/'straight'
WORK.mkdir(exist_ok=True,parents=True)
NAME = 'pillar_straight_guides_20s'
CYAN, PINK = (250,223,40), (194,67,255)
white_data=CACHE/'joint_geometry/white_observations.npz'
if not white_data.is_file():white_data=Path(__file__).parent.parent/'manual_validation'/'white_observations.npz'
WHITE=np.load(white_data)['obs']
cv2.setNumThreads(2)

def render_raw():
    drive = RegisteredFloor()
    readers = open_sources()
    try:
        projector = PillarCuts(drive.drive, mirrored_rigs())
        for k,s in enumerate(SEQ):
            pics = {c:r.read(int(s)) for c,r in readers.items()}
            views = projector.panels(k,pics)
            pic = np.hstack([np.vstack([v[0][110:358],np.hstack(v[1:3])]) for v in views])
            assert cv2.imwrite(str(WORK/f'raw{k}.png'),pic,[cv2.IMWRITE_PNG_COMPRESSION,1])
            if k%100==0: print('cut',k,flush=True)
    finally:
        for r in readers.values(): r.cap.release()
        drive.close()

@dataclass
class Line:
    # Long coordinate t is y for the two yellows and x for the right stripe.
    m:float
    b:float
    lo:float
    hi:float
    err:float
    n:int
    horizontal:bool=False

    def at(self,t):
        return self.m*t+self.b

    def point(self,t):
        return np.array((t,self.at(t)) if self.horizontal else (self.at(t),t))

    def info(self):
        return [round(float(v),3) for v in (self.m,self.b,self.lo,self.hi,self.err,self.n)]

def fit(t,u,horizontal=False):
    """One straight fit to current paint centres. No use of the other camera."""
    t,u=np.asarray(t),np.asarray(u)
    if len(t)<6 or np.ptp(t)<5:return
    m,b=np.polyfit(t,u,1)
    err=abs(m*t+b-u)
    keep=err<max(1.1,3*np.median(err))
    if keep.sum()<.82*len(t):return
    if not keep.all():
        t,u=t[keep],u[keep]
        if np.ptp(t)<5:return
        m,b=np.polyfit(t,u,1)
    err=abs(m*t+b-u)
    if np.median(err)>.95 or np.percentile(err,90)>1.95:return
    return Line(m,b,min(t),max(t),np.median(err),len(t),horizontal)

def yellow(im,x0,y0,near,front):
    """Old yellow score and scanline centres. Split the two sides of the median."""
    b,g,r=im.astype('f').transpose(2,0,1)
    score=(r+g)*.5-b
    # The left pillar also has warm asphalt that crosses the old front threshold.
    # Use the crest of the yellow response for that camera.
    threshold=16 if front or near else np.maximum(30,score.max(1,keepdims=True)*.54)
    mask=(score>threshold)&(r>b+9)&(g>b+6)
    wall=xy[y0:y0+len(mask),x0:x0+mask.shape[1],0]
    mask &= ((wall>-3.65)&(wall<-.9)) if near else ((wall<-3.65)&(wall>-8.8))
    n,cc,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(mask.astype('u1'),
                                        cv2.MORPH_CLOSE,np.ones((3,3),'u1')))
    found=[]
    for j,(x,y,w,h,area) in enumerate(stats[1:],1):
        if h<13 or area<17:continue
        q=np.s_[y:y+h,x:x+w]
        ys,xs=np.where(mask[q]&(cc[q]==j))
        cnt=np.bincount(ys)
        rows=np.flatnonzero((cnt>=(2 if near or not front else 1))&(cnt<=14))
        if len(rows)<12:continue
        cols=np.bincount(ys,xs)[rows]/cnt[rows]
        f=fit(rows+y+y0,cols+x+x0)
        limits=(-1.12,-.26) if near else (-2.55,-.72)
        if f and limits[0]<f.m<limits[1] and f.n>=12 and f.n>.72*(f.hi-f.lo):
            found.append(f)
    return max(found,key=lambda p:p.n, default=None)

def screen(cam,variant,uv):
    model=MODELS[cam] if variant==0 else mirrored_rigs()[variant][cam]
    plane=ground(model,uv)
    q=(np.c_[plane,np.zeros(len(plane))]-ROAD['eye_m'])@np.array(ROAD['view_rows']).T
    return [319.5,179.5]+q[:,:2]*[ROAD['focal_px'],-ROAD['focal_px']]/q[:,2,None]

def white(k,im,variant,front,project_cut=None):
    """Use the current detector's solid-stripe identity. Check visible paint
    on the actual cut. A near-horizontal line is sampled by column here."""
    cam='front' if front else 'right_pillar'
    rows=WHITE[(WHITE[:,0]==k)&(WHITE[:,1]==int(not front))]
    if len(rows)<6:return
    uv=screen(cam,variant,rows[:,2:4])
    if project_cut is not None:
        uv=project_cut(uv)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
    visible=np.any(im!=BG,axis=2)
    # Work independently within observed runs, including where the frame mask splits.
    candidates=[]
    uv=uv[np.argsort(uv[:,0])]
    # Multiple short detections along a continuous stroke are common. Split at
    # real image gaps, not at detector window boundaries in the same exposure.
    for pts in np.split(uv,np.flatnonzero(np.diff(uv[:,0])>10)+1):
        x,y=pts.T
        i,j=np.rint(x-320).astype(int),np.rint(y-116).astype(int)
        ok=(i>0)&(i<319)&(j>=1)&(j<133)
        if ok.sum()<6:continue
        i,j=i[ok],j[ok]
        good=visible[j,i]&(gray[j,i]>118)
        use=pts[ok][good]
        if len(use) < 6:continue
        for group in np.split(use,np.flatnonzero(np.diff(use[:,0])>10)+1):
            if len(group)<6:continue
            a=fit(*group.T,True)
            if not a or not .23<a.m<1.08 or a.hi-a.lo<(11 if front else 23):continue
            # Check against the remapped image and clip the visible support to actual paint.
            ix=np.arange(int(np.ceil(a.lo)),int(np.floor(a.hi))+1)
            iy=np.rint(a.at(ix)).astype(int)-116
            ix=ix-320
            core=visible[iy,ix]&(gray[iy,ix]>115)
            peak=np.maximum.reduce([gray[np.clip(iy+t,0,133),ix] for t in (-1,0,1)])
            flanks=[np.clip(iy+t,0,133) for t in (-3,3)]
            support=core&(peak>138)&(peak-np.minimum(*[gray[p,ix] for p in flanks])>8)
            if support.mean() < .65: continue
            candidates.append(a)
    return max(candidates,key=lambda p:p.hi-p.lo,default=None)

def pair(f,others):
    if not f or not all(others):return
    # Reject matches of different stripes at forks, islands and hatched areas.
    # All panels have exactly the same eligibility and see one shared reference.
    angles=np.degrees(np.arctan([p.m for p in others]))
    if abs(np.median(angles)-np.degrees(np.arctan(f.m)))>10:return
    return (f,others)

def analyze(k,pic):
    parts=np.split(pic,3,axis=1)
    plain=parts[0][:248]
    left=[p[248:,:320] for p in parts]
    right=[p[248:,320:] for p in parts]
    # Pinned masks and source cutouts from the six-camera overview.
    near=pair(yellow(plain[23:82,212:340],212,133,True,True),
              [yellow(plain[161:236,103:240],103,271,True,False)]*3)
    outer=pair(yellow(left[0][5:66,203:310],203,121,False,True),
               [yellow(a[39:,0:197],0,155,False,False) for a in left])
    whitepair=pair(white(k,right[0],0,True),[white(k,im,i,False) for i,im in enumerate(right)])
    return [near,outer,whitepair]

def read(k):
    raw=cv2.imread(str(WORK/f'raw{k}.png'))
    if raw is None or raw.shape!=(382,1920,3):raise ValueError(f'Missing cuts for {k}')
    return raw

def probe():
    rows=[]
    for k in range(len(SEQ)):
        v=analyze(k,read(k))
        rows.append([None if not a else [a[0].info()]+[f.info() for f in a[1]] for a in v])
        if k in [32,79,112,136,217,340,497,589]:
            print(k,[None if not a else a[:2] for a in rows[-1]],flush=True)
    (WORK/'current.json').write_text(json.dumps(rows))
    print('counts',np.array([[bool(a) for a in row] for row in rows]).sum(0))
    for i in range(3):
        delta=np.array([[b[0]*b[3]+b[1]-a[0]*b[3]-a[1] for b in side]
                   for row in rows if row[i] for a,*side in [row[i]]])
        if len(delta):print(i,'end signed',np.percentile(delta,[3,50,97],axis=0).round(2))

HEADS=['기존 물리 캘리', '높이와 하향각 일치', '높이·하향각 일치 + 요·롤 대칭']
ROWS=['자차 쪽 노란선   /   전방과 왼쪽 리피터', '건너편 노란선   /   전방과 왼쪽 필러   ·   2배', '오른쪽 흰 실선   /   전방과 오른쪽 필러   ·   2배']
INK=['#e5ecf1','#ffd392','#8be2d3']
Y=(90,382,694)
HEIGHTS=(248,268,268)
S=(1920,1034)
KEYS=('repeater','left_pillar','right_pillar')

def backdrop():
    im=Image.new('RGB',S,(15,21,25))
    d=ImageDraw.Draw(im)
    for col,(name,color) in enumerate(zip(HEADS,INK)):
        x=640*col
        d.text((x+16,24),name,font=font(24,True),anchor='lm',fill=color)
        d.line([x+16,48,x+622,48],fill='#374348',width=1)
        for y,msg in zip(Y,ROWS):
            d.text((x+16,y-21),msg,font=font(18,True),anchor='lm',fill='#dce3e5')
    for x,txt,col in [(16,'전방 도색 중심',CYAN),(248,'같은 직선 연장',CYAN),(488,'측면 도색 중심',PINK)]:
        for seg in (range(0,60,16) if x==248 else (0,)):
            d.line([x+seg,997,x+seg+(9 if x==248 else 58),997],fill=col[::-1],width=3)
        d.text((x+70,997),txt,font=font(20,True),anchor='lm',fill=col[::-1])
    d.text((744,997),'두 카메라에서 같은 도색을 확인한 프레임에만 표시',font=font(19,False),
           anchor='lm',fill='#bfcdd1')
    return np.array(im)[:,:,::-1].copy()

def mark(canvas,f,observed,origin,scale):
    # Both endpoints and intermediate dashes use one line equation.
    # Half-pixel correction matches cv2.resize. Draw to subpixel precision.
    def seg(eq,a,b,color):
        def pt(t):
            return tuple(np.rint(((eq.point(t)-origin+.5)*scale-.5)*16).astype(int))
        pa,pb=pt(a),pt(b)
        cv2.line(canvas,pa,pb,color,1 if scale==1 else 2,cv2.LINE_AA,4)
    seg(observed,observed.lo,observed.hi,PINK)
    seg(f,f.lo,f.hi,CYAN)
    period=(11 if scale==1 else 16)/(np.hypot(1.,f.m)*scale)
    for t in np.arange(f.hi+.38*period,observed.hi,period):
        seg(f,t,min(t+.55*period,observed.hi),CYAN)

def compose(bg,k,raw,measurements):
    canvas=bg.copy()
    for i,part in enumerate(np.split(raw,3,axis=1)):
        x=640*i
        for j,(y,h,tr) in enumerate(zip(Y,HEIGHTS,[(0,110),(0,116),(320,116)])):
            view=canvas[y:y+h,x:x+640]
            if j==0:
                view[:]=part[:248]
            else:
                crop=part[248:,(j-1)*320:j*320]
                view[:]=cv2.resize(crop,(640,268),interpolation=cv2.INTER_LINEAR)
            if measurements[j]:
                f,obs=measurements[j]
                mark(view,f,obs[i],np.array(tr),1 if not j else 2)
                cv2.circle(canvas,(x+610,y-21),5,(221,218,96),-1,cv2.LINE_AA)
            else:
                cv2.line(canvas,(x+604,y-21),(x+616,y-21),(114,112,109),2,cv2.LINE_AA)
    for x in (640,1280):
        canvas[:962,x-1:x+1]=[50,46,39]
    cv2.putText(canvas,f'{k/30:05.2f} s     /     HW4 #{int(SEQ[k])}',(1585,1006),0,.70,(236,235,230),1,cv2.LINE_AA)
    return canvas

def evaluate(data):
    # Compare perpendicular signed separations, independent of sampling axis,
    # 15 pixels from the start of the visible side segment (unscaled 640x360).
    result={}
    for j,key in enumerate(KEYS):
        e=[];angles=[];resid=[]
        for k,v in enumerate(data):
            if not v[j]:continue
            f,obs=v[j]
            if j==0:assert all(p==obs[0] for p in obs)
            lo=max(t.lo for t in obs)
            hi=min(t.hi for t in obs)
            if hi<lo:continue
            t=min(hi,lo+15/np.hypot(1.,f.m))
            e.append([(a.at(t)-f.at(t))/np.hypot(1.,f.m) for a in obs])
            angles.append(np.degrees(np.arctan([a.m for a in obs])-np.arctan(f.m)))
            resid.append([a.err/np.hypot(1.,a.m) for a in [f]+obs])
        med=lambda a:np.median(np.abs(a),axis=0).round(3).tolist()
        result[key]={'shown':sum(bool(row[j]) for row in data),'overlap':len(e),
                     'median_perpendicular_px':med(e),'median_angle_deg':med(angles),
                     'median_line_residual_px':med(resid)}
    return result

def export(preview=False):
    base=backdrop()
    tmp=WORK/(NAME+'.partial.mp4')
    enc=None
    if not preview:
        enc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error',
            '-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{S[0]}x{S[1]}','-r','30',
            '-i','pipe:0','-an','-c:v','libx264','-threads','5','-preset','veryfast',
            '-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    all_data=[]
    saves=(32,79,112,136,217,340,497,574)
    try:
        for k in saves if preview else range(len(SEQ)):
            raw=read(k)
            result=analyze(k,raw)
            all_data.append(result)
            view=compose(base,k,raw,result)
            if k in saves:assert cv2.imwrite(str(WORK/f'frame{k}.png'),view)
            if enc:enc.stdin.write(memoryview(view))
            if k%100==0 or preview:print(k,[bool(r) for r in result],flush=True)
    finally:
        if enc:
            enc.stdin.close()
            if enc.wait():raise RuntimeError('ffmpeg')
    if preview:return
    summary=evaluate(all_data)
    print(summary,flush=True)
    report=dict(summary=summary,frames=[dict(k=k,source=int(SEQ[k]),lines={
        key:(None if not a else [a[0].info()]+[b.info() for b in a[1]]) for key,a in zip(KEYS,row)})
        for k,row in enumerate(all_data)])
    (WORK/'measurements.json').write_text(json.dumps(report,indent=2))
    cap=cv2.VideoCapture(str(tmp))
    assert cap.get(5)==30 and (cap.get(3),cap.get(4))==S
    count=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        if count in saves:
            ref=cv2.imread(str(WORK/f'frame{count}.png'))
            assert cv2.absdiff(frame,ref).mean()<4
        count+=1
    cap.release()
    assert count==len(SEQ)==600
    tmp.replace(OUT/(NAME+'.mp4'))
    (OUT/(NAME+'.png')).write_bytes((WORK/'frame112.png').read_bytes())
    print('Decoded',count,OUT/(NAME+'.mp4'),flush=True)

def historic():
    """Independent archived vs physical check with the same screen-row windows."""
    from clip import HW
    cap=cv2.VideoCapture(str(HW/'hw4_left_pillar_right_guided_20s.mp4'))
    assert cap.get(5)==18 and cap.get(7)==360
    lookup={int(s):k for k,s in enumerate(SEQ)}
    rows=[]
    for i in range(360):
        ok,old=cap.read()
        assert ok
        s=372+2*i
        if s not in lookup:continue
        k=lookup[s]
        now=np.full((360,640,3),BG,dtype='u1')
        now[110:358]=read(k)[:248,:640]
        both=[]
        for im in (old,now):
            a=yellow(im[133:187,212:340],212,133,True,True)
            b=yellow(im[257:344,106:237],106,257,True,False)
            if not pair(a,[b]) or a.n<20 or b.n<16:break
            both.append((a,b))
        if len(both)!=2:continue
        lo=max(b.lo for a,b in both)
        hi=min(b.hi for a,b in both)
        if hi-lo<9:continue
        yy=.5*(lo+hi)
        values=[[a.at(yy),b.at(yy),b.at(yy)-a.at(yy)] for a,b in both]
        rows.append([s,yy,*np.ravel(values)])
        if s!=506:continue
        print('HW4 #506',rows[-1])
        # Separate a change in the projection from a change in the line fit.
        # The archived renderer uses screen_local(dx=1,dy=20), then the
        # left-repeater ground alignment evaluated at reference sequence 550.
        from compare_projection_cuts import legacy
        from validate_hw4_next20_yellow import read_metadata
        legacy.road.POSES.update(read_metadata()[0])
        past,cur=both[0][1],both[1][1]
        y=np.arange(int(past.lo),int(past.hi)+1,dtype=float)
        x=past.at(y)
        ray=np.c_[(x-1-319.5)/ROAD['focal_px'],(179.5-y-20)/ROAD['focal_px'],
                  np.ones(len(y))]@ROAD['view_rows']
        p=ROAD['eye_m']+ray*(ROAD['eye_m'][2]/-ray[:,2,None])
        sensor,_=legacy.rear_projection('left_repeater',p[None,:,:],550,
                                        ROAD['left_repeater_alignment'],None)
        q=screen('left_repeater',0,sensor[0])
        q=q[(q[:,1]>=cur.lo)&(q[:,1]<=cur.hi)]
        print('overlap rows, median absolute dx after reprojection',len(q),
              np.median(abs(q[:,0]-cur.at(q[:,1]))))
        width=460
        im=Image.new('RGB',(width*4,572),(16,22,26))
        d=ImageDraw.Draw(im)
        for idx,title in enumerate(['예전 화면','예전 화면에 직선 표시','현재 물리 캘리','현재 화면에 직선 표시']):
            x=width*idx
            d.text((x+14,28),title,font=font(22,True),fill=('#ffda9f' if idx<2 else '#93e3dc'),anchor='lm')
        d.text((16,539),'HW4  #506     /     같은 원본 프레임     ·     자차 쪽 노란선과 왼쪽 리피터     ·     2배 확대',
               font=font(19,False),fill='#c8d2d6',anchor='lm')
        d.text((970,539),'하늘색 점선   전방 도색 연장',font=font(19,True),fill=CYAN[::-1],anchor='lm')
        d.text((1390,539),'분홍 실선   리피터 도색 중심',font=font(19,True),fill=PINK[::-1],anchor='lm')
        panel=np.array(im)[:,:,::-1].copy()
        for n,((a,b),img) in enumerate(zip(both,(old,now))):
            crop=cv2.resize(img[123:347,110:336],(452,448))
            for j in range(2):
                x=(2*n+j)*width+4
                if j:mark(crop,a,b,np.array([110,123]),2)
                panel[56:504,x:x+452]=crop
        assert cv2.imwrite(str(OUT/'pillar_repeater_same_frame_506.png'),panel)
    cap.release()
    data=np.asarray(rows)
    print('same frame comparisons',data.shape,'abs dx', np.median(np.abs(data[:,[4,7]]),0))
    print('first/last',data[[0,-1],0])
    np.savetxt(WORK/'archive_pairs.csv',data,fmt='%.4f',delimiter=',',
               header='source,y,archive_ref,archive_repeater,archive_delta,current_ref,current_repeater,current_delta')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--render-raw',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--archive',action='store_true')
    args=parser.parse_args()
    if args.render_raw or not (WORK/'raw599.png').is_file():render_raw()
    if args.archive:historic()
    elif args.probe:probe()
    else:export(args.preview)
