"""Manual registration of individual camera footprints on z=0.

Only a static, invertible ground transform per camera. Original sensor models,
timebase, COLMAP trajectory and moving-object geometry are never rewritten.
The unadjusted cutouts use the same renderer as pillar_straight_guides.
"""
import argparse,json,subprocess
from pathlib import Path
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
from pillar_symmetry_movie import PillarCuts,RegisteredFloor,open_sources,cv2,labels,Image,ImageDraw,font,imageio_ffmpeg
from compare_projection_cuts import (BG,ORDER,OUT,SEQ,MODELS,project,points,inview,np,CACHE,ROAD)
import pillar_straight_guides as lines
from fit_pillar_symmetry import source_ids
from refit_hw4_public import ground

D=CACHE/'hand_alignment'
D.mkdir(parents=True,exist_ok=True)
LR,LP,RP='left_repeater','left_pillar','right_pillar'
KEYS=(LR,LP,RP)
TITLE='pillar_manual_alignment_20s'
SOURCE=np.array(ROAD['view_rows'])
EYE=np.array(ROAD['eye_m'])
F=ROAD['focal_px']
K=np.array([[F,0,319.5],[0,-F,179.5],[0,0,1.]])
G=K@SOURCE@np.column_stack((np.eye(3)[:,:2],-EYE))
GI=np.linalg.inv(G)
def apply_h(q,H):
    w=q@H[2,:2]+H[2,2]
    return (q@H[:2,:2].T+H[:2,2])/w[...,None]

@dataclass(frozen=True)
class Adjust:
    # Translation in the ego road plane, followed by screen-space trims.
    east:float=0.
    north:float=0.
    dx:float=0.
    dy:float=0.
    slope:float=0.
    pivot:float=0.
    width:float=1.
    x0:float=145.
    def matrix(self):
        t=np.eye(3);t[:2,2]=self.east,self.north
        m=np.array([[self.width,self.slope,self.dx+(1.-self.width)*self.x0-self.pivot*self.slope],
                    [0.,1.,self.dy],[0.,0.,1.]])
        return m@G@t@GI

ZERO={c:Adjust() for c in KEYS}
HAND={LR:Adjust(dx=-32.5,dy=-7,slope=-.16,pivot=296),
      LP:Adjust(dx=-.4,slope=-.24,pivot=215,width=.90),
      RP:Adjust(north=-.47,dx=-8,dy=-4.5,width=1.03,slope=-.035,pivot=200,x0=540)}
def setup(readfile=None):
    if readfile is None:return HAND.copy()
    doc=json.loads(Path(readfile).read_text(encoding='utf8'))
    if doc['inputs']!=source_ids():raise ValueError('Different calibration or trajectory')
    defaults={**HAND,'right_repeater':Adjust(pivot=270,x0=480)}
    cfg={c:Adjust(**doc['adjustments'][c]) for c in KEYS}
    if 'right_repeater' in doc['adjustments']:
        cfg['right_repeater']=Adjust(**doc['adjustments']['right_repeater'])
    for key,a in cfg.items():
        if not all(isinstance(x,(int,float)) and np.isfinite(x) for x in asdict(a).values()):
            raise ValueError('Non-numerical setting')
        if (abs(a.dx)>65 or abs(a.dy)>32 or abs(a.east)>1 or abs(a.north)>1 or
            abs(a.slope)>.45 or not .8<=a.width<=1.2 or
            a.pivot!=defaults[key].pivot or a.x0!=defaults[key].x0):
            raise ValueError('Unsupported controls or different profile version')
    return cfg

class ManualCuts(PillarCuts):
    def __init__(self,drive,configs):
        super().__init__(drive,[MODELS])
        self.sides=tuple(range(len(configs)+1))
        self.crop=np.arange(360*640).reshape(360,640)[116:250,:320].ravel()
        for side,conf in enumerate(configs,1):
            for cam in ORDER:
                self.adjust(side,cam,conf.get(cam,Adjust()))
    def adjust(self,side,cam,correction):
        if correction==Adjust():
            self.maps[side,cam]=self.maps[0,cam]
            if (0,cam) in self.left:self.left[side,cam]=self.left[0,cam]
            return
        # Inverse-map target pixels directly to the source sensor, once.
        m=GI@correction.matrix()@G
        q=apply_h(points[:,:2],np.linalg.inv(m))
        uv,z=project(MODELS[cam],np.column_stack((q,np.zeros(len(q)))))
        u,v=uv.T
        visible=inview & (z>.1)&(u>-80)&(u<720)&(v>145)&(v<520)
        idx=np.flatnonzero(visible)
        self.maps[side,cam]=self.extract(cam,idx,uv[idx],z[idx],points[idx,:2])
        if cam==LP:
            valid=inview&(z>1.2)&(u>8)&(u<631)&(v>202)&(v<405)
            self.left[side,cam]=(uv[self.crop].reshape(134,320,2).astype('f'),
                                 valid[self.crop].reshape(134,320))

def sample(k):
    a=cv2.imread(str(D/f'sample{k}.png'))
    assert a is not None
    return dict(zip(ORDER,np.split(a,len(ORDER),axis=0)))

def front_and_repeat(im):
    f=lines.yellow(im[133:192,212:340],212,133,True,True)
    p=lines.yellow(im[250:347,98:247],98,250,True,False)
    return f,p

def examine(k,views,configs):
    f0=front_and_repeat(views[0][0])[0]
    f1=lines.yellow(views[0][1][5:66,203:310],203,121,False,True)
    f2=lines.white(k,views[0][2],0,True)
    groups=[]
    for j,f in enumerate((f0,f1,f2)):
        side=[]
        for i,v in enumerate(views):
            if j==0:s=front_and_repeat(v[0])[1]
            elif j==1:s=lines.yellow(v[1][39:,:197],0,155,False,False)
            else:
                h=configs[i][RP].matrix()
                s=lines.white(k,v[2],0,False,lambda u:apply_h(u,h))
            side.append(s)
        groups.append((f,side))
    return groups

def cache_signature(c):
    return dict(inputs=source_ids(),sequence=[int(s) for s in SEQ],
                adjustments={n:asdict(a) for n,a in c.items()})

def cache_render(c):
    signature=cache_signature(c)
    # Invalidate first, so a partial generation cannot be reused after a crash.
    (D/'cached.json').write_text('{}')
    drive=RegisteredFloor()
    readers=open_sources()
    try:
        renderer=ManualCuts(drive.drive,[c])
        for k,s in enumerate(SEQ):
            pics={cam:r.read(int(s)) for cam,r in readers.items()}
            views=renderer.panels(k,pics)
            raw=np.hstack([np.vstack([v[0][110:358],np.hstack(v[1:3])]) for v in views])
            assert cv2.imwrite(str(D/f'h{k:03d}.png'),raw,[cv2.IMWRITE_PNG_COMPRESSION,1])
            if k%100==0:print('raw',k,flush=True)
    finally:
        for r in readers.values():r.cap.release()
        drive.close()
    assert source_ids()==signature['inputs']
    (D/'cached.json').write_text(json.dumps(signature))
    print('OK',len(SEQ),flush=True)

def read_raw(k):
    arr=cv2.imread(str(D/f'h{k:03d}.png'))
    if arr is None or arr.shape!=(382,1280,3): raise RuntimeError('cutout cache is incomplete')
    views=[]
    for p in np.split(arr,2,axis=1):
        im=np.full((360,640,3),BG,'u1')
        im[110:358]=p[:248]
        views.append((im,p[248:,:320],p[248:,320:]))
    return views

def compare_lines(group,j):
    f,side=group
    if not f or not all(side):return
    # Reject an ambiguous *baseline* identity by the same rule as the previous video.
    # Do not improve the numbers by rejecting based on post-adjustment residuals.
    if abs(np.degrees(np.arctan(side[0].m)-np.arctan(f.m)))>10:return
    lo=max(s.lo for s in side);hi=min(s.hi for s in side)
    if hi-lo<7:return
    t=min(hi,lo+15/np.hypot(1,f.m))
    def raw(p):return [float(s.at(p)-f.at(p)) for s in side]
    def normal(p):return (np.array(raw(p))/np.hypot(1,f.m)).tolist()
    return dict(at=t,normal=normal(t),end=normal(hi),middle=raw((lo+hi)/2),
                angle=[float(np.degrees(np.arctan(s.m)-np.arctan(f.m))) for s in side],
                y291=raw(291) if j==0 and lo<=291<=hi else None,span=[lo,hi],
                segments=[[float(s.m),float(s.b),float(s.lo),float(s.hi),float(s.err),int(s.n)] for s in [f]+side])

def score(k,groups):
    return dict(source=int(SEQ[k]),k=int(k),**{c:compare_lines(g,j) for j,(c,g) in enumerate(zip(KEYS,groups))})

def summarize(rows):
    data={}
    for c in KEYS:
        table=[]
        for lo,hi in [(0,600),(0,150),(150,300),(300,450),(450,600)]:
            valid=[r[c] for r in rows if lo<=r['k']<hi and r[c]]
            d=dict(frames=[lo,hi],n=len(valid))
            for field in ['normal','angle','end','middle','y291']:
                a=np.array([r[field] for r in valid if r[field] is not None])
                if len(a):
                    p=np.percentile(abs(a),[50,90],axis=0).round(3)
                    d[field]=dict(med=p[0].tolist(),p90=p[1].tolist(),n=len(a))
            table.append(d)
        data[c]=table
    return data

S=(1920,1080)
def base_image():
    p=Image.new('RGB',S,(14,20,24))
    d=ImageDraw.Draw(p)
    def txt(x,y,s,color='#d8e2e4',size=19,b=True):
        d.text((x,y),s,anchor='lm',font=font(size,b),fill=color)
    for ox,t,ink in [(0,'기존 물리 캘리','#ffda96'),(960,'카메라별 수동 보정','#8ce9d9')]:
        txt(ox+18,30,t,ink,26)
        txt(ox+665,30,'6개 카메라  ·  기준선 끔','#9fadb6',18,False)
        txt(ox+16,452,'왼쪽 리피터   /   자차 쪽 노란선',ink,20)
        txt(ox+468,452,'왼쪽 필러   /   건너편 노란선',ink,20)
        txt(ox+468,738,'오른쪽 필러   /   흰 실선',ink,20)
        txt(ox+18,957,'노란선 가로 차이',size=18)
        txt(ox+18,990,'두 화면에서 겹치는 구간의 가운데 행  ·  640×360 기준','#9fadb6',15,False)
    d.line((8,1016,1911,1016),fill='#354248',width=1)
    for x,s,col in [(18,'전방 도색 중심',lines.CYAN),(260,'직선 연장',lines.CYAN),(465,'측면 도색 중심',lines.PINK)]:
        for j in (range(0,57,16) if x==260 else [0]):
            d.line([x+j,1049,x+j+(9 if x==260 else 58),1049],fill=col[::-1],width=3)
        txt(x+74,1049,s,col[::-1],19)
    txt(750,1049,'아래는 2배 확대  ·  양쪽 도색을 확인한 구간만 표시','#b9c5cb',17,False)
    return np.array(p)[:,:,::-1].copy()

def compose(k,views,groups,measure,paper):
    out=paper.copy()
    for i,view in enumerate(views):
        x=i*960
        out[60:432,x:x+960]=cv2.resize(view[0][110:358],(960,372))
        # Each overlay has a full, clean counterpart on top. No line affects the RGB projector.
        for j,(ox,oy,origin,patch) in enumerate([(6,474,[94,123],view[0][123:347,94:318]),
                    (460,474,[55,120],view[1][4:125,55:305]),
                    (460,760,[365,117],view[2][1:122,45:295])]):
            h,w=patch.shape[:2]
            crop=out[oy:oy+2*h,x+ox:x+ox+2*w]
            crop[:]=cv2.resize(patch,(2*w,2*h),interpolation=cv2.INTER_LINEAR)
            if measure[KEYS[j]]:
                a,b=groups[j]
                lines.mark(crop,a,b[i],np.array(origin),2)
        m=measure[LR]
        delta=f"{abs(m['middle'][i]):.1f} px" if m else "--"
        cv2.putText(out,delta,(x+278,965),0,.76,(205,239,238),2,cv2.LINE_AA)
    out[:1004,959:961]=[54,47,41]
    cv2.putText(out,f'{k/30:05.2f} s    /    HW4 #{int(SEQ[k])}',(1540,1057),0,.75,(231,233,233),1,cv2.LINE_AA)
    return out

def generate(c,preview=False,destination=OUT):
    paper=base_image()
    tmp=D/(TITLE+'.partial.mp4')
    configs=[ZERO,c]
    rows=[]
    enc=None
    selected=[44,55,79,112,136,217,256,340,497,521,590,599]
    cached=json.loads((D/'cached.json').read_text())
    if cached!=cache_signature(c):
        raise ValueError('Render source cuts again after a settings change')
    if not preview:
        enc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error',
            '-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{S[0]}x{S[1]}','-r','30',
            '-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','veryfast',
            '-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    try:
        for k in selected if preview else range(len(SEQ)):
            if preview and not (D/f'h{k:03d}.png').is_file():continue
            views=read_raw(k)
            groups=examine(k,views,configs)
            m=score(k,groups)
            rows.append(m)
            out=compose(k,views,groups,m,paper)
            if k in selected:assert cv2.imwrite(str(D/f'check{k}.png'),out)
            if preview:print(k,[np.round(m[c]['middle'],2).tolist() if m[c] else None for c in KEYS])
            if enc:enc.stdin.write(memoryview(out))
            if k%100==0:print('composed',k,flush=True)
    finally:
        if enc:
            enc.stdin.close()
            if enc.wait():raise RuntimeError('encoding failure')
    if preview:return
    result=summarize(rows)
    for key,d in result.items():print(key,d[0])
    (D/'before_after.json').write_text(json.dumps(dict(stats=result,rows=rows),default=float))
    cap=cv2.VideoCapture(str(tmp))
    count=0
    try:
        assert cap.get(5)==30 and (cap.get(3),cap.get(4))==S
        while True:
            ok,img=cap.read()
            if not ok:break
            if count in selected:
                ref=cv2.imread(str(D/f'check{count}.png'))
                assert cv2.absdiff(img,ref).mean()<4
            count+=1
    finally:cap.release()
    assert count==len(SEQ)==600
    assert source_ids()==cached['inputs']
    destination.mkdir(exist_ok=True,parents=True)
    tmp.replace(destination/(TITLE+'.mp4'))
    (destination/(TITLE+'.png')).write_bytes((D/'check112.png').read_bytes())
    profile=dict(description='Ground display correction only. Input coordinates in the fixed 640x360 chase view.',
             order=['physical','manual'],inputs=source_ids(),adjustments=cached['adjustments'],
             input_to_output={n:a.matrix().round(12).tolist() for n,a in c.items()},stats=result)
    target=Path(__file__).parent.parent if destination==OUT else destination
    (target/'manual_road_profile.json').write_text(json.dumps(profile,indent=2),encoding='utf8')
    print('Checked',count,'frames',flush=True)

def main():
    global D
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reuse',action='store_true',help='Use an existing complete raw cache for these exact settings.')
    p.add_argument('--preview',action='store_true',help='Write sample PNGs in the working cache.')
    p.add_argument('--profile',type=Path,help='Render an exported manual JSON in a separate directory.')
    p.add_argument('--output',type=Path,help='Output directory for --profile. Defaults to manual_validation/custom.')
    args=p.parse_args()
    destination=OUT
    if args.profile:
        destination=args.output or Path(__file__).parent.parent/'manual_validation'/'custom'
        if destination.resolve()==OUT.resolve():p.error('Choose a separate folder for a custom profile.')
        D=D/'custom'
        D.mkdir(exist_ok=True)
    elif args.output:p.error('Use --profile with --output.')
    c=setup(args.profile)
    if not args.reuse:cache_render(c)
    generate(c,args.preview,destination)
    if not args.preview:print(destination/(TITLE+'.mp4'))

if __name__=='__main__':main()
