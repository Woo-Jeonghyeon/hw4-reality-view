"""Compare independently sampled right-side ground paint with the pinned 20 s rig.
Only this diagnostic modifies the right repeater's ground coordinates.
"""
from pillar_manual_alignment import *
from check_manual_alignment import POSE,ROT,AXES
from compare_projection_cuts import bounds
from scipy.ndimage import gaussian_filter1d
RR='right_repeater'
V=Path(__file__).parent.parent/'manual_validation'
B=D/'rr'
B.mkdir(exist_ok=True)
def metric_grid(x,y,cam):
    xx,yy=np.meshgrid(x,y)
    uv,z=project(MODELS[cam],np.stack([xx,yy,np.zeros_like(xx)],axis=-1))
    u,v=uv.transpose(2,0,1)
    ok=(z>.2)&(u>10)&(u<630)&(v>200)&(v<409)
    if cam==RR:ok&=u<591
    return np.where(ok[...,None],uv,-10).astype('f')
def metric_view(im,grid):
    h,w=im.shape[:2]
    return cv2.remap(im,(grid+.5)*np.float32([w/640,h/416])-.5,None,cv2.INTER_LINEAR)
def cache():
    grids={RR:metric_grid(np.arange(.4,6.6,.0125),np.arange(1.6,-5.41,-.0125),RR),
           RP:metric_grid(np.arange(2.,7.2,.0125),np.arange(5.,-3.,-.0125),RP),
           'front':metric_grid(np.arange(.2,6.4,.025),np.arange(26.,6.,-.025),'front')}
    readers=open_sources()
    for cam in (RR,RP,'front'):
        print(cam,flush=True)
        grid=grids[cam]
        np.save(B/(cam+'_grid.npy'),grid)
        luma=np.lib.format.open_memmap(B/(cam+'.npy'),mode='w+',dtype='uint8',shape=(600,*grid.shape[:2]))
        for k,s in enumerate(SEQ):
            raw=readers[cam].read_native(int(s))
            view=metric_view(raw,grid)
            luma[k]=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)
            if k in (25,37,44,112,165,217,340,402,416,435,451,520,539,578):
                cv2.imwrite(str(B/f'{cam}{k}.jpg'),view)
                if cam==RR:cv2.imwrite(str(B/f'raw{k}.jpg'),cv2.resize(raw,(640,416)))
        luma.flush()
        readers[cam].cap.release()
    for a in readers.values():a.cap.release()
    (B/'source.json').write_text(json.dumps(dict(sources=source_ids(),seq=SEQ.tolist())))

SPECS={'front':(.2,26,40),RP:(2.,5.,80),RR:(.4,1.6,80)}
def detections(img,cam):
    # White stripes brighter than asphalt on BOTH sides, reject crop edges.
    x0,y0,p=SPECS[cam]
    z=cv2.GaussianBlur(img,(5,5),1.1).astype('f')
    offset=round(.34*p)
    contrast=z-np.maximum(np.roll(z,offset,1),np.roll(z,-offset,1))
    reliable=cv2.erode((img>10).astype('u1'),np.ones((7,2*offset+1),'u1'),borderType=0,borderValue=0)
    mask=((contrast>(10 if cam=='front' else 13))&(z>102)&(reliable>0)).astype('u1')
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,3),'u1'))
    n,lab,st,ct=cv2.connectedComponentsWithStats(mask)
    for i in np.flatnonzero(st[:,4]>.037*p*p):
        if not i:continue
        x,y,w,h,n=st[i]
        if h<.55*p or h>3.7*p or w>.9*p or y<3 or y+h>len(z)-3:continue
        yy,xx=np.nonzero(lab[y:y+h,x:x+w]==i)
        m,b=np.polyfit(yy,xx,1)
        if abs(m)>.23:continue
        width=np.percentile(xx-yy*m,[2,98]);width=(width[1]-width[0]+1)/p
        X=x0+(x+b+.5*(h-1)*m)/p
        Y=y0-(y+(h-1)*.5)/p
        if n/(h*p*width)<.575 or np.median(contrast[yy+y,xx+x])<14:continue
        if cam!='front' and not (reliable[max(0,y-4),x+w//2] and reliable[min(len(z)-1,y+h+3),x+w//2]):continue
        if .69<h/p<1.65 and .17<width<.48:kind=1
        elif 2.15<h/p<3.61 and .085<width<.262:kind=2
        else:continue
        yield [X,Y,h/p,width,m,kind]
def detect():
    for cam in SPECS:
        img=np.load(B/(cam+'.npy'),mmap_mode='r')
        tab=np.array([[k,*a] for k,im in enumerate(img) for a in detections(im,cam)])
        np.save(B/(cam+'_obs.npy'),tab)
        for kind in (1,2):
            s=tab[tab[:,6]==kind]
            print(cam,kind,len(s),np.percentile(s[:,1:5],[10,50,90],0).round(2) if len(s) else '-',flush=True)
def from_cam(cam,adj=Adjust(),kind=1):
    a=np.load(B/(cam+'_obs.npy'))
    a=a[a[:,6]==kind]
    loc=apply_h(a[:,1:3],GI@adj.matrix()@G)
    k=a[:,0].astype(int)
    w=(np.einsum('nij,nj->ni',ROT[k],loc)+POSE[k,:2])@AXES.T
    return np.column_stack([k,a[:,1:6],w])
def tracks(cam,kind):
    a=from_cam(cam,kind=kind)
    groups=[]
    for r in a:
        cand=[(np.linalg.norm(r[6:]-group[-1][6:]),i) for i,group in enumerate(groups) if 0<r[0]-group[-1][0]<6]
        if cand and min(cand)[0]<.95:groups[min(cand)[1]].append(r)
        else:groups.append([r])
    return [np.array(g) for g in groups if len(g)>=2]
def pairs(kind):
    cam=RP if kind==1 else 'front'
    base=tracks(cam,kind);repeat=tracks(RR,kind)
    res=[]
    for j,b in enumerate(repeat):
        if kind==1 and np.median(b[:,1])<2.75:continue
        if kind==2 and np.median(b[:,1])>3.5:continue
        def choice(i,a):
            dist=np.linalg.norm(np.median(a[:,6:],0)-np.median(b[:,6:],0))
            return (dist,i)
        opts=sorted(choice(i,a) for i,a in enumerate(base) if (np.median(a[:,0])<np.median(b[:,0])) and (kind==1 or len(a)>=3))
        if not opts or opts[0][0]>(1.5 if kind==1 else 2.4):continue
        if len(opts)>1 and opts[1][0]-opts[0][0]<.4:continue
        dist,i=opts[0]
        res.append((i,j,dist))
    used=set()
    for i,j,d in sorted(res,key=lambda t:t[2]):
        if i in used:continue
        yield i,base[i],repeat[j]
        used.add(i)
def world_at(obs,a):
    k=obs[:,0].astype(int)
    loc=apply_h(obs[:,1:3],GI@a.matrix()@G)
    return (np.einsum('nij,nj->ni',ROT[k],loc)+POSE[k,:2])@AXES.T
def delta(t,side=Adjust(),rep=Adjust()):
    return np.median(world_at(t[1],side),0)-np.median(world_at(t[2],rep),0)
def info():
    for kind in (1,2):
        data=sorted(pairs(kind),key=lambda r:r[2][0,0])
        print('pairs',kind,len(data))
        np.set_printoptions(suppress=True,linewidth=130)
        q=np.array([[i,a[0,0],a[-1,0],b[0,0],b[-1,0],np.median(b[:,1]),np.median(b[:,2]),*delta((i,a,b)),*delta((i,a,b),HAND[RP])] for i,a,b in data])
        np.savetxt(B/f'pair{kind}.txt',q,fmt='%.3f')
        print(q[::max(1,len(q)//13)].round(2))

import csv
PRESETS={
    'physical':(Adjust(pivot=200,x0=540),Adjust(east=.21,north=.70,pivot=270,x0=480,width=1.08,slope=-.10)),
    'first':(Adjust(dx=-6,dy=-3,pivot=200,x0=540),Adjust(east=.12,north=.84,pivot=270,x0=480,width=1.06,slope=-.085)),
    'recent':(HAND[RP],Adjust(east=.02,north=.43,pivot=270,x0=480,width=1.06,slope=-.07))
}
ASSET=OUT/'manual_road'/'repeater.js'
MOVIE=OUT/'right_repeater_20s.mp4'
def marks():
    out={}
    with (V/'right_endpoints.csv').open() as f:
        for r in csv.DictReader(f):
            k=int(r['k'])
            assert int(SEQ[k])==int(r['seq']) and k not in out
            e=dict(seq=int(SEQ[k]),name=r['name'].split('_')[0])
            for c,code in [(RP,'rp'),(RR,'rr')]:
                uv=np.array([[float(r[code+'_u']),float(r[code+'_v'])]])
                p=apply_h(ground(MODELS[c],uv),G)
                e[code]=p[0].tolist()
                e[code+'_uv']=uv[0].tolist()
            out[k]=e
    assert len(out)==17
    return out
def shifts(marks,pa,ra):
    p=np.array([r['rp'] for r in marks.values()])
    q=np.array([r['rr'] for r in marks.values()])
    return np.linalg.norm(apply_h(p,pa.matrix())[:,None]-np.stack([q,apply_h(q,ra.matrix())],axis=1),axis=2)
def measures():
    from verify_overlap_native import check,paths
    md=marks()
    configs={k:{RP:asdict(p),RR:asdict(r)} for k,(p,r) in PRESETS.items()}
    ASSET.write_text('window.hw4Repeater='+json.dumps(dict(inputs=source_ids(),points=md,profiles=configs),separators=(',',':'))+';\n',encoding='ascii')
    outer=list(pairs(1))
    inner=list(pairs(2))
    ids=json.loads((B/'source.json').read_text())
    assert ids['sources']==source_ids() and ids['seq']==SEQ.tolist()
    rep=dict(inputs=source_ids(),presets=configs,measurements={},observations=md,
        order=['repeater_raw','repeater_adjusted'],information='Fixed road adjustments. Same run used for choice and evaluation. No surveyed truth.')
    def summary(a):
        return dict(n=len(a),median=np.median(a,axis=0).round(3).tolist(),p90=np.percentile(a,90,axis=0).round(3).tolist(),
                    improved=int(np.sum(a[:,1]<a[:,0])))
    def mval(k):
        return next(v['seq'] for key,v in md.items() if key==k)
    for name,(anchor,correction) in PRESETS.items():
        def distance(group,f):
            q=np.array([[np.linalg.norm(delta(t,f,r))*100 for r in (Adjust(),correction)] for t in group])
            return summary(q)
        diff=shifts(md,anchor,correction)
        d=dict(same_frame_px=summary(diff),crosswalk_px=diff[0].round(3).tolist(),
            all_px=diff.round(4).tolist(),outer_cm=distance(outer,anchor),near_cm=distance(inner,Adjust()))
        for tag in ['all','held']:
            a=np.loadtxt(paths(tag)[1],delimiter=',',ndmin=2)
            b=check(a,1,{RP:anchor,RR:correction})['strict']
            d['texture_'+tag+'_physical_vs_adjusted']=b
        d['outer_by_5s_cm']=[distance(sel,anchor) if sel else None for sel in
                [[t for t in outer if k<=np.median(t[2][:,0])<k+150] for k in range(0,600,150)]]
        rep['measurements'][name]=d
        print(name,d['same_frame_px'],d['outer_cm'],d['near_cm'],d['crosswalk_px'])
    # Keep the actual associations in the validation output so the 62 matches can be inspected.
    rep['tracks']={n:[dict(id=int(i),before=a[:,:4].round(5).tolist(),repeater=b[:,:4].round(5).tolist())
                       for i,a,b in t] for n,t in [('pillar_to_rr',outer),('front_to_rr',inner)]}
    (V/'right_repeater_checks.json').write_text(json.dumps(rep,separators=(',',':'),allow_nan=False),encoding='utf8')

from manual_right_diagnostic import label,marker,TEXT,ACCENT,MUTED,ORANGE,BG0,Image,ImageDraw
CY='#23e0ff'
MG='#ff75b4'
def stamp(d,x,y,t,col=TEXT,n=20):
    label(d,x,y,t,col,n,True)
@lru_cache(maxsize=12)
def grid_for(cam,adj,rect):
    l,t,w,h=rect
    y,x=np.indices((h,w),dtype=float)
    pt=apply_h(np.dstack([x+l,y+t]),GI@np.linalg.inv(adj.matrix()))
    uv,z=project(MODELS[cam],np.dstack([pt,np.zeros_like(x)]))
    u,v=uv.transpose(2,0,1)
    if cam==RR:
        mask=(u>14)&(u<588)&(v>248)&(v<405)&(z>.25)&(np.linalg.norm(pt,axis=2)<7.2)
    else:
        mask=(u>8)&(u<631)&(v>202)&(v<405)&(z>1.2)
    return uv.astype('f'),mask
def zoom(pic,cam,adj,rect,mask=None):
    grid,valid=grid_for(cam,adj,rect)
    sample=cv2.remap(pic,grid,None,cv2.INTER_LINEAR)
    if mask is not None:valid=valid&(cv2.remap(mask,grid,None,cv2.INTER_NEAREST)>0)
    return sample,valid
def join(left,right,cut):
    rgb,ok=left;other,both=right
    y=np.arange(len(rgb))[:,None]
    out=np.full_like(rgb,BG)
    out[ok]=rgb[ok]
    pick=both&(~ok|(y>=cut))
    out[pick]=other[pick]
    return out
SEAM=(335,222,248,126)
TOP=(338,123,300,110)
W,H=1536,1060
@lru_cache(maxsize=1)
def backdrop():
    out=Image.new('RGB',(W,H),BG0)
    d=ImageDraw.Draw(out)
    stamp(d,16,26,'오른쪽 필러와 리피터  /  동일 시각 원본',TEXT,24)
    for x,s,t,b,col in [(16,'오른쪽 필러','리피터 보정 전','전방 + 오른쪽 필러  /  1차 설정',ORANGE),
                        (776,'오른쪽 리피터','리피터 보정 후','전방 + 오른쪽 필러  /  직전 설정',ACCENT)]:
        stamp(d,x+4,310,t,col,21)
        label(d,x+732,310,'필러는 양쪽 모두 1차 설정',MUTED,16,False,'rm')
        stamp(d,x+4,776,b,col,21)
    label(d,16,736,'동그라미가 있는 장면은 두 원본에서 같은 도색 지점을 직접 짚은 경우입니다.',MUTED,16)
    return out
def render(k,imgs,marks):
    out=backdrop().copy();d=ImageDraw.Draw(out)
    label(d,1516,26,f'{k/30:05.2f}초    /    HW4  #{int(SEQ[k])}',TEXT,21,True,'rm')
    anchor,rr=PRESETS['first']
    row=marks.get(k)
    def pane(pic,x,y,h):
        a=cv2.resize(pic,(744,h),interpolation=cv2.INTER_LINEAR)
        out.paste(Image.fromarray(a[:,:,::-1]),(x,y))
    masks={cam:cv2.dilate((labels(k,cam)==6).astype('u1'),np.ones((5,5),'u1')) for cam in ['front',RP]}
    pillar=zoom(imgs[RP],RP,anchor,SEAM,masks[RP])
    front=zoom(imgs['front'],'front',Adjust(),TOP,masks['front'])
    for i,(xx,cam,code,s,ink) in enumerate([(16,RP,'rp','오른쪽 필러',CY),(776,RR,'rr','오른쪽 리피터',MG)]):
        pane(imgs[cam][206:406],xx,51,232)
        d.rounded_rectangle((xx+7,58,xx+158,90),6,fill='#111b20')
        stamp(d,xx+17,74,s,ink,17)
        if row:
            u,v=row[code+'_uv']
            marker(d,xx+(u+.5)*744/640,51+(v+.5-206)*232/200,ink)
        rep=zoom(imgs[RR],RR,rr if i else Adjust(),SEAM)
        seam=join(pillar,rep,270-SEAM[1])
        pane(seam,xx,333,378)
        y=333+3*(270-SEAM[1])
        for side,sgn in [(xx,1),(xx+743,-1)]:
            d.polygon([(side,y-6),(side+sgn*9,y),(side,y+6)],fill='#bbe1e9')
        if row:
            p=apply_h(np.array(row['rp']),anchor.matrix())
            q=apply_h(np.array(row['rr']),(rr if i else Adjust()).matrix())
            def coord(p):return xx+(p[0]-SEAM[0]+.5)*3,333+(p[1]-SEAM[1]+.5)*3
            x1,y1=coord(p);x2,y2=coord(q)
            d.line((x1,y1,x2,y2),fill='white',width=2)
            for x,y,r,col in [(x1,y1,12,CY),(x2,y2,7,MG)]:
                d.ellipse([x-r,y-r,x+r,y+r],outline=BG0,width=4)
                d.ellipse([x-r,y-r,x+r,y+r],outline=col,width=2)
            d.rounded_rectangle((xx+602,345,xx+730,384),7,fill='#0c151a')
            label(d,xx+666,364,f'{np.linalg.norm(q-p):.1f} px',TEXT,20,True,'mm')
        rp=zoom(imgs[RP],RP,HAND[RP] if i else anchor,TOP,masks[RP])
        pane(join(front,rp,TOP[3]+1),xx,793,264)
    if row:
        s={'dash':'점선 끝','arrow':'화살표 끝','cross':'횡단보도 모서리'}[row['name']]
        label(d,1518,736,s+'   ·   640×360 기준',TEXT,17,True,'rm')
    return np.array(out)[:,:,::-1].copy()
def movie(preview=False):
    md=marks()
    readers=open_sources()
    enc=None
    tmp=B/'right_repeater.partial.mp4'
    if not preview:
        enc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error',
              '-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30',
              '-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','veryfast',
              '-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    samples=[37,112,217,402,413,423,507,521,578]
    try:
        for k in samples if preview else range(len(SEQ)):
            imgs={c:readers[c].read(int(SEQ[k])) for c in ('front',RP,RR)}
            img=render(k,imgs,md)
            if k in samples:assert cv2.imwrite(str(B/f'rr{k}.png'),img)
            if enc:enc.stdin.write(memoryview(img))
            if k%100==0:print('frames',k,flush=True)
    finally:
        for r in readers.values():r.cap.release()
        if enc:
            enc.stdin.close()
            if enc.wait():raise RuntimeError('encoding failed')
    if not preview:
        cap=cv2.VideoCapture(str(tmp))
        assert (cap.get(3),cap.get(4),cap.get(5),cap.get(7))==(W,H,30,600)
        n=0
        while True:
            ok,im=cap.read()
            if not ok:break
            if n in samples:assert cv2.absdiff(im,cv2.imread(str(B/f'rr{n}.png'))).mean()<4
            n+=1
        cap.release()
        assert n==600
        tmp.replace(MOVIE)
        print('Checked',n,MOVIE)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    p.add_argument('--detect',action='store_true',help='Rebuild metric camera planes and find white dashes.')
    opts=p.parse_args()
    if opts.detect:
        cache();detect()
    measures()
    movie(opts.preview)
