"""Render six concurrent source cutouts and compare the independent four-camera preset."""
from pillar_manual_alignment import (ManualCuts,RegisteredFloor,ORDER,MODELS,OUT,D,SEQ,LR,LP,RP,
    HAND,Adjust,cv2,labels,open_sources,source_ids,setup,Image,ImageDraw,font,np,json,
    subprocess,imageio_ffmpeg,asdict,sample)
from right_repeater_alignment import V,RR,PRESETS,zoom,join
from pathlib import Path
import argparse,hashlib

PROFILE=V/'right_repeater_profile.json'
VIDEO=OUT/'combined_road_20s.mp4'
REPORT=V/'combined_road.json'
CHECK=D/'combined'
CHECK.mkdir(exist_ok=True)
SIZE=(1920,924)
EXAMPLES=(37,44,112,217,340,413,497,507,599)
start=108
def load_config():
    cfg=setup(PROFILE)
    assert cfg=={LR:HAND[LR],LP:HAND[LP],RP:PRESETS['first'][0],RR:PRESETS['first'][1]}
    assert set(ORDER)-cfg.keys()=={'back','front'} and len(SEQ)==600
    return cfg

def template():
    out=Image.new('RGB',SIZE,(14,21,25))
    draw=ImageDraw.Draw(out)
    def text(x,y,s,size=18,color='#c2d0d2',bold=False):
        draw.text((x,y),s,font=font(size,bold),fill=color,anchor='lm')
    for x,ttl,col in ((0,'보정 전   /   기존 물리 캘리','#ffdb98'),(960,'통합 보정 후   /   좌우 필러와 리피터','#89ebd8')):
        text(x+16,30,ttl,24,col,True)
        text(x+748,31,'6개 카메라  ·  같은 시각',17)
        text(x+14,461,'왼쪽   /   전체 화면에서 확대',19,col,True)
        text(x+496,461,'오른쪽   /   필러와 리피터 범위 확장',19,col,True)
    text(18,896,'전방과 후방 고정     ·     오른쪽 필러 1차 설정     ·     검은 영역은 비워 둠',18)
    text(1055,896,'640 × 360     /     30 fps',18)
    return np.array(out)[:,:,::-1].copy()

def compose(k,pics,views,cfg,base):
    out=base.copy()
    mask=cv2.dilate((labels(k,RP)==6).astype('u1'),np.ones((5,5),'u1'))
    rect=(340,160,238,190)
    for ix,(img,_,counts) in enumerate(views):
        x=ix*960
        out[58:436,x:x+960]=cv2.resize(img[start:],(960,378))
        out[484:864,x:x+476]=cv2.resize(img[151:341,40:278],(476,380))
        a=cfg if ix else {}
        pillar=zoom(pics[RP],RP,a.get(RP,Adjust()),rect,mask)
        repeater=zoom(pics[RR],RR,a.get(RR,Adjust()),rect)
        merged=join(pillar,repeater,270-rect[1])
        out[484:864,x+484:x+960]=cv2.resize(merged,(476,380))
        for xx,sgn in ((x+484,1),(x+959,-1)):
            cv2.fillConvexPoly(out,np.int32([[xx,699],[xx,709],[xx+sgn*8,704]]),(227,216,186))
    out[:867,959:961]=[53,49,43]
    cv2.putText(out,f'{k/30:05.2f} s     /     HW4 #{int(SEQ[k])}',(1555,905),0,.71,(233,238,231),1,cv2.LINE_AA)
    return out

def run(preview):
    cfg=load_config()
    ids=source_ids()
    driving=RegisteredFloor()
    readers={} if preview else open_sources()
    enc=None
    tmp=CHECK/'combined.partial.mp4'
    base=template()
    counts=[]
    # Keep a sparse native reference for testing the actual WebGL shader on all 600 ticks.
    refs=[]
    try:
        tool=ManualCuts(driving.drive,[cfg])
        if not preview:
            enc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y',
                '-f','rawvideo','-pix_fmt','bgr24','-s','1920x924','-r','30','-i','pipe:0','-an',
                '-c:v','libx264','-threads','4','-preset','veryfast','-crf','14','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
        for k,s in enumerate(SEQ):
            if preview and k not in (44,112,340,497):continue
            pics=sample(k) if preview else {c:r.read(int(s)) for c,r in readers.items()}
            views=tool.render(k,pics,sides=(0,1))
            assert all(v[0].shape==(360,640,3) for v in views)
            assert np.array_equal(views[0][0][:start],views[1][0][:start])
            counts.append([a[2] for a in views])
            refs.append(np.stack([a[0][start+5::10,5::10] for a in views]))
            frame=compose(k,pics,views,cfg,base)
            if k in EXAMPLES:
                assert cv2.imwrite(str(CHECK/f'combined_{k}.png'),frame)
            if enc:enc.stdin.write(memoryview(frame))
            if k%100==0:print('projected',k,flush=True)
    finally:
        for r in readers.values():r.cap.release()
        driving.close()
        if enc:
            enc.stdin.close()
            if enc.wait():raise RuntimeError('ffmpeg encoding failed')
    if preview:return
    assert ids==source_ids() and load_config()==cfg
    c=np.asarray(counts)
    assert c.shape==(600,2,6) and np.all(c[:,:,0]==c[:,0:1,0])
    cap=cv2.VideoCapture(str(tmp))
    try:
        assert tuple(cap.get(i) for i in (3,4,5,7))==(*SIZE,30,600)
        for k in range(600):
            ok,img=cap.read()
            assert ok,k
            if k in EXAMPLES:assert cv2.absdiff(img,cv2.imread(str(CHECK/f'combined_{k}.png'))).mean()<4
        assert not cap.read()[0]
    finally:cap.release()
    np.stack(refs).tofile(CHECK/'native.bgr')
    tmp.replace(VIDEO)
    report=dict(inputs=ids,profile=PROFILE.name,settings={k:asdict(a) for k,a in cfg.items()},
        hz=30,seq=SEQ.tolist(),camera_order=ORDER,panels=['physical','combined'],
        frames_with_visible_pixels=(c>0).sum(0).tolist(),mean_visible_area_px=c.mean(0).round(1).tolist(),
        total_mean_area_px=c.sum(2).mean(0).round(1).tolist(),visible_pixels_by_frame=c.tolist(),
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (PROFILE,VIDEO)})
    REPORT.write_text(json.dumps(report,separators=(',',':')),encoding='utf8')
    print(VIDEO,'checked',len(counts),report['frames_with_visible_pixels'],report['total_mean_area_px'])
def check_webgl():
    a=json.loads(REPORT.read_text(encoding='utf8'))
    assert a['inputs']==source_ids() and a['seq']==SEQ.tolist()
    assert a['settings']=={c:asdict(t) for c,t in load_config().items()}
    for file in (PROFILE,VIDEO):
        assert a['sha256'][file.name]==hashlib.sha256(file.read_bytes()).hexdigest()
    ref,gpu=[np.fromfile(CHECK/(s+'.bgr'),dtype='u1').reshape(600,2,25,64,3).astype('i2')
             for s in ('native','gpu')]
    from compare_projection_cuts import BG
    visible=np.any(ref!=BG,axis=-1)
    drawn=np.any(abs(gpu-BG)>1,axis=-1)
    err=abs(ref-gpu).mean(axis=-1)
    a['gpu_comparison']={}
    for i,side in enumerate(a['panels']):
        keep=(visible&drawn)[:,i]
        mismatch=float((visible!=drawn)[:,i].mean()*100)
        assert np.all(keep.sum((1,2))>0)
        worst=float(((err[:,i]*keep).sum((1,2))/keep.sum((1,2))).max())
        result=dict(frames=len(keep),pixels=int(keep.sum()),mae=float(err[:,i][keep].mean()),
                    max_frame_mae=worst,mask_mismatch_pct=mismatch)
        print(side,result)
        assert worst<4 and mismatch<.1
        a['gpu_comparison'][side]=result
    REPORT.write_text(json.dumps(a,separators=(',',':')),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--preview',action='store_true')
    g.add_argument('--check-gpu',action='store_true')
    args=p.parse_args()
    if args.check_gpu:check_webgl()
    else:run(args.preview)
