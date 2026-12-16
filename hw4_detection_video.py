"""Camera-only review videos for the frozen 30 fps HW4 replay."""
import os
import subprocess
import argparse
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from hw4_detection_audit import D,ROOT,CAMS,NAMES,TYPES,cv2,np,timeline,image_cache,detections
O=ROOT/'00_HW4_여기서_시작/00 지금 볼 결과'
COLOR={2:'#55E8CB',7:'#FFBB60',5:'#85B5FF',3:'#F19FDB'}
LABEL={2:'승용 · SUV',7:'트럭',5:'버스',3:'이륜차'}
BG='#091117';BAR='#14222C';FG='#ECF2F6';SUB='#B0C2CE'
def rgb(c):return tuple(bytes.fromhex(c[1:])[::-1])
@lru_cache(None)
def font(size,bold=True):
    return ImageFont.truetype('malgunbd.ttf' if bold else 'malgun.ttf',size)
def text(im,x,y,t,c=FG,size=18,anchor='lm',bold=True):
    ImageDraw.Draw(im).text((x,y),t,font=font(size,bold),fill=c,anchor=anchor)
def to_bgr(im):return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)
def cvlabel(im,x,y,s,c=FG,scale=.55,weight=1,right=False):
    if right:x-=cv2.getTextSize(s,0,scale,weight)[0][0]
    cv2.putText(im,s,(x,y),0,scale,rgb(c),weight,cv2.LINE_AA)
def encode(name,w,h):
    ff=next((ROOT/'.gs_runtime/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
    return subprocess.Popen([str(ff),'-y','-nostdin','-loglevel','error','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{w}x{h}',
       '-framerate','30','-i','pipe:0','-an','-filter_threads','1','-vf','scale=out_color_matrix=bt709,format=yuv420p',
       '-c:v','libx264','-preset','veryfast','-crf','16','-threads','3','-colorspace','bt709','-color_primaries','bt709',
       '-color_trc','bt709','-g','30','-movflags','+faststart',str(name)],stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
def verify(path,size,n):
    obj=cv2.VideoCapture(str(path))
    assert obj.isOpened() and obj.get(5)==30
    cnt=0
    while True:
        ok,p=obj.read()
        if not ok:break
        assert p.shape[:2]==size
        cnt+=1
    obj.release()
    assert cnt==n
    print('verified',cnt,path.name,path.stat().st_size,flush=True)
def template(tag):
    im=Image.new('RGB',(1920,1024),BG)
    dr=ImageDraw.Draw(im)
    text(im,17,28,'HW4',COLOR[2],24)
    text(im,104,28,'6개 카메라 차량 탐지',FG,24)
    text(im,391,29,'YOLO26'+tag+'-seg',SUB,20)
    x=777
    for k in [2,7,5,3]:
        dr.rounded_rectangle((x,23,x+12,35),radius=3,fill=COLOR[k])
        text(im,x+20,28,LABEL[k],FG,17)
        x+=151 if k==2 else 99
    for index,cam in enumerate(NAMES):
        x=index%3*640;y=58+(index//3)*454
        dr.rectangle((x+1,y,x+638,y+33),fill=BAR)
        text(im,x+14,y+16,cam,FG,17)
        text(im,x+614,y+16,'개',SUB,14)
    text(im,16,993,'박스 위 숫자는 검출 신뢰도(%)',FG,17)
    text(im,318,993,'같은 차가 두 카메라에 보이면 양쪽에서 각각 집계합니다.',SUB,17,bold=False)
    text(im,1437,993,'추적 · 3D 위치 필터 적용 전',SUB,16)
    return to_bgr(im)
@lru_cache(None)
def chip(kind,percent):
    im=Image.new('RGB',(34,19),BG)
    ImageDraw.Draw(im).rectangle((0,0,2,18),fill=COLOR[kind])
    text(im,18,8,str(percent),COLOR[kind],14,'mm')
    return to_bgr(im)
def annotate(a,items):
    out=a.copy()
    h,w=a.shape[:2]
    used=np.zeros((h,w),np.uint8)
    boxes=[]
    for item in items:
        kind=item['cls'];color=rgb(COLOR[kind])
        l,t,r,b=item['box']; poly=np.array(item['poly'],np.int32)
        patch=out[t:b,l:r]
        tint=patch.copy()
        cv2.fillPoly(tint,[poly-np.int32([l,t])],color)
        cv2.addWeighted(patch,.73,tint,.27,0,patch)
        cv2.polylines(out,[poly],True,color,1,cv2.LINE_AA)
        cv2.rectangle(out,(l,t),(r-1,b-1),color,1)
        if b-t<110:used[t:b,l:r]=1
        boxes.append((l,t,r,b,kind,round(100*item['score'])))
    labels=[]
    for l,t,r,b,kind,num in sorted(boxes,key=lambda v:(v[2]-v[0])*(v[3]-v[1]),reverse=True):
        center=(l+r)//2
        x=max(1,min(w-35,center-17));y=max(2,t-20)
        found=False
        for dy in (0,22,44,66,88,110,132,154,176,198):
            for yy in (t-20-dy,b+2+dy):
                if not (1<=yy<h-20):continue
                for dx in (0,17,-17,34,-34,51,-51):
                    xx=max(1,min(w-35,center-17+dx))
                    if not used[yy-1:yy+20,xx-1:xx+35].any():
                        x,y=xx,yy;found=True;break
                if found:break
            if found:break
        used[y:y+19,x:x+34]=2
        if abs(x+17-center)>6 or y<t-24 or y>b+4:
            cv2.line(out,(center,t if y<t else b),(x+17,y+18 if y<t else y),rgb(COLOR[kind]),1,cv2.LINE_AA)
        labels.append((x,y,kind,num))
    for x,y,kind,num in labels:
        out[y:y+19,x:x+34]=chip(kind,num)
    return out
def frame(base,raw,boxes,k,s):
    out=base.copy()
    cvlabel(out,1594,38,f'{k/30:05.2f} s   /   20.00 s',FG,.67,1,True)
    cvlabel(out,1895,38,'HW4   #'+str(s),SUB,.61,1,True)
    total=0
    for j,c in enumerate(CAMS):
        n=len(boxes[c]);total+=n
        x=j%3*640;y=58+j//3*454
        cvlabel(out,x+608,y+23,str(n),COLOR[2],.54,1,True)
        out[y+34:y+450,x:x+640]=annotate(raw[j],boxes[c])
    for x in (640,1280):out[58:961,x-1:x+1]=rgb(BG)
    cvlabel(out,1898,1002,f'{total} BOXES',COLOR[2],.62,2,True)
    out[-4:,:int(1920*(k+1)/600)]=rgb(COLOR[2])
    return out

def film(tag,sample=False):
    base=template(tag);raw=image_cache();seq=timeline();data=detections(tag)
    if sample:
        for k in (37,90,194,424):cv2.imwrite(str(D/f'{tag}_{k}.png'),frame(base,raw[k],data[k],k,seq[k]))
        return
    dest=D/f'yolo26{tag}.mp4'
    p=encode(dest,1920,1024)
    try:
        for k,s in enumerate(seq):
            im=frame(base,raw[k],data[k],k,s)
            p.stdin.write(im.tobytes())
            if (k+1)%100==0:print(k+1,flush=True)
    finally:
        p.stdin.close()
        assert p.wait()==0
    verify(dest,(1024,1920),len(seq))
    number={'n':27,'s':28,'m':29}[tag]
    os.replace(dest,O/f'{number} YOLO26{tag} · 원본 6카메라 탐지 20초.mp4')

# Only the second row changes cameras. Model thresholds and inputs are fixed.
CUTS=[(0,0),(45,3),(112,2),(168,0),(216,3),(254,4),(307,2),(356,5),(388,0),(454,4),(530,2)]
def comparison_template(cam):
    im=Image.new('RGB',(1920,1024),BG)
    draw=ImageDraw.Draw(im)
    text(im,18,28,'HW4',COLOR[2],24)
    text(im,104,28,'같은 장면에서 찾은 차량',FG,23)
    text(im,429,29,'검출 신뢰도 24% 초과    /    추적 전',SUB,18)
    x=843
    for kind in [2,7,5,3]:
        draw.rounded_rectangle((x,23,x+12,35),radius=3,fill=COLOR[kind])
        text(im,x+20,28,LABEL[kind],FG,17)
        x+=150 if kind==2 else 93
    for row,idx in enumerate([1,cam]):
        for col,tag in enumerate('nsm'):
            x=640*col;y=58+454*row
            draw.rectangle((x+1,y,x+638,y+33),fill=BAR)
            text(im,x+14,y+16,'YOLO26'+tag+'-seg',COLOR[2],18)
            text(im,x+183,y+16,NAMES[idx],FG,17)
            text(im,x+613,y+16,'개',SUB,14)
    text(im,17,993,'위쪽은 전방 고정',FG,17)
    text(im,213,993,'아래쪽은 시각에 따라 카메라 전환',FG,17)
    text(im,650,993,'상자 옆 숫자는 신뢰도(%)  ·  유색 면은 차량 마스크',SUB,17,bold=False)
    text(im,1888,993,'6개 카메라 영상은 27~29번 파일에서 확인',SUB,16,'rm',False)
    return to_bgr(im)

def compare(sample=False):
    seq=timeline(); data={t:detections(t) for t in 'nsm'}
    raw=image_cache()
    templates={i:comparison_template(i) for _,i in CUTS}
    dest=D/'models_20s.mp4'
    if not sample:p=encode(dest,1920,1024)
    try:
        for k,s in enumerate(seq):
            if sample and k not in (37,90,194,270,424):continue
            cam=next(c for start,c in reversed(CUTS) if k>=start)
            out=templates[cam].copy()
            cvlabel(out,1594,38,f'{k/30:05.2f} s   /   20.00 s',FG,.67,1,True)
            cvlabel(out,1895,38,'HW4   #'+str(s),SUB,.61,1,True)
            for row,idx in enumerate([1,cam]):
                for col,tag in enumerate('nsm'):
                    x=col*640;y=58+454*row
                    boxes=data[tag][k][CAMS[idx]]
                    cvlabel(out,x+608,y+23,str(len(boxes)),COLOR[2],.54,1,True)
                    out[y+34:y+450,x:x+640]=annotate(raw[k,idx],boxes)
            for x in (640,1280):out[58:961,x-1:x+1]=rgb(BG)
            out[-4:,:int(1920*(k+1)/600)]=rgb(COLOR[2])
            if sample:cv2.imwrite(str(D/f'compare_{k}.png'),out)
            else:p.stdin.write(out.tobytes())
    finally:
        if not sample:
            p.stdin.close()
            assert p.wait()==0
    if not sample:
        verify(dest,(1024,1920),len(seq))
        os.replace(dest,O/'30 YOLO26n · s · m 같은 시각 탐지 비교 20초.mp4')

def export_review():
    """Export a synchronized, raw mosaic and per-exposure overlays for the existing viewer."""
    from hw4_detection_audit import G,json
    dest=G/'fixed_calibration/joint_fit'
    seq=timeline()
    raw=image_cache()
    assert json.loads((D/'inputs.json').read_text())==[seq,list(CAMS)]
    movie=D/'detector_inputs.mp4'
    p=encode(movie,1920,832)
    try:
        for img in raw:
            p.stdin.write(img.reshape(2,3,416,640,3).transpose(0,2,1,3,4).reshape(832,1920,3).tobytes())
    finally:
        p.stdin.close()
        assert p.wait()==0
    verify(movie,(832,1920),len(seq))
    db={'seq':seq,'cameras':NAMES,'models':{}}
    for tag in 'nsm':
        data=detections(tag)
        db['models'][tag]=[[[[item['cls'],int(round(item['score']*1000)),*item['box'],
                               *[j for pair in item['poly'] for j in pair]] for item in row[c]] for c in CAMS] for row in data]
    temp=D/'detection_boxes.js'
    temp.write_text('window.hw4DetectionBoxes='+json.dumps(db,separators=(',',':'))+';',encoding='ascii')
    os.replace(movie,dest/movie.name)
    os.replace(temp,dest/temp.name)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',default='n')
    parser.add_argument('--sample',action='store_true')
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--viewer',action='store_true')
    args=parser.parse_args()
    O.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    if args.viewer:export_review()
    elif args.compare:compare(args.sample)
    else:
        for tag in args.models:film(tag,args.sample)
