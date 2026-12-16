"""Reproduce the two actual GPU renders with raw camera strips and the same zoom."""
from pathlib import Path
from functools import lru_cache
import json,subprocess,sys
from right_road import *
from clip import FIXED
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg

DEST=FIXED/'joint_fit/right_lane_20s.mp4'
BACKGROUND=(15,22,25)
ACCENT=(127,229,209)
AMBER=(251,211,136)
TEXT=(233,238,239)
SOFT=(175,194,196)
SIZE=1920,1080
MODES=['laneFusion','rightRoad']
@lru_cache(maxsize=12)
def font(size,heavy):
    return ImageFont.truetype('C:/Windows/Fonts/'+('malgunbd.ttf' if heavy else 'malgun.ttf'),size)


def label(d,x,y,s,size=20,color=TEXT,heavy=False):
    d.text((x,y),s,font=font(size,heavy),fill=color,anchor='lm')


def background():
    im=Image.new('RGB',SIZE,BACKGROUND)
    d=ImageDraw.Draw(im)
    for x,t in [(16,'전방 원본    ·    앞서 본 노면'),(656,'전방 원본    ·    현재'),(1296,'오른쪽 필러 원본    ·    현재')]:
        label(d,x,20,t,20,SOFT,True)
    label(d,16,252,'보정 전    /    기존 차선별 사진 보완',26,AMBER,True)
    label(d,976,252,'보정 후    /    오른쪽 점선과 실선 정합',26,ACCENT,True)
    for x,color in [(16,AMBER),(976,ACCENT)]:
        label(d,x,839,'오른쪽 노면 확대',20,color,True)
    label(d,633,839,'같은 후방 상공 시점  ·  640 × 360',18,SOFT)
    label(d,1444,839,'두 화면 모두 동일 위치 확대  ·  3배',18,SOFT)
    return np.asarray(im)[:,:,::-1].copy()


def video_clock(img,pos,k):
    label=f'{k/30:05.2f} s    #{SEQ[k]}'
    cv2.putText(img,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.62,SOFT[::-1],1,cv2.LINE_AA)


def compose(k,bg,previous=None):
    out=bg.copy()
    # Fixed time offset for the reference strip only. This does not choose a donor.
    ref=k-28
    for i,(j,cam) in enumerate([(ref,'front'),(k,'front'),(k,'right_pillar')]):
        start=640*i
        if j<0:
            cv2.putText(out,'--',(start+300,140),cv2.FONT_HERSHEY_SIMPLEX,.75,SOFT[::-1],1,cv2.LINE_AA)
            continue
        if i==0 and previous is not None:
            out[40:228,start:start+640]=previous.pop(j)
        else:
            out[40:228,start:start+640]=frame(j,cam)[186:374]
        if i==1 and previous is not None:previous[k]=out[40:228,start:start+640].copy()
        video_clock(out,(start+421,27),j)
    for i,mode in enumerate(MODES):
        raw=cv2.imread(str(STUDY/mode/f'{k:03}.png'))
        assert raw is not None and raw.shape==(360,640,3)
        x=i*960
        out[276:816,x:x+960]=cv2.resize(raw,(960,540),interpolation=cv2.INTER_LINEAR)
        out[861:,x:x+960]=cv2.resize(raw[171:244,320:640],(960,219),interpolation=cv2.INTER_LINEAR)
    for x in (639,1279):out[40:228,x:x+2]=BACKGROUND[::-1]
    out[276:,959:961]=BACKGROUND[::-1]
    cv2.putText(out,f'{k/30:05.2f} s    /    HW4 #{SEQ[k]}',(1580,261),cv2.FONT_HERSHEY_SIMPLEX,.74,ACCENT[::-1],2,cv2.LINE_AA)
    return out


def make():
    bg=background()
    tmp=RDIR/'movie.tmp.mp4'
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pixel_format','bgr24',
         '-video_size','1920x1080','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-threads','4',
         '-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    previous={}
    try:
        for k in range(len(SEQ)):
            img=compose(k,bg,previous)
            if k==173:cv2.imwrite(str(DEST.with_name('right_lane_577.png')),img)
            if k%150==0:print('Composed',k,flush=True)
            proc.stdin.write(memoryview(img))
    finally:
        proc.stdin.close()
        status=proc.wait()
    if status:raise RuntimeError('Video encoding failed')
    cap=cv2.VideoCapture(str(tmp))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==30 and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(SEQ)
    results={}
    for k in [0,79,122,173,210,332,451,546,599]:
        cap.set(cv2.CAP_PROP_POS_FRAMES,k);ok,im=cap.read()
        assert ok and im.shape==(1080,1920,3)
        error=[]
        for i,mode in enumerate(MODES):
            actual=im[276:816,i*960:(i+1)*960]
            expected=cv2.resize(cv2.imread(str(STUDY/mode/f'{k:03}.png')),(960,540))
            error.append(round(float(cv2.absdiff(expected[:,3:-3],actual[:,3:-3]).mean()),3))
        assert max(error)<4.5,(k,error)
        results[k]=error
    cap.release()
    tmp.replace(DEST)
    (RDIR/'movie.json').write_text(json.dumps(results,indent=2))
    print('Verified',DEST.name,DEST.stat().st_size,'bytes',results)


if __name__=='__main__':
    if '--still' in sys.argv:
        im=compose(173,background())
        cv2.imwrite(str(RDIR/'check.jpg'),cv2.resize(im,(1280,720),interpolation=cv2.INTER_AREA))
    else:make()
