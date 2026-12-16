"""Illustrate the right solid stripe's largest post-alignment disagreement.
Select the largest residual programmatically, then inspect prior front observations.
"""
from pillar_manual_alignment import *
from check_manual_same_station import V,AXES,POSE,ROT
from PIL import ImageFont
from check_manual_native_paint import projected
BG0='#0b1318';TEXT='#edf2f2';MUTED='#a9b6bd';ACCENT='#84e5d6'
BLUE='#60cafa';ORANGE='#efc17c';EDGE='#2a383e';CARD='#121e24'
def label(d,x,y,s,colour=TEXT,size=18,bold=False,pivot='lm'):
    d.text((x,y),s,font=font(size,bold),fill=colour,anchor=pivot)

def raw_crop(im,uv,w,h):
    H,W=im.shape[:2]
    u,v=(np.array(uv)+.5)*[W/640,H/416]-.5
    # Height ~120 of 416 original camera rows. Shift to keep the entire ROI visible.
    area=(int(round(202*W/640)),int(round(h/w*202*W/640)))
    x=max(0,min(round(u-area[0]/2),W-area[0]))
    y=max(0,min(round(v-area[1]/2),H-area[1]))
    disp=cv2.resize(im[y:y+area[1],x:x+area[0]],(w,h),interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(disp,cv2.COLOR_BGR2RGB)),((u+.5-x)*w/area[0],(v+.5-y)*h/area[1])

def marker(d,x,y,color):
    for r,c,w in [(12,'#101719',4),(12,color,2)]:d.ellipse([x-r,y-r,x+r,y+r],outline=c,width=w)

def example():
    data=json.loads((D/'before_after.json').read_text())
    rows=data['rows']
    best=max((r for r in rows if r[RP]),key=lambda r:abs(r[RP]['middle'][1]))
    k=best['k']
    detail=json.loads((D/'same_station.json').read_text())[RP]['cases'][str(k)]
    samples=np.array(detail['samples'])
    baseline,manual=np.array(detail['site'])
    f=np.array(detail['front_now'])
    y0=baseline[1]
    ygap=f[:,1].min()-y0
    now=100*((f[0,0]+(f[1,0]-f[0,0])*(y0-f[0,1])/(f[1,1]-f[0,1]))-baseline[0])
    t=samples[:,0].astype(int)
    drift=100*(samples[:,3]-baseline[0])
    spread=np.ptp(np.percentile(drift,[10,90]))
    source=np.load(V/'white_observations.npz')['obs']
    src=source[source[:,1]==0]
    times=src[:,0].astype(int)
    g=ground(MODELS['front'],src[:,2:4])
    xy=(np.einsum('nij,nj->ni',ROT[times],g)+POSE[times,:2])@AXES.T
    bins=[]
    for win in (.20,.30,.4,.5,.6):
        good=(abs(xy[:,1]-y0)<=win)&(times<k)
        idx=np.unique(times[good])
        a=np.array([np.median(xy[good&(times==j),0])-baseline[0] for j in idx])*100
        bins.append([win,len(idx),float(np.ptp(np.percentile(a,[10,90]))),float(np.median(a))])
    (D/'window_check.json').write_text(json.dumps(bins))
    print('station, forward gap, stripe displacement, spread',baseline,ygap,now,spread)
    print(bins)
    w,h=1536,1056
    img=Image.new('RGB',(w,h),BG0)
    d=ImageDraw.Draw(img)
    label(d,38,42,'오른쪽 흰 실선은 왜 한 번에 맞지 않을까?',TEXT,32,True)
    label(d,w-38,42,f'{k/30:.2f}초  /  HW4 #{int(SEQ[k])}',ACCENT,22,True,'rm')
    label(d,38,90,f'오른쪽 필러가 본 구간과 같은 도로 좌표를 앞서 관측한 전방 {len(t)}개 프레임에서 다시 찾았습니다. 원은 도색 중심의 관측 위치입니다.',MUTED,19)
    # A shot near either sensor edge is still shown in the correct crop.
    readers=open_sources()
    try:
        q=[(int(t[i]),samples[i,1:3],'front') for i in [0,len(t)//2,len(t)-1]]
        q.append((k,detail['sensor'],RP))
        for i,(idx,uv,c) in enumerate(q):
            im=readers[c].read_native(int(SEQ[idx]))
            x=38+368*i
            clr=ACCENT if c==RP else BLUE
            label(d,x,139,('오른쪽 필러' if c==RP else '이전 전방')+f'   {idx/30:.2f}초',clr,19,True)
            tile,pt=raw_crop(im,uv,355,204)
            img.paste(tile,(x,165))
            marker(d,x+pt[0],165+pt[1],clr)
    finally:
        for r in readers.values():r.cap.release()
    d.rounded_rectangle((38,396,w-38,790),12,fill=CARD)
    label(d,62,431,'전방에서 투영한 가로 위치',TEXT,23,True)
    label(d,62,467,'기존 오른쪽 필러가 바라본 위치를 0cm로 두었습니다. 오른쪽이 + 방향입니다.',MUTED,16)
    l,r,top,bottom=112,978,510,727
    def sx(k1):return l+(k1-t.min())/np.ptp(t)*(r-l)
    def sy(y):return top+(50-y)/90*(bottom-top)
    for j in [-40,-20,0,20,40]:
        d.line([l,sy(j),r,sy(j)],fill='#8999a2' if j==0 else EDGE,width=1)
        label(d,l-15,sy(j),str(j),MUTED,16,False,'rm')
    for k1 in np.linspace(min(t),max(t),4):
        d.line([sx(k1),top,sx(k1),bottom],fill=EDGE)
        label(d,sx(k1),bottom+24,f'{k1/30:.2f}초',MUTED,16,False,'mm')
    for k1,value in zip(t,drift):
        x,y=sx(k1),sy(value)
        d.ellipse((x-4.7,y-4.7,x+4.7,y+4.7),fill=BLUE)
    after=(manual[0]-baseline[0])*100
    for x in range(l,r,14):d.line([x,sy(after),x+7,sy(after)],fill=ACCENT,width=2)
    d.line((1021,421,1021,759),fill=EDGE,width=2)
    label(d,1055,446,'전방 관측값의 10~90백분위 폭',MUTED,18,True)
    label(d,1055,502,f'{spread:.1f} cm',BLUE,39,True)
    label(d,1055,554,'파란 점 한 개가 전방 사진 한 장입니다.',TEXT,17)
    label(d,1055,597,f'점선은 수동 보정한 필러 위치  {after:+.1f} cm',ACCENT,17,True)
    label(d,1055,651,'현재 전방에서 관측한 실선은 이 지점보다',MUTED,17)
    label(d,1055,684,f'약 {ygap:.1f}m 앞에서 시작합니다. 그 선을 뒤로',MUTED,17)
    label(d,1055,717,'곧게 연장하면 아래의 차이가 나타납니다.',MUTED,17)
    for i,caption in enumerate(['기존 물리 캘리','카메라별 수동 보정']):
        delta=abs(best[RP]['middle'][i])
        xx=38+i*738
        label(d,xx,830,f'{caption}   ·   전방 연장선과의 세로 차이 {delta:.1f}px',ACCENT if i else ORANGE,20,True)
        raw=read_raw(k)[i][2]
        a,b,_=best[RP]['segments']
        def ln(vals):return lines.Line(*vals,True)
        # The same crop contains the two ends of the extrapolated line and both measured intervals.
        pane=cv2.resize(raw[6:133,60:260],(400,254))
        lines.mark(pane,ln(a),ln(best[RP]['segments'][1+i]),np.array([380,122]),2)
        tile=cv2.resize(pane,(234,149),interpolation=cv2.INTER_AREA)
        img.paste(Image.fromarray(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB)),(xx,858))
        label(d,xx+253,890,'청록색은 전방 실선의 중심과 연장선',BLUE,17)
        label(d,xx+253,924,'분홍색은 필러에서 관측한 실선의 중심','#ff89c1',17)
        label(d,xx+253,967,'측정 기준은 640×360 상공뷰입니다.',MUTED,16)
    label(d,38,1031,f'COLMAP 궤적의 진행 방향 좌표 {y0:.1f}m ±0.4m에서 관측한 결과입니다. 선은 길게 이어지므로 동일한 도색 픽셀을 보장하지 않으며, 현장 실측과는 차이가 있습니다.',MUTED,16)
    img.save(V/'right_check.png')
if __name__=='__main__':example()
