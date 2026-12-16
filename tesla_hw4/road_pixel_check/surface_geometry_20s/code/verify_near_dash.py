from near_repeater import *
p,r=PRESETS['first']
corrected=False
def local(world):
 return (world@AXES-POSE[599,:2])@ROT[599]
def world(xy):
 return (xy@ROT[599].T+POSE[599,:2])@AXES.T
np.set_printoptions(suppress=True,precision=3)
px=np.array([144.,146.])*1.08+[237,118]
loc=apply_h(px,GI)
def at(k,xy):
 return (xy@ROT[k].T+POSE[k,:2])@AXES.T
def unwrap(img,camera,xx,yy):
 return metric_view(img,metric_grid(xx,yy,camera))
def local_k(w,k):
 return (w@AXES-POSE[k,:2])@ROT[k]
xs=np.arange(.55,2.25,.01)
ys=np.arange(24.,-1.25,-.025)
f=world(loc)
readers=open_sources()
def get(k,cam):
 return readers[cam].read_native(int(SEQ[k]))
def close():
 for d in readers.values():d.cap.release()
def sampleStation(im,cam,k,station):
 v=local_k(station,k)
 if cam==RR: v=apply_h(sourceXY(v) if corrected else v, GI@np.linalg.inv(r.matrix())@G)
 uv,z=project(MODELS[cam],np.c_[v,np.zeros(len(v))])
 grid=np.where(((z>.2)&(uv[:,0]>=10)&(uv[:,0]<630)&(uv[:,1]<408))[:,None],uv,-10).astype('f')
 ref=metric_view(im,grid.reshape(-1,1,2))[:,0]
 return cv2.cvtColor(ref[None],cv2.COLOR_BGR2GRAY)[0].astype(float)
stations=np.arange(-1.15,.54,.005)
from scipy.ndimage import gaussian_filter1d
def line(im,c,k,d=0.):
 ss=f+np.stack((stations,np.full_like(stations,d)),1)
 z=sampleStation(im,c,k,ss)
 sm=gaussian_filter1d(z,3)
 lo,hi=(-.84,-.25) if c=='front' or corrected else (-.25,.22)
 base=np.median(sm[(stations<lo-.025)|(stations>hi+.025)])
 mx=np.flatnonzero((stations>lo)&(stations<hi))
 i=mx[sm[mx].argmax()]
 peak=sm[i]-base
 if peak<12 or base<25:return None
 a=np.flatnonzero(sm[:i]<base+peak/2)
 b=np.flatnonzero(sm[i:]<base+peak/2)
 if not len(a)*len(b):return None
 l,h=stations[a[-1]],stations[b[0]+i]
 return np.array([(l+h)/2,h-l,peak])
vals=[]
for k in range(582,590):
 vals.append(line(get(k,'front'),'front',k)[0])
now=get(599,RR);close()
before=line(now,RR,599)[0]
corrected=True
after=line(now,RR,599)[0]
med=np.median(vals)
def point(delta):return apply_h(local(f+[delta,0]),G)
print('cm',100*(before-med),100*(after-med),point(med),point(before),point(after))
from PIL import Image,ImageDraw
img=Image.new('RGB',(1160,336),(15,22,25))
d=ImageDraw.Draw(img)
comp=cv2.imread(str(CHECK/'near599.png'))
for i,v in enumerate((before,after)):
 x=8+i*576
 # Top row of the verified MP4 at 2x magnification.
 a=comp[46+214-108:46+338-108,640*i+272:640*i+556]
 img.paste(Image.fromarray(cv2.resize(a,(568,248))[:,:,::-1]),(x,43))
 d.text((x+4,20),('직전 통합' if not i else '전방 기준 보정 후')+f'    /    가로 차이 약 {100*abs(v-med):.0f} cm',font=font(19,True),fill='#f8fafb',anchor='lm')
 for u,color,rad in [(med,'#59e9ff',12),(v,'#ffca66',6)]:
    px,py=(point(u)-[272,214]+.5)*2+[x,43]
    for w,co in [(5,'#0b1418'),(2,color)]:d.ellipse([px-rad,py-rad,px+rad,py+rad],outline=co,width=w)
d.text((14,314),'하늘색   전방 8프레임에서 추정한 위치',fill='#59e9ff',font=font(16,True),anchor='lm')
d.text((379,314),'노란색   리피터 점선 중심',fill='#ffca66',font=font(16,True),anchor='lm')
d.text((850,314),'19.97초    /    HW4  #1090',fill='#cad3d7',font=font(16,False),anchor='lm')
img.save(OUT/'near_combined_road_20s.png')
doc=json.loads(report.read_text(encoding='utf8'))
doc['last_frame']=dict(seq=1090,front_frames=list(range(582,590)),signed_cm=np.round(100*(np.array([before,after])-med),2).tolist(),front_offsets_m=vals,uv=[point(u).tolist() for u in (med,before,after)])
report.write_text(json.dumps(doc,separators=(',',':')),encoding='utf8')
