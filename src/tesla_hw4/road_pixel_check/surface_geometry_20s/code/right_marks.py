"""Localise paint in calibrated camera samples, preserving real paint gaps."""
import pickle
from right_road import DX,DY,XMIN,YMIN,np,cv2,rectified,RDIR,SEQ


def segments(bev):
    gray=cv2.cvtColor(bev[:,:,:3],cv2.COLOR_BGR2GRAY).astype('f')
    gray=cv2.GaussianBlur(gray,(3,3),.62)
    edge=bev[:,:,4]
    surface=(bev[:,:,3]==6)&(edge>4)
    surface=cv2.erode(surface.astype('u1'),np.ones((3,3),'u1')).astype(bool)
    c=8
    score=gray-np.maximum(np.roll(gray,c,axis=1),np.roll(gray,-c,axis=1))
    # A dark crack with light asphalt adjacent to it is not white paint.
    disp=bev[:,:,:3].max(axis=2)-bev[:,:,:3].min(axis=2)
    mask=(score>8.)&(gray>122.)&(disp<39)&surface
    mask[:,:c]=mask[:,-c:]=False
    # Small along-stripe interruptions only. Never extend across a full missing mark.
    closed=cv2.morphologyEx(mask.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,1),'u1'))
    count,index,stat,_=cv2.connectedComponentsWithStats(closed,8)
    pieces=[]
    for n in range(1,count):
        x,y,w,h,a=stat[n]
        if h<6 or a<10 or w*DX>.5+h*DY*.30:continue
        sub=np.s_[y:y+h,x:x+w]
        inside=(index[sub]==n)&mask[sub]
        wt=inside*np.clip(score[sub]-4,0,55)
        sums=wt.sum(1)
        valid=(sums>6.)&(inside.sum(1)<=10)
        if valid.sum()<6:continue
        r=np.nonzero(valid)[0]
        xx=(wt[valid]@np.arange(w))/sums[valid]
        xx=(xx+x)*DX+XMIN
        yy=(r+y)*DY+YMIN
        fit=np.polyfit(yy,xx,1)
        if abs(fit[0])>.32 or np.median(abs(np.polyval(fit,yy)-xx))>.115:continue
        pieces.append(np.c_[xx,yy,(inside*score[sub]).max(1)[valid],inside.sum(1)[valid]*DX])
    return pieces


def marks(rebuild=False):
    path=RDIR/'marks.pkl'
    if path.is_file() and not rebuild:return pickle.loads(path.read_bytes())
    src=rectified()
    rows=[[segments(src[k,j]) for j in range(2)] for k in range(len(SEQ))]
    path.write_bytes(pickle.dumps(rows,protocol=5))
    return rows


if __name__=='__main__':
    src=marks(True)
    for k in [58,106,173,262,341,400,446,490,526,575]:
        print(k,*[[(round(float(np.median(p[:,0])),2),round(float(p[0,1]),1),round(float(p[-1,1]),1),round(float(np.median(p[:,2])))) for p in group if np.ptp(p[:,1])>.52][:8] for group in src[k]])
