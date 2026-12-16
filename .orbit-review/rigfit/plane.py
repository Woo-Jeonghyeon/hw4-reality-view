from render import *
from refine import repair,compact
plane_dir=exp/'planes';plane_dir.mkdir(exist_ok=True)
@lru_cache(maxsize=50)
def signal(k,c):
    rgb,sem,d=read(k,c)
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),supervision(k,c,rgb,repair(rgb,sem))[:,:,3].copy(),rgb,cv2.resize(d,(640,416))
@lru_cache(maxsize=1)
def sweep():return Module((here/'plane.cu').read_text(encoding='utf-8-sig'))
def refit(k,c):
    gray,label,rgb,d=signal(k,c)
    rng=np.random.default_rng(58+k+cams.index(c))
    # High-frequency static pixels only, with uniform spatial sampling.
    m=gray.astype('f')
    detail=np.sqrt(np.maximum(0,cv2.blur(m*m,(7,7))-cv2.blur(m,(7,7))**2))
    yr,xr=np.mgrid[5:330:2,5:635:2]
    xx=xr+rng.integers(0,2,xr.shape);yy=yr+rng.integers(0,2,yr.shape)
    sel=(label[yy,xx]==1)&(detail[yy,xx]>4)&(gray[yy,xx]>14)
    uv=np.c_[xx[sel],yy[sel]]
    if not len(uv):return np.empty((0,18),'f')
    t=np.load(loc(k,c))
    inv,conf=inverse(t['pts'],t['b'],uv,d)
    o,R=cal(k,c)
    dr=rays(c,uv);q=(dr@R)/dr[:,2,None]
    initial=1./np.clip(inv,1/160,1/3)
    samples=np.c_[uv,q,initial,conf].astype('f')
    pics=[gray];labs=[];frames=[]
    for offset in (-18,-12,-6,-3,3,6,12,18):
        j=k+offset
        if not (0<=j<600 and train(j,c)):continue
        im,s,_,_=signal(j,c);pos,rot=cal(j,c)
        frames.append(np.r_[rot.ravel(),rot@(o-pos),lens(c)])
        pics.append(im);labs.append(s)
    n=len(uv)
    out=Buf((n,4))
    sweep().sweep(n,n,Buf(samples),Buf(np.stack(pics)),Buf(np.stack(labs)),Buf(np.array(frames,'f')),len(frames),out,threads=128,blocks=n)
    z,cost,gap,agree=out.get().T
    P=o+q*z[:,None]
    dist,_=tree.query(P[:,:2])
    ok=(gap>.35)&(cost<13.)&(agree>=2.2)&(P[:,2]>.22)&(P[:,2]<40)&(dist>2.3)
    z=z[ok];color=rgb[uv[ok,1],uv[ok,0]].astype('f')/255.
    # Favor short support radii to preserve fine edges.
    size=1.12*z/K[c][0]*np.minimum(1.4,np.linalg.norm(q[ok],axis=1)**.8)
    op=np.clip(.13+.045*gap[ok]+.012*agree[ok],.14,.56)
    return np.c_[P[ok],size[:,None]*R[0],size[:,None]*R[1],color,op,cost[ok],gap[ok],agree[ok],z/initial[ok],np.full(len(z),cams.index(c))].astype('f')
def build_planes():
    start=time.monotonic();parts=[]
    todo=[(k,c) for k,c in ids() if c in ORDER and (k%6==0 or c=='front')]
    for i,(k,c) in enumerate(todo):
        f=plane_dir/f'{k:03}_{c}.npy'
        if not f.exists():np.save(f,refit(k,c))
        a=np.load(f);parts.append(a)
        if i%40==0:print(i,k,c,len(a),round(time.monotonic()-start,1),flush=True)
    p=np.vstack(parts)
    print('depth refined',len(p),'cameras',np.bincount(p[:,-1].astype(int)))
    print('abs change in depth',np.round(np.percentile(abs(1-p[:,16]),[25,50,75,90]),3))
    # For each spatial voxel, retain the sample with best multiview support.
    step=.078
    cell=np.floor(p[:,:3]/step).astype('i8')
    key=(cell[:,0]<<36)+((cell[:,1]+8000)<<18)+cell[:,2]
    rank=p[:,14]+.30*p[:,15]-.23*p[:,13]
    order=np.argsort(-rank)
    sel=order[np.unique(key[order],return_index=True)[1]]
    a=compact(p[sel,:13],.006,.075)
    print('unique',len(a))
    np.save(exp/'details.npy',a)
if __name__=='__main__':build_planes()
