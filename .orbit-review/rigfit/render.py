"""CUDA rasterizer and host verification used only for fixed-pose background fitting."""
from seeds import *
from gpu import Buf,Module,free,sync,here
from radix import Radix
import os
from refine import repair
straight=os.getenv('RIG_STRAIGHT','0')=='1'
import math
num_tiles=80*52
tile_starts=np.arange(num_tiles+1,dtype='u8')<<51
@lru_cache(maxsize=1)
def kernel():
    return Module(('#define LIMITED 1\n' if os.getenv('RIG_LIMIT')=='1' else '')+('#define STRAIGHT 1\n' if straight else '')+(here/'splat.cu').read_text(encoding='utf-8-sig'))
@lru_cache(maxsize=1)
def lattice():
    y,x=np.indices((416,640))
    return x,y
def supervision(k,c,rgb,sem):
    if straight:sem=repair(rgb,sem)
    x,y=lattice()
    mask=np.zeros(sem.shape,'u1')
    mask[surface(sem)]=1
    mask[sem==2]=2
    mask[np.isin(sem,[6,9,11,13,29,52])]=3
    if c=='back':
        mask[~np.isin(sem,[1,2,4,6,17,72])]=0
    mask[~good_pixels(c,x,y)]=0
    # Avoid changing geometry to fit a segmentation boundary with no reliable label.
    boundary=cv2.morphologyEx((mask==1).astype('u1'),cv2.MORPH_GRADIENT,np.ones((3,3),'u1'))
    mask[(boundary!=0)&(mask!=1)]=0
    return np.dstack([rgb,mask])
def camera(k,c):
    o,r=cal(k,c)
    return np.r_[o,r.ravel(),lens(c)].astype('f')
class Scene:
    def __init__(self,data,training=True):
        assert data.dtype==np.float32 and data.shape[1]==13 and len(data)<2**24
        self.kernel=kernel()
        self.n=n=len(data)
        self.data=Buf(data)
        self.spots=Buf((n,6));self.active=Buf(n,'i4')
        self.count=Buf(2,'i4')
        self.camera=Buf(14)
        self.keys=Buf(1600000,'u8')
        self.radix=Radix(self.keys.shape[0])
        self.offset=Buf(num_tiles+1,'i4')
        self.out=Buf((416,640,4))
        self.target=Buf((416,640,4),'u1').zero()
        self.g=Buf((n if training else 1,11)).zero()
        if training:
            self.base=Buf(data);self.first=Buf(data.shape).zero();self.second=Buf(data.shape).zero()
            self.stats=Buf((n,4)).zero()
    def prepare(self,k,c,custom=None):
        self.camera.put(camera(k,c) if custom is None else custom)
        self.count.zero()
        self.kernel.project(self.n,self.n,self.data,self.camera,self.spots,self.count,self.active,self.keys,self.keys.shape[0])
        count,nactive=map(int,self.count.get())
        if count>self.keys.shape[0]:
            self.keys=Buf(int(count*1.4),'u8')
            self.radix=Radix(self.keys.shape[0])
            return self.prepare(k,c,custom)
        self.n_active=nactive
        self.n_keys=count
        self.draw_keys=self.radix.sort(self.keys,count,self.offset)
    def run(self,k,c,gt=None,backward=False,custom=None,sky=.32,road=.25):
        self.prepare(k,c,custom)
        if gt is not None:self.target.put(gt)
        self.kernel.composite(640*416,self.data,self.spots,self.draw_keys,self.offset,self.target,self.out,self.g,int(backward),float(sky),float(road),threads=64)
    def update(self,lr=1.,move=.021,shape=.016,prune=.001):
        self.kernel.update(self.n_active,self.n_active,self.active,self.data,self.base,self.camera,self.g,self.first,self.second,self.stats,float(lr),float(move),float(shape),float(prune))
    def close(self):
        for q in self.__dict__.values():
            if isinstance(q,Buf):q.close()
def test():
    # Small overlapping ellipses at 3 depths and a finite-difference screen-space test.
    rng=np.random.default_rng(43)
    gt=np.zeros((416,640,4),'u1');gt[:,:,:3]=[90,180,115];gt[:,:,3]=1
    k=120;c='front';o,r=cal(k,c)
    z=np.array([12.,17.,22.]);P=xyz(k,c,np.array([[289.1,145.7],[290.,144.6],[291.,145.]]),z)
    a=np.column_stack([P,r[0]*z[:,None]*.0035,r[1]*z[:,None]*.0028,rng.uniform(.1,.8,(3,3)),[.54,.46,.6]]).astype('f')
    s=Scene(a)
    s.run(k,c,gt,True)
    jac=s.g.get().copy()
    est=s.out.get();assert est[:,:,3].max()>.73
    assert np.isfinite(jac).all()
    def cost(data):
        s.data.put(data)
        s.run(k,c)
        out=s.out.get()[125:165,270:310].astype('d')
        d=out[:,:,:3]-gt[125:165,270:310,:3]/255
        return np.sqrt(d*d+.0016).sum()/3+.24*np.sqrt((1-out[:,:,3])**2+.0016).sum()
    for col,idx in [(9,5),(10,6),(11,7),(12,8)]:
        eps=.001
        for i in range(3):
            b=a.copy();b[i,col]+=eps;pos=cost(b)
            b=a.copy();b[i,col]-=eps;neg=cost(b)
            actual=(pos-neg)/(2*eps)
            np.testing.assert_allclose(jac[i,idx],actual,rtol=.002,atol=.002)
    s.data.put(a);s.g.zero()
    init=cost(a)
    for j in range(30):
        s.run(k,c,gt,True)
        s.update(.6)
    final=cost(s.data.get())
    assert final<init
    print('Gradient checks (12) passed, loss',init,'->',final, 'VRAM MiB',free())
    s.close()
if __name__=='__main__':test()
