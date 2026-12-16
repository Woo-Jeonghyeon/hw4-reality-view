"""Time-held-out raw-camera validation of elevated static geometry, separate from the road."""
from seeds import *
from render import supervision
import rig_gaussian_views as rig
def raw(k,c,readers):
    seq=tl['sourceSeq'][k]
    rgb=np.ascontiguousarray(readers[c].read(seq)[:,:,::-1])
    lab=cv2.imread(str(work/'raw-camera-classes'/f'{c}_{seq}.png'),0)
    assert lab.shape==(416,640)
    return rgb,kinds(k,c,lab)
def score(rgba,rgb,sem):
    # Same camera rays and same RGB black background on all methods.
    # Only positive static masks enter RGB error; monitor overpainting separately.
    mask=surface(sem)
    sky=sem==2;road=sem==6
    tree=(sem==4)|(sem==72);wall=(sem==1)|(sem==0)
    pix=rgba[:,:,3]>127
    diff=(rgba[:,:,:3][mask].astype('f')-rgb[mask])/255
    a=mask&pix
    l1=float(np.abs(diff).sum()/3)
    l2=float(np.square(diff).sum()/3)
    return np.array([mask.sum(),a.sum(),l1,l2,sky.sum(),(sky&pix).sum(),road.sum(),(road&pix).sum(),tree.sum(),(tree&pix).sum(),wall.sum(),(wall&pix).sum()],float)
def stats(raw):
    r=np.array(raw).sum(0)
    div=lambda u,v:float(r[u]/max(r[v],1))
    return dict(coverage=100*div(1,0),mae=255*div(2,0),psnr=-10.*math.log10(max(1.e-9,div(3,0))),
                sky=100*div(5,4),road=100*div(7,6),tree=100*div(9,8),wall=100*div(11,10))
import math
def summarize(records):
    return {c:stats([v for k,n,v in records if n==c or c=='all']) for c in (*ORDER,'all')}
def report(rec):
    for c,row in summarize(rec).items():print(c,' '.join(f'{k}={v:.2f}' for k,v in row.items()))
def base():
    return read_asset(fixed/'full_scene_no_sky.js')
def packed(model,dtype):
    assert np.isfinite(model).all()
    p=np.empty(len(model),dtype=dtype)
    p['xyz']=model[:,:3];p['axes']=model[:,3:9]
    p['rgba']=np.rint(model[:,9:]*255).clip(0,255).astype('u1')
    return p
def unpack(p):
    return np.c_[p['xyz'],p['axes'].astype('f'),p['rgba'].astype('f')/255]
def adapt(model=None,old='causal',background_only=False):
    src,route=base()
    ground=src['xyz'][:,2]<=.16
    last=route[:,3].astype(int)
    if model is None and old=='causal':
        if background_only:
            return src[~ground],np.cumsum(~ground)[last-1]
        return src,last
    bg=src[~ground] if model is None else packed(model,src.dtype)
    if background_only:return bg,np.full(len(route),len(bg),int)
    return np.r_[bg,src[ground]],len(bg)+np.cumsum(ground)[last-1]
def chase(k):
    ox,oy,yaw=T[k]
    c,s=np.cos(yaw),np.sin(yaw)
    R=np.array([[c,s,0],[-s,c,0],[0,0,1.]])
    basis=np.array([[1.,0,0],[0,np.sin(tilt),np.cos(tilt)],[0,np.cos(tilt),-np.sin(tilt)]])
    return R@eye+[ox,oy,0],basis@R.T
class View:
    """The existing GL vertex/fragment shader. Stream one sorted index list per camera."""
    def __init__(self,ctx,points,route):
        self.route=route
        self.xyz=points['xyz'].T.copy()
        self.enabled=(points['rgba'][:,3]>0)
        self.ctx=ctx
        v,f=rig.shaders()
        self.p=ctx.program(vertex_shader=v,fragment_shader=f)
        self.vb=ctx.buffer(points.tobytes())
        self.ib=ctx.buffer(reserve=4*len(points),dynamic=True)
        self.va=ctx.vertex_array(self.p,[(self.vb,'3f 3f2 3f2 4f1','pos','a','b','color')],self.ib)
        self.fbs={sh:ctx.simple_framebuffer(sh,components=4) for sh in [(640,416),(640,360)]}
        ctx.enable(gl.PROGRAM_POINT_SIZE|gl.BLEND)
        ctx.blend_func=(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA)
        self.cached={};self.key=-1
    def draw(self,k,c,guard=False):
        is_chase=c=='chase'
        sh=(640,360) if is_chase else (640,416)
        focal,b=(F,0.) if is_chase else lens(c)
        def camera(i):return chase(i) if is_chase else camera_at(i,c)
        origin,rot=camera(k);prior,old=camera(max(0,k-1))
        fbo=self.fbs[sh];fbo.use()
        p=self.p
        p['resolution'].value=sh
        p['eye'].value=tuple(origin);p['oldEye'].value=tuple(prior)
        p['axes'].write(rot.T.astype('f').tobytes());p['oldAxes'].write(old.T.astype('f').tobytes())
        p['focal'].value=focal;p['lens'].value=b
        key,age=divmod(k,15)
        n=self.route[key*9]
        prev=int(self.route[key*9-1]) if key else 0
        p['newStart'].value=prev
        p['roadOpacity'].value=float(ramp((age+1)/4)) if key else 1.
        blend=float(ramp(age/10)) if key and prev!=n else 1.
        u,v=sh[0]*.5/focal,sh[1]*.5/focal
        sc=1/max(.1,1-b*(u*u+v*v))
        def coord(d):
            x,y,z=xyz;return d[0]*x+d[1]*y+d[2]*z-np.float32(d@origin)
        if self.key!=key:self.key=key;self.cached={}
        if c not in self.cached:
            xyz=self.xyz[:,:n]
            # Conservative union over a map interval. Never cull by current frame alone.
            valid=np.zeros(n,bool)
            for step in (0,7,14):
                origin,rot=camera(key*15+step)
                depth=coord(rot[2])
                valid|=(depth>-6)&(abs(coord(rot[0]))<u*sc*depth+8)&(abs(coord(rot[1]))<v*sc*depth+8)
            ids=np.flatnonzero(valid&self.enabled[:n]).astype('i4')
            self.cached[c]=ids,self.xyz[:,ids].copy()
            origin,rot=camera(k)
        ids,xyz=self.cached[c]
        d=coord(rot[2])
        ok=(d>.39)&(abs(coord(rot[0]))<u*sc*d+.01)&(abs(coord(rot[1]))<v*sc*d+.01)
        if guard:ok&=(d<49.)&(xyz[2]>.16)
        local=np.flatnonzero(ok)
        bins=np.minimum(8191,d[local]*60).astype('i2')
        order=ids[local[np.argsort(-bins,kind='stable')]]
        if len(order):self.ib.write(order.tobytes())
        def draw(value):
            p['newOpacity'].value=value;fbo.clear(0,0,0,0)
            if len(order):self.va.render(mode=gl.POINTS,vertices=len(order))
            return np.frombuffer(fbo.read(components=4,alignment=1),'u1').reshape(sh[1],sh[0],4)[::-1].copy()
        if blend in (0.,1.):return draw(blend)
        return cv2.addWeighted(draw(0.),1-blend,draw(1.),blend,0)
    def close(self):
        for a in [self.va,self.vb,self.ib,self.p,*self.fbs.values()]:a.release()
def glctx():
    ctx=gl.create_standalone_context(require=330)
    print('GL:',ctx.info['GL_RENDERER'])
    return ctx
def store(name,records):
    (exp/(name+'.json')).write_text(json.dumps(dict(summary=summarize(records),records=[(k,c,v.tolist()) for k,c,v in records])))
def baseline():
    ctx=glctx()
    views=[View(ctx,*adapt(old=mode,background_only=True)) for mode in ('causal','global')]
    rec=[[],[]];readers=inputs();start=time.monotonic()
    try:
        for k in range(600):
            if split(k)!='val':continue
            for c in ORDER:
                rgb,sem=raw(k,c,readers)
                np.savez(exp/f'val_{k:03}_{c}.npz',rgb=rgb,sem=sem)
                for i,g in enumerate(views):
                    rgba=g.draw(k,c);rec[i].append((k,c,score(rgba,rgb,sem)))
            if k%150==10:print(k,round(time.monotonic()-start,1))
    finally:
        for r in readers.values():r.cap.release()
    for mode,rows in zip(('causal','global'),rec):
        print(mode);report(rows);store('baseline_'+mode,rows)
    assert ctx.error=='GL_NO_ERROR'
if __name__=='__main__':baseline()
