"""Render the fixed continuous 3DGS scene through the three raw HW4 lenses."""
from panorama_road import *
import base64,gzip,time
import moderngl as gl
from calibrate_hw4_road import basis

ORDER=('left_pillar','front','right_pillar')
NAMES=('왼쪽 필러','전방','오른쪽 필러')
SHAPE=(640,416)
DEST=out/'camera_original_vs_3dgs_20s.mp4'
T=np.array(tl['poses'])[:,:3]

def camera_at(k,cam):
    ox,oy,yaw=T[k]
    c,s=np.cos(yaw),np.sin(yaw)
    R=np.array([[c,s,0],[-s,c,0],[0,0,1.]])
    m=K[cam]
    centre=R@m[[6,7,4]]+[ox,oy,0]
    axes=basis(*m[1:4])@R.T
    axes[1]*=-1
    return centre,axes

def check_projection():
    # Cross-check 3D points at different depths against the tracker, which
    # uses ego coordinates and a downward pixel axis, prior to rasterizing.
    xyz=np.random.default_rng(18).uniform([-25,-20,0],[25,35,13],(12000,3))
    for k in (0,145,292,599):
        ox,oy,yaw=T[k];c,s=np.cos(yaw),np.sin(yaw)
        coords=xyz@np.array([[c,-s,0],[s,c,0],[0,0,1.]])+[ox,oy,0]
        for name in ORDER:
            cam=K[name]
            xy,z=project(cam,xyz)
            centre,axes=camera_at(k,name)
            valid=(z>.4)&(xy[:,0]>0)&(xy[:,0]<640)&(xy[:,1]>0)&(xy[:,1]<416)
            q=(coords[valid]-centre)@axes.T
            assert len(q)>120
            den=q[:,2]+np.sqrt(q[:,2]**2+4*cam[5]*(q[:,:2]**2).sum(1))
            pred=[319.5,207.5]+2*cam[0]*q[:,:2]*[1,-1]/den[:,None]
            np.testing.assert_allclose(pred,xy[valid],atol=1e-7)

def shaders():
    # Keep the viewer's splat geometry, antialiasing and paint treatment.
    # Project both centers and covariance through the calibrated division lens.
    src=(fixed.parent/'splat_shader.js').read_text(encoding='utf-8').split(chr(96))
    v=src[1].replace('#version 300 es','#version 330')
    f=src[3].replace('#version 300 es','#version 330').replace('precision highp float;','')
    v=v[:v.index('vec2 jac(')]+"""
uniform float lens,roadOpacity,newOpacity;
uniform int newStart;
uniform vec3 oldEye;
uniform mat3 oldAxes;
float rootD(vec3 p){return sqrt(p.z*p.z+4.*lens*dot(p.xy,p.xy));}
vec2 screen(vec3 p){return (2.*focal/(p.z+rootD(p)))*p.xy;}
vec2 jac(vec3 d,vec3 p){
 float r=rootD(p), l=r+p.z;
 float dl=d.z+(p.z*d.z+4.*lens*dot(p.xy,d.xy))/r;
 return (2.*focal/l)*(d.xy-p.xy*dl/l);
}
"""+v[v.index('void main()'):]
    v=v.replace('col=color;', 'col=color; if(gl_VertexID>=newStart)col.a*=pos.z>.16?newOpacity:roadOpacity;')
    timing=(fixed.parent/'gs_continuity.js').read_text(encoding='utf-8')
    motion=timing[timing.index('vec3 prior=previousAxes'):timing.index('conic=vec3(yy',timing.index('vec3 prior=previousAxes'))]
    motion=motion.replace('previousAxes','oldAxes').replace('previousEye','oldEye').replace('focal*(p.xy/p.z-prior.xy/prior.z)','screen(p)-screen(prior)')
    v=v.replace('conic=vec3(yy',motion+'conic=vec3(yy').replace('2.*focal*p.xy/resolution,0.,p.z','2.*screen(p)/resolution,0.,1.')
    assert 'gl_Position=vec4(2.*screen(p)' in v and 'motion=screen(p)' in v
    return v,f

class LensRenderer:
    def __init__(self):
        data=json.loads((fixed/'full_scene_no_sky.js').read_text().split('=',1)[1].strip().rstrip(';'))
        raw=gzip.decompress(base64.b64decode(data['packed']))
        self.route=np.array(data['route'])[:,3].astype(int)
        pts=np.frombuffer(raw,[('xyz','<f4',3),('ab','<f2',6),('rgba','u1',4)])
        assert self.route[-1]==len(pts)
        self.xyz=pts['xyz'].T.copy()
        self.enabled=pts['rgba'][:,3].copy()>0
        self.key=None
        ctx=self.ctx=gl.create_standalone_context(require=330)
        print('GPU',ctx.info['GL_RENDERER'],'splats',len(pts),flush=True)
        v,f=shaders()
        self.pr=ctx.program(vertex_shader=v,fragment_shader=f)
        self.vb=ctx.buffer(raw)
        self.ib=ctx.buffer(reserve=4*len(pts),dynamic=True)
        self.va=ctx.vertex_array(self.pr,[(self.vb,'3f 3f2 3f2 4f1','pos','a','b','color')],self.ib)
        self.fb=ctx.simple_framebuffer(SHAPE,components=4)
        self.fb.use()
        ctx.enable(gl.PROGRAM_POINT_SIZE|gl.BLEND)
        ctx.blend_func=(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA)
        self.pr['resolution'].value=SHAPE
    def active(self,k):
        # Reject a cell only if it is behind all three cameras over the
        # entire half-second map interval. Preserve acquisition order.
        key=k//15
        if self.key==key:return
        self.key=key
        n=self.route[key*9]
        x,y,z=self.xyz[:,:n]
        visible=np.zeros(n,bool)
        for cam in ORDER:
            centre,axes=camera_at(15*key,cam)
            d=axes[2].astype('f')
            depth=d[0]*x+d[1]*y+d[2]*z-np.float32(centre@d)
            visible|=depth>-16
        self.ids=np.flatnonzero(visible&self.enabled[:n]).astype('i4')
        self.subset=self.xyz[:,self.ids].copy()
    def draw(self,k,cam):
        self.active(k)
        origin,axes=camera_at(k,cam)
        old,previous=camera_at(max(k-1,0),cam)
        p=self.pr
        p['eye'].value=tuple(origin);p['oldEye'].value=tuple(old)
        p['axes'].write(axes.T.astype('f').tobytes());p['oldAxes'].write(previous.T.astype('f').tobytes())
        p['focal'].value=K[cam][0];p['lens'].value=K[cam][5]
        key,age=divmod(k,15)
        p['newStart'].value=int(self.route[key*9-1]) if key else 0
        p['roadOpacity'].value=float(ramp((age+1)/4)) if key else 1.
        blend=float(ramp(age/10)) if key else 1.
        x,y,z=self.subset
        def coord(d):
            a,b,c=d.astype('f')
            return a*x+b*y+c*z-np.float32(d@origin)
        depth=coord(axes[2])
        # A conservative pinhole-space bounding box from the inverse lens,
        # before sorting. The GPU then clips to the actual lens frame.
        u,v=SHAPE[0]*.5/K[cam][0],SHAPE[1]*.5/K[cam][0]
        scale=1/max(.1,1-K[cam][5]*(u*u+v*v))
        ok=(depth>.39)&(abs(coord(axes[0]))<u*scale*depth+.01)&(abs(coord(axes[1]))<v*scale*depth+.01)
        ids=np.flatnonzero(ok)
        bins=np.minimum(8191,depth[ids]*60).astype('i2')
        order=self.ids[ids[np.argsort(-bins,kind='stable')]]
        self.ib.write(order.tobytes())
        def render(alpha):
            p['newOpacity'].value=alpha
            self.fb.clear(0,0,0,0)
            if len(order):self.va.render(mode=gl.POINTS,vertices=len(order))
            return np.frombuffer(self.fb.read(components=4,alignment=1),'u1').reshape(SHAPE[1],SHAPE[0],4)[::-1].copy()
        if blend==0:return render(0.)
        if blend==1:return render(1.)
        return cv2.addWeighted(render(0.),1-blend,render(1.),blend,0)

def heading():
    rgb=Image.new('RGB',(1920,54),(15,21,24))
    draw=ImageDraw.Draw(rgb)
    font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',23)
    for j,label in enumerate(NAMES):
        draw.text((j*640+20,9),label+'   ·   원본',font=font,fill='#eef6f5')
    return np.asarray(rgb)[:,:,::-1].copy()

def make(sample=False):
    check_projection()
    cv2.setNumThreads(2)
    g=LensRenderer();readers=inputs()
    title=heading()
    middle=Image.new('RGB',(1920,44),(15,21,24))
    pen=ImageDraw.Draw(middle)
    font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',19)
    for j in range(3):
        pen.text((j*640+20,6),'3DGS 단독   ·   동일한 카메라 위치와 렌즈',font=font,fill='#8fe4d0')
    middle=np.asarray(middle)[:,:,::-1].copy()
    tmp=DEST.with_suffix('.partial.mp4')
    if not sample:enc=writer(tmp,1920,930)
    checks=(0,145,225,292,316,510,599)
    stats=[];start=time.monotonic()
    try:
        for k,seq in enumerate(tl['sourceSeq']):
            if sample and k not in checks:continue
            photos=[];draws=[]
            for cam in ORDER:
                photo=readers[cam].read(seq)
                gs=g.draw(k,cam)
                assert g.ctx.error=='GL_NO_ERROR'
                photos.append(photo);draws.append(gs[:,:,2::-1])
                label=cv2.imread(str(work/'raw-camera-classes'/f'{cam}_{seq}.png'),0)
                assert label.shape==(416,640)
                # Pixels above the first substantial splat surface in a
                # column, limited to the upper half. Ignore isolated pinholes.
                occ=cv2.blur(gs[:,:,3],(5,5))>64
                gap=(~np.maximum.accumulate(occ,axis=0))[:208]&(gs[:208,:,3]<13)
                counts=np.bincount(label[:208][gap],minlength=256)
                stats.append([k,int(seq),cam,int(gap.sum()),int(counts[2]),int(counts[4]+counts[72]),int(counts[1]+counts[0]),int((gs[:,:,3]>64).sum()),int(gap[:104].sum()),int((gap[:104]&(label[:104]==2)).sum())])
            head=title.copy()
            cv2.putText(head,f'{k/30:05.2f} s   /   #{seq}',(1650,35),0,.72,(222,230,232),2,cv2.LINE_AA)
            picture=np.vstack((head,np.hstack(photos),middle,np.hstack(draws)))
            if k in (145,292):
                cv2.imwrite(str((work if sample else out)/f'rig_camera_{k}.jpg'),picture,[cv2.IMWRITE_JPEG_QUALITY,96])
            if not sample:enc.stdin.write(picture.tobytes())
            if k%75==0 or k in checks:
                print(k,seq,round(time.monotonic()-start,1),[s[3:] for s in stats[-3:]],flush=True)
    finally:
        for reader in readers.values():reader.cap.release()
        if not sample:enc.stdin.close();assert enc.wait()==0
    if not sample:
        assert len(stats)==1800
        cap=cv2.VideoCapture(str(tmp))
        assert cap.get(5)==30 and sum(1 for _ in iter(cap.grab,False))==600
        cap.release()
        tmp.replace(DEST)
        (work/'camera_gs_coverage.json').write_text(json.dumps(dict(fields=['k','seq','camera','gap','sky','tree_palm','building_wall','occupied','top_gap','top_sky'],rows=stats)))
if __name__=='__main__':make('--sample' in sys.argv)
