"""Texture the observed side surfaces of the existing Gaussian chase view."""
import argparse
import json
import subprocess
from functools import lru_cache

import cv2
import imageio_ffmpeg
import moderngl
import numpy as np
import fit_hw4_gaussians as gs
from prepare_hw4_sides import WORK, PILLARS
from calibrate_hw4_road import basis

H,W=gs.HEIGHT,gs.WIDTH
STEP=3
SL=np.s_[1::STEP,1::STEP]
UV=np.stack(((gs.U[SL]+.5)/640,(gs.V[SL]+.5)/416),axis=-1)
GRID=np.arange(UV.shape[0]*UV.shape[1],dtype='i4').reshape(UV.shape[:2])
T0=GRID[:-1,:-1].ravel()
TRIS=np.vstack([np.column_stack((T0,T0+1,T0+GRID.shape[1])),
                np.column_stack((T0+1,T0+GRID.shape[1]+1,T0+GRID.shape[1]))])
X=np.arange(W)[None,:]
# Preserve the existing center and the entire rendered vehicle silhouette.
SIDE=np.clip((abs(X-(W-1)/2)-145)/115,0,1).astype('f')
SIDE=np.broadcast_to(SIDE,(H,W)).copy()
yy,xx=np.indices((H,W))
protect=np.minimum.reduce([(xx-310)/40,(704-xx)/40,(yy-330)/35,(H+25-yy)/35])
SIDE*=1-np.clip(protect,0,1)
REGION=np.broadcast_to(abs(X-W/2)>W*.30,(H,W))
LUT=np.clip(255*((np.arange(256)/255-.46)*1.09+.47),0,255).astype('uint8')
SCALES={}


def setup(use_parallax=False):
    global SCALES
    doc=json.loads((gs.ROOT/"calibration/public_overlap_refit.json").read_text())
    gs.MODELS={c:np.array(doc["cameras"][c]["model"]) for c in gs.CAMS}
    gs.KEYS={c:np.array(sorted(int(p.stem) for p in (gs.CACHE/c).glob("*.npy"))) for c in gs.CAMS}
    SCALES=json.loads((WORK/"depth_scale.json").read_text()) if use_parallax else {}
    geometry.cache_clear()
    background_depth.cache_clear()


@lru_cache(45)
def geometry(cam,seq,improved):
    # The control uses the exact reconstructed positions of the earlier splat pass.
    if not improved or cam not in PILLARS:
        p,_,_,_,_,valid,floor=gs.field(cam,seq,STEP)
        rays,org=gs.optics(cam)
        d=np.linalg.norm(p-org,axis=-1)/np.linalg.norm(rays[SL],axis=-1)
    else:
        q=cv2.resize(np.load(WORK/"observations"/cam/f"{seq}.npy").astype("f"),(640,416),
                     interpolation=cv2.INTER_LINEAR)
        rays,org=gs.optics(cam)
        plane=-rays[:,:,2]/org[2]
        # Fit inverse depth in small road tiles. Anchor distant pixels near zero;
        # a free intercept estimated on the road alone can pull the sky very close.
        sky=float(np.percentile(q[:95,60:580],8))
        ratios=[]
        for y in range(265,374,18):
            for x in range(105,560,42):
                patch=np.s_[y:y+12,x:x+20]
                signal=float(np.median(q[patch])-sky)
                if signal>.3: ratios.append(float(np.median(plane[patch]))/signal)
        gain=np.median(ratios) if ratios else .08
        if SCALES:
            gain,bias=SCALES[cam][str(seq)]
        else:
            bias=1/145-sky*gain
        inv=np.clip(q*gain+bias,1/145,1/.75)
        d=1/inv
        # The plane only wins where the network places the surface near the road.
        h=org[2]+rays[:,:,2]*d
        road=np.clip((.35-abs(h))/.25,0,1)*np.clip((plane-.055)/.05,0,1)
        inv+=(plane-inv)*road
        d=(1/inv)[SL]
        p=org+rays[SL]*d[:,:,None]
        valid=p[:,:,2]>-.65
        floor=road[SL]>.6
    valid&=(UV[:,:,0]>.012)&(UV[:,:,0]<.988)&(UV[:,:,1]>.012)&(UV[:,:,1]<.96)
    if cam=="left_repeater":valid&=UV[:,:,0]>.10
    if cam=="right_repeater":valid&=UV[:,:,0]<.90
    return p.astype('f'),d.astype('f'),valid,floor


class SurfaceRenderer:
    def __init__(self, texture_provider=None, ctx=None):
        self.source_texture = texture_provider or texture
        self.ctx=ctx or moderngl.create_standalone_context()
        self.fb=self.ctx.simple_framebuffer((W,H),components=4)
        self.accum=self.ctx.simple_framebuffer((W,H),components=4,dtype="f2")
        self.prog=self.ctx.program(vertex_shader="""
            #version 330
            in vec3 pos; in vec2 uv; in float reliability; out vec2 tc; out float conf;
            uniform mat3 basis; uniform vec3 eye;
            void main(){
                vec3 q=basis*(pos-eye);
                gl_Position=vec4(2.*737.*q.x/1152.,2.*737.*q.y/648.,q.z-.8,q.z);
                tc=uv;conf=reliability;
            }""",fragment_shader="""
            #version 330
            in vec2 tc; in float conf; uniform sampler2D source; out vec4 rgba;
            void main(){
                vec2 edge=min(tc,1.-tc);
                float w=smoothstep(.004,.047,min(edge.x,edge.y));
                // Reserve a softer transition at the edge of an observed view.
                rgba=vec4(texture(source,tc).rgb,w*conf);
            }""")
        self.proxy=self.ctx.program(vertex_shader="""
            #version 330
            out vec2 xy;
            void main(){
                xy=vec2((gl_VertexID==1)?3.:-1.,(gl_VertexID==2)?3.:-1.);
                gl_Position=vec4(xy,0.,1.);
            }""",fragment_shader="""
            #version 330
            in vec2 xy;out vec4 rgba;uniform sampler2D source,depthTex;
            uniform mat3 view,cam;uniform vec3 eye,origin;
            uniform float f,k,priority,lower,upper;uniform vec4 omit;
            vec2 projectPoint(vec3 q){
                return (vec2(320.,208.)+2.*f*q.xy/(q.z+sqrt(max(.001,q.z*q.z+4.*k*dot(q.xy,q.xy)))))/vec2(640.,416.);
            }
            void main(){
                vec3 ray=transpose(view)*vec3(xy*vec2(576.,324.)/737.,1.);
                float farT=85./length(ray.xy);
                float t=(ray.z<-.001)?min(farT,-eye.z/ray.z):farT;
                vec3 org=cam*(eye-origin),dir=cam*ray;
                if(dir.z<.02)discard;
                // Trace back to the observed axial-depth surface. A depth jump
                // that leaves the ray unconverged marks a disocclusion.
                for(int i=0;i<5;i++){
                    vec3 q=org+dir*t;
                    if(q.z<.08)discard;
                    vec2 uv=projectPoint(q);
                    float d=texture(depthTex,clamp(uv,.002,.998)).g;
                    t=mix(t,clamp((d-org.z)/dir.z,1.,340.),.68);
                }
                vec3 q=org+dir*t;
                if(q.z<.05)discard;
                vec2 uv=projectPoint(q);
                if(uv.x<lower || uv.x>upper || uv.y<.009 || uv.y>.91)discard;
                if(all(greaterThan(uv,omit.xy)) && all(lessThan(uv,omit.zw)))discard;
                vec2 depths=texture(depthTex,uv).rg;
                float observed=depths.r;
                float err=abs(q.z-depths.g)/(1.+depths.g);
                if(err>.25 || (observed<17. && q.z>observed*1.65+2.))discard;
                vec3 surface=eye+ray*t;
                if(priority<.7 && observed<26. && surface.z>.45 && surface.z<5.)discard;
                float edge=smoothstep(.0,.065,min(min(uv.x-lower,upper-uv.x),min(uv.y-.009,.91-uv.y)));
                float weight=exp(25.*(priority-.75))*edge*exp(-12.*err);
                rgba=vec4(texture(source,uv).rgb*weight,weight);
            }""")
        self.quad=self.ctx.vertex_array(self.proxy,[])
        self.proxy["source"].value=0
        self.proxy["depthTex"].value=1
        self.ctx.enable(moderngl.DEPTH_TEST)

    def set_view(self,i):
        t=i/89
        eye=np.array([1.18-.52*t,-7.7,3.65+.12*t])
        f=np.array([0,6.8,.54])-eye;f/=np.linalg.norm(f)
        right=np.cross(f,[0,0,1]);right/=np.linalg.norm(right)
        matrix=np.array([right,np.cross(right,f),f],'f').T.copy().tobytes()
        self.prog["basis"].write(matrix)
        self.prog["eye"].value=tuple(eye)
        self.proxy["view"].write(matrix)
        self.proxy["eye"].value=tuple(eye)

    def backdrop(self,s,poses,references):
        self.accum.use();self.accum.clear(0,0,0,0)
        self.ctx.disable(moderngl.DEPTH_TEST);self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func=moderngl.ONE,moderngl.ONE
        target_pos,target_rot=poses[s]
        for k in references:
            pos,rotation=poses[k]
            change=np.eye(3)
            change[:2,:2]=rotation.T@target_rot
            for c in ("front",*PILLARS):
                model=gs.MODELS[c]
                origin=(pos+rotation@model[6:8]-target_pos)@target_rot
                self.proxy["cam"].write((basis(*model[1:4])@change).T.astype('f').tobytes())
                self.proxy["origin"].value=(*origin,model[4])
                self.proxy["f"].value=float(model[0])
                self.proxy["k"].value=float(model[5])
                self.proxy["priority"].value=.75 if k==s else .61-.0017*min(abs(k-s),100)
                self.proxy["lower"].value=.012
                self.proxy["upper"].value=.988
                box=np.array([1,1,0,0])
                if k!=s and c=="front":
                    box=(gs.box(k)+[-10,-9,10,9])/[640,416,640,416]
                self.proxy["omit"].value=tuple(box)
                img=self.source_texture(c,k)
                tex=self.ctx.texture((img.shape[1],img.shape[0]),3,img.tobytes(),alignment=1)
                depths=background_depth(c,k)
                dt=self.ctx.texture((depths.shape[1],depths.shape[0]),2,depths.tobytes(),dtype="f4")
                dt.repeat_x=False;dt.repeat_y=False
                dt.use(1);tex.use(0);self.quad.render(moderngl.TRIANGLES,vertices=3)
                tex.release();dt.release()
        self.ctx.disable(moderngl.BLEND);self.ctx.enable(moderngl.DEPTH_TEST)
        acc=np.frombuffer(self.accum.read(components=4,alignment=1,dtype="f2"),np.float16).reshape(H,W,4)[::-1].astype('f')
        rgb=acc[:,:,:3]/np.maximum(1e-7,acc[:,:,3:])
        return np.uint8(np.clip(np.dstack((rgb,np.clip(acc[:,:,3]/.0005,0,1)))*255,0,255))

    def draw(self,cam,seq,current,poses,improved,lowres=False,use_proxy=False):
        p,d,valid,floor=geometry(cam,seq,improved)
        history=seq!=current
        if history:
            valid=valid&(floor|((d>33)&(p[:,:,2]>.4)))
            if cam=="front":
                l,t,r,b=gs.box(seq)
                valid&=~((gs.U[SL]>l-15)&(gs.U[SL]<r+15)&(gs.V[SL]>t-12)&(gs.V[SL]<b+12))
            origin,rotation=poses[seq];target,axes=poses[current]
            p=p.copy()
            p[:,:,:2]=(p[:,:,:2]@rotation.T+origin-target)@axes
        ids=TRIS[valid.ravel()[TRIS].all(axis=1)]
        depths=d.ravel()[ids]
        ids=ids[np.ptp(depths,axis=1)<np.maximum(.35,.12*np.min(depths,axis=1))]
        self.fb.use();self.fb.clear(0,0,0,0,depth=1.)
        if len(ids):
            img=gs.picture(cam,seq) if lowres else self.source_texture(cam,seq)
            tex=self.ctx.texture((img.shape[1],img.shape[0]),3,img.tobytes(),alignment=1)
            tex.filter=(moderngl.LINEAR,moderngl.LINEAR);tex.use()
            confidence=np.clip((32-d)/14,0,1) if use_proxy else np.ones_like(d)
            buf=self.ctx.buffer(np.dstack((p,UV,confidence)).astype('f').tobytes())
            ix=self.ctx.buffer(ids.astype('i4').tobytes())
            vao=self.ctx.vertex_array(self.prog,[(buf,"3f 2f 1f","pos","uv","reliability")],ix)
            vao.render(moderngl.TRIANGLES)
            vao.release();buf.release();ix.release();tex.release()
        return np.frombuffer(self.fb.read(components=4,alignment=1),np.uint8).reshape(H,W,4)[::-1]


@lru_cache(28)
def texture(cam,seq):
    p=WORK/"observations"/cam/f"{seq}.jpg"
    im=cv2.imread(str(p))
    if im is None:raise FileNotFoundError(p)
    return cv2.LUT(im,tone_lut(cam)) if cam!="front" else im


@lru_cache(None)
def tone_lut(cam):
    def sky_color(name,seq):
        a=gs.picture(name,seq)[:90,55:585].reshape(-1,3)
        y=np.mean(a,axis=1)
        return np.median(a[y>=np.percentile(y,82)],axis=0)
    gain=np.median([sky_color("front",s)/np.maximum(1,sky_color(cam,s))
                    for s in (372,416,462,506,550)],axis=0)
    return np.uint8(np.clip(np.arange(256)[:,None,None]*np.clip(gain,.86,1.14),0,255))


@lru_cache(45)
def background_depth(cam,seq):
    d=geometry(cam,seq,True)[1]
    inv=cv2.GaussianBlur(1/np.maximum(d,.4),(0,0),3.)
    smooth=1/np.maximum(inv,1/150)
    elevated=np.clip((gs.optics(cam)[0][SL][:,:,2]+.085)/.12,0,1)
    distant=np.clip((smooth-15)/10,0,1)*elevated
    proxy=smooth*(1-distant)+75*distant
    return np.dstack((d,proxy)).astype('f')


def assemble(renderer,poses,i,base,improved=True,lowres=False,with_history=True,use_proxy=True):
    s=int(gs.SEQS[i])
    renderer.set_view(i)
    color=np.zeros_like(base)
    coverage=np.zeros((H,W),dtype='f')
    if use_proxy:
        times=[s]
        if with_history:
            times+=sorted({int(np.clip(372+round((s+j-372)/12)*12,372,550)) for j in (-60,-20,20,60)}-{s})
        backdrop=renderer.backdrop(s,poses,times)
        color[:]=backdrop[:,:,:3]
        coverage[:]=backdrop[:,:,3].astype('f')/255
    proxy_coverage=float(np.mean(coverage[REGION]>.5))
    def layer(c,k):
        im=renderer.draw(c,k,s,poses,improved,lowres,use_proxy)
        weight=im[:,:,3].astype('f')/255
        silhouette=cv2.distanceTransform((weight>.08).astype('uint8'),cv2.DIST_L2,3)
        weight*=np.clip(silhouette/4,0,1)
        # Normalized alpha-over, retaining transparent disocclusions.
        total=weight+coverage*(1-weight)
        mix=np.divide(weight,total,out=np.zeros_like(total),where=total>.0001)
        color[:]=np.rint(color+(im[:,:,:3].astype('f')-color)*mix[:,:,None]).astype('uint8')
        coverage[:]=total
    # History is used only behind the current exposure, for ground and distant structure.
    # Restrict it to exposures in the requested five seconds.
    for offset in ((-16,16) if with_history and not use_proxy else ()):
        k=int(np.clip(s+offset,372,550))
        if k!=s:
            for c in (*PILLARS,"front"):layer(c,k)
    for c in ("left_repeater","right_repeater",*PILLARS,"front"):layer(c,s)
    alpha=(coverage*SIDE)[:,:,None]
    output=np.rint(base+(cv2.LUT(color,LUT).astype('f')-base)*alpha).astype('uint8')
    stats={"texture_coverage":float(np.mean(coverage[REGION]>.5)),
           "proxy_coverage":proxy_coverage}
    return output,stats


def writer(path,size):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-f","rawvideo",
        "-pix_fmt","bgr24","-s",size,"-r","18","-i","-","-c:v","libx264","-preset","veryfast",
        "-crf","17","-pix_fmt","yuv420p","-movflags","+faststart","-metadata",
        "comment=Source: cfahlgren1/tesla-fsd-drive-5min (CC BY 4.0). Car Concept: Eric Chadwick and Darmstadt Graphics Group GmbH (CC BY 4.0).",str(path)],stdin=subprocess.PIPE)


def main(probe):
    setup(use_parallax=True);cv2.setNumThreads(3)
    poses=gs.trajectory(); renderer=SurfaceRenderer()
    cap=cv2.VideoCapture(str(gs.ROOT/"hw4_gaussian_overlap_refit_5s.mp4"))
    if not cap.isOpened():raise IOError("previous render")
    a=b=None
    if not probe:
        a=writer(gs.ROOT/"hw4_chase_side_detail_5s.mp4",f"{W}x{H}")
        b=writer(gs.ROOT/"hw4_chase_side_comparison_5s.mp4","1280x396")
    rows=[]
    try:
        for i,s in enumerate(gs.SEQS):
            ok,base=cap.read()
            if not ok:raise EOFError(i)
            if probe and i not in (0,22,45,67,89):continue
            im,metrics=assemble(renderer,poses,i,base)
            rows.append({"seq":int(s),**metrics})
            if i in (0,22,45,67,89):
                cv2.imwrite(str(WORK/f"side_{i:02}.jpg"),im)
            if a:
                a.stdin.write(im.tobytes())
                panels=[]
                for label,frame in [("Previous",base),("Side surface textures",im)]:
                    head=np.full((36,640,3),29,np.uint8)
                    cv2.putText(head,label,(14,25),0,.62,(238,238,238),1,cv2.LINE_AA)
                    panels.append(np.vstack((head,cv2.resize(frame,(640,360),interpolation=cv2.INTER_AREA))))
                b.stdin.write(np.hstack(panels).tobytes())
            if i%15==0:print("Frame",i,metrics,flush=True)
    finally:
        cap.release()
        for proc in (a,b):
            if proc:
                proc.stdin.close()
                if proc.wait():raise RuntimeError("encoder failed")
    (WORK/("probe.json" if probe else "coverage.json")).write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--probe",action="store_true")
    main(parser.parse_args().probe)
