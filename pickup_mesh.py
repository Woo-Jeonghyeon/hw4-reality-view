"""Render a crew-cab pickup with an open bed and source-derived grille and rim textures."""
import cv2
import moderngl
import numpy as np
import fit_hw4_gaussians as gs

def pickup_mesh(wheelbase):
    tris=[]
    paint=(.74,.75,.72); trim=(.33,.31,.27); dark=(.13,.15,.15)
    glass=(.18,.22,.23); rubber=(.105,.11,.115); liner=(.20,.215,.215)
    def face(points,color,mat=0,uv=None):
        pts=np.asarray(points,float)
        if uv is None:uv=np.zeros((len(pts),2))
        n=np.cross(pts[1]-pts[0],pts[2]-pts[0]);n/=max(.00001,np.linalg.norm(n))
        for j in range(1,len(pts)-1):
            for i in [0,j,j+1]:tris.append([*pts[i],*n,*color,mat,*uv[i]])
    def cube(x0,x1,y0,y1,z0,z1,color):
        rings=[[(x0,y,z0),(x1,y,z0),(x1,y,z1),(x0,y,z1)] for y in (y0,y1)]
        face(rings[0],color);face(rings[1],color)
        for j in range(4):
            k=(j+1)%4;face([rings[0][j],rings[0][k],rings[1][k],rings[1][j]],color)
    back,front=-wheelbase/2-1.15,wheelbase/2+.91
    cube(-.70,.70,back+.03,front-.08,.48,.86,dark)
    for sign in [-1,1]:
        def side(y,z,x=1.):return [sign*x,y,z]
        cuts=[back,front]
        for axle in [-wheelbase/2,wheelbase/2]:
            cuts.extend(axle+.535*np.cos(np.linspace(0,np.pi,24)))
        cuts=sorted(set(cuts))
        def base(y):
            d=min(abs(y-wheelbase/2),abs(y+wheelbase/2))
            return .51 if d>.5349 else max(.51,.411+np.sqrt(max(0,.535**2-d*d)))
        def top(y):return np.interp(y,[back,-.97,1.18,front-.26,front],[1.34,1.34,1.34,1.23,1.15])
        def width(y):return np.interp(y,[back,back+.14,front-.2,front],[.93,1.015,1.015,.934])
        for a,b in zip(cuts,cuts[1:]):
            for z,shade in [(0,trim),(1,paint)]:
                def strip(y):
                    lo=base(y); mid=max(lo+.018,.70)
                    low,high=(lo,mid) if z==0 else (mid,top(y))
                    return side(y,low,width(y)-.012),side(y,high,width(y))
                la,ha=strip(a);lb,hb=strip(b)
                face([la,lb,hb,ha],shade,5)
        # Cab, door glass and painted posts surround the two side windows.
        q=[side(-1.03,1.32,1.005),side(-.84,1.96,.855),side(.54,1.965,.85),side(1.24,1.34,.995)]
        face(q,paint,5)
        def window(y,z):return side(y,z,1.012-(z-1.32)*.232)
        face([window(-.94,1.40),window(-.79,1.88),window(-.175,1.90),window(-.16,1.40)],glass,5)
        face([window(-.10,1.40),window(-.10,1.90),window(.50,1.90),window(1.09,1.40)],glass,5)
        for y in (-.99,-.145,1.12):
            face([side(y,.74,1.018),side(y+.012,.74,1.018),side(y+.012,1.323,1.019),side(y,1.323,1.019)],trim)
        for y in (-.82,-.04):
            cube(sign*1.015,sign*1.047,y,y+.16,1.20,1.233,trim)
        cube(sign*1.00,sign*1.085,-1.13,1.13,.465,.52,dark)
        cube(sign*.99,sign*1.16,.79,.88,1.37,1.405,dark)
        cube(sign*1.095,sign*1.225,.74,.92,1.39,1.52,paint)
        # Bed inner walls, top caps and tail lamps.
        cube(sign*.90,sign*.99,back+.05,-1.02,1.265,1.34,liner)
        cube(sign*.87,sign*.9,back+.05,-1.02,.94,1.30,liner)
        for axle in (-wheelbase/2,wheelbase/2):
            for j in range(40):
                a,b=np.array([j,j+1])*np.pi/20
                def wheel(x,r,t):return side(axle+r*np.cos(t),.414+r*np.sin(t),x)
                face([wheel(.77,.407,a),wheel(.77,.407,b),wheel(1.008,.407,b),wheel(1.008,.407,a)],rubber)
                face([wheel(1.008,.407,a),wheel(1.008,.407,b),wheel(1.034,.315,b),wheel(1.034,.315,a)],rubber)
                face([wheel(1.034,.315,a),wheel(1.034,.315,b),wheel(1.034,0,a)],(.66,.66,.64),4,
                    [[.5+.5*np.cos(t),.5-.5*np.sin(t)] for t in (a,b)]+[[.5,.5]])
    # Sloped windshield, slightly domed bonnet, roof and rear glass.
    def panel(y0,w0,z0,y1,w1,z1,col,mat=0):
        face([[-w0,y0,z0],[w0,y0,z0],[w1,y1,z1],[-w1,y1,z1]],col,mat)
    panel(1.23,.996,1.34,.55,.85,1.96,glass,6)
    panel(.55,.849,1.96,.44,.823,1.99,paint)
    panel(.44,.823,1.99,-.76,.831,1.985,paint)
    panel(-.76,.831,1.985,-.84,.855,1.95,paint)
    panel(-.84,.855,1.95,-1.03,.985,1.32,paint)
    panel(-.867,.746,1.89,-1.001,.82,1.46,glass,2)
    for a,b in zip([1.23,1.49,front-.25],[1.49,front-.25,front]):
        h=lambda y:np.interp(y,[1.23,1.49,front-.25,front],[1.34,1.35,1.25,1.15])
        w=lambda y:np.interp(y,[1.23,front-.2,front],[1.015,1.015,.94])
        panel(a,w(a),h(a),b,w(b),h(b),paint,7)
    panel(back+.10,.88,.95,-1.01,.88,.95,liner)
    for x in np.linspace(-.74,.74,14):cube(x-.014,x+.014,back+.12,-1.05,.95,.969,dark)
    cube(-.918,.918,back,back+.105,.59,1.31,paint)
    cube(-.93,.93,back,back+.10,1.31,1.345,liner)
    for x in [-.89,.89]:cube(x-.067,x+.067,back-.01,back+.075,.84,1.28,(.49,.09,.09))
    cube(-.96,.96,back-.06,back+.06,.48,.62,trim)
    face([[-.944,front,.48],[.944,front,.48],[.944,front,1.16],[-.944,front,1.16]],paint,3,
         [[1,1],[0,1],[0,0],[1,0]])
    return np.array(tris,dtype="f")

class PickupRenderer:
    def __init__(self,params):
        self.ctx=moderngl.create_standalone_context()
        self.fb=self.ctx.simple_framebuffer((gs.WIDTH*2,gs.HEIGHT*2),components=4)
        self.prog=self.ctx.program(vertex_shader="""
        #version 330
        uniform mat3 view;uniform mat2 axes;uniform vec3 center,eye;
        in vec3 pos,norm,tint;in float kind;in vec2 uv;
        out vec3 N,P,C,L;out vec2 tc;flat out int M;
        void main(){P=vec3(axes*pos.xy,pos.z)+center; N=vec3(axes*norm.xy,norm.z);
        vec3 q=view*(P-eye);gl_Position=vec4(1474.*q.x/1152.,1474.*q.y/648.,q.z-.8,q.z);
        L=pos;C=tint;M=int(kind+.5);tc=uv;}""",fragment_shader="""
        #version 330
        uniform sampler2D grille,rim,envmap,sidePhoto,windshield,bonnet;uniform mat3 sideH;uniform float nose;uniform vec3 eye;
        in vec3 N,P,C,L;in vec2 tc;flat in int M;out vec4 frag;
        void main(){vec3 n=normalize(N),v=normalize(eye-P);if(dot(n,v)<0.) n=-n;
        float top=max(0.,n.z), light=dot(n,normalize(vec3(-.34,-.54,.77)));
        vec3 col=C*(.78+.16*light+.095*top);
        vec3 r=reflect(-v,n);vec3 env=texture(envmap,vec2(.5+.45*sin(atan(r.x,r.y)),clamp(.53-r.z*.64,.02,.96))).rgb;
        if(M==2)col=C*.57+env*.37;
        if(M==3)col=texture(grille,tc).rgb;
        if(M==4)col=texture(rim,tc).rgb*.96;
        if(M==5){vec3 q=sideH*vec3(L.y,L.z,1.);
        vec2 uv=(q.xy/q.z+.5)/vec2(640.,416.);
        col=texture(sidePhoto,uv).rgb*.98;}
        if(M==6){float v=clamp((L.z-1.34)/.62,0.,1.);
        vec2 uv=vec2(.5-L.x/(2.*mix(.996,.85,v)),1.-v);
        col=.97*texture(windshield,clamp(uv,0.,1.)).rgb+.03*env;}
        if(M==7){vec2 uv=vec2(.5-L.x/2.,(L.y-1.23)/(nose-1.23));
        col=texture(bonnet,clamp(uv,0.,1.)).rgb;}
        frag=vec4(col,1.);}""")
        buf=self.ctx.buffer(pickup_mesh(params[6]).tobytes())
        self.vao=self.ctx.vertex_array(self.prog,[(buf,"3f 3f 3f 1f 2f","pos","norm","tint","kind","uv")])
        ref=gs.ROOT/"side_reconstruction/observations/left_pillar"
        for name,s,coords,unit,size in [
            ("grille",372,[[543,188],[636,191],[636,234],[540,231]],0,(240,100)),
            ("windshield",398,[[394,129],[487,132],[470,166],[350,166]],3,(260,110)),
            ("bonnet",398,[[347,169],[469,171],[400,198],[257,193]],4,(260,120)),
            ("rim",406,[[191,287],[269,286],[263,367],[181,368]],1,(112,112))]:
            img=cv2.imread(str(ref/f"{s}.jpg"))
            src=(np.array(coords,dtype="f")+.5)*[img.shape[1]/640,img.shape[0]/416]-.5
            w,h=size
            mat=cv2.getPerspectiveTransform(src.astype('f'),np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
            teximg=cv2.warpPerspective(img,mat,size)[:,:,::-1]
            tex=self.ctx.texture(size,3,teximg.tobytes(),alignment=1);tex.repeat_x=False;tex.repeat_y=False
            setattr(self,name,tex);self.prog[name].value=unit
        side=cv2.imread(str(ref/"406.jpg"))[:,:,::-1]
        self.side_photo=self.ctx.texture((side.shape[1],side.shape[0]),3,side.tobytes(),alignment=1)
        axle=params[6]/2
        h=cv2.getPerspectiveTransform(np.float32([[axle,.414],[-axle,.414],[axle,1.34],[-axle,1.34]]),
            np.float32([[225,327],[513,257],[232,178],[516,175]]))
        self.prog["sideH"].write(h.T.astype("f").tobytes())
        self.prog["sidePhoto"].value=5;self.prog["nose"].value=float(axle+.91)
        self.env=self.ctx.texture((160,100),3);self.prog["envmap"].value=2

    def draw(self,center,axes,eye,view,seq):
        self.fb.use();self.fb.clear(0,0,0,0,depth=1);self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog["view"].write(view.T.astype("f").tobytes())
        self.prog["axes"].write(axes.astype("f").tobytes())
        self.prog["center"].value=tuple(center);self.prog["eye"].value=tuple(eye)
        env=cv2.resize(gs.picture("left_pillar",seq),(160,100))
        self.env.write(cv2.GaussianBlur(env,(7,7),2)[:,:,::-1].tobytes())
        self.grille.use(0);self.rim.use(1);self.env.use(2);self.windshield.use(3);self.bonnet.use(4);self.side_photo.use(5);self.vao.render()
        im=np.frombuffer(self.fb.read(components=4,alignment=1),np.uint8).reshape(gs.HEIGHT*2,gs.WIDTH*2,4)[::-1]
        return cv2.resize(im,(gs.WIDTH,gs.HEIGHT),interpolation=cv2.INTER_AREA)
