"""GPU renderer for 3D Gaussians with projected anisotropic covariance."""
import moderngl
import numpy as np


WIDTH, HEIGHT = 1152, 648
VERT = """
#version 330
in vec3 pos, axis_a, axis_b, rgb;
in float opacity;
uniform mat3 basis;
uniform vec3 eye;
uniform float focal;
out vec3 col;
out vec3 conic;
out float diameter, alpha;
vec2 jac(vec3 delta, vec3 p) {
    return focal*(delta.xy-p.xy*(delta.z/p.z))/p.z;
}
void main(){
    vec3 p=basis*(pos-eye);
    float z=max(0.1,p.z);
    gl_Position=vec4(2.*focal*p.x/1152.,2.*focal*p.y/648.,0.,z);
    vec2 a=jac(basis*axis_a,p), b=jac(basis*axis_b,p);
    vec3 n=cross(axis_a,axis_b);
    vec2 h=jac(basis*(n/max(1.e-8,length(n))*.16*min(length(axis_a),length(axis_b))),p);
    float xx=a.x*a.x+b.x*b.x+h.x*h.x+.36;
    float yy=a.y*a.y+b.y*b.y+h.y*h.y+.36;
    float xy=a.x*a.y+b.x*b.y+h.x*h.y;
    float det=max(.01,xx*yy-xy*xy);
    conic=vec3(yy,-xy,xx)/det;
    diameter=clamp(5.6*sqrt(.5*(xx+yy+sqrt((xx-yy)*(xx-yy)+4.*xy*xy))),2.,110.);
    gl_PointSize=diameter;
    if(p.z<.4) gl_Position=vec4(2.,2.,2.,1.);
    col=rgb; alpha=opacity;
}
"""
FRAG = """
#version 330
in vec3 col, conic;
in float diameter, alpha;
out vec4 frag;
void main(){
    vec2 q=(gl_PointCoord-.5)*diameter; q.y=-q.y;
    float k=q.x*q.x*conic.x+2.*q.x*q.y*conic.y+q.y*q.y*conic.z;
    if(k>8.) discard;
    frag=vec4(col,alpha*exp(-.5*k));
}
"""


class Renderer:
    def __init__(self):
        self.ctx=moderngl.create_standalone_context()
        self.fb=self.ctx.simple_framebuffer((WIDTH,HEIGHT),components=3)
        self.prog=self.ctx.program(vertex_shader=VERT,fragment_shader=FRAG)
        self.ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        self.ctx.blend_func=moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA

    def draw(self, data, eye, aim, focal, backdrop=None, vehicle=None, background=(.56,.62,.65)):
        f=aim-eye
        f/=np.linalg.norm(f)
        r=np.cross(f,[0,0,1])
        r/=np.linalg.norm(r)
        up=np.cross(r,f)
        b=np.asarray([r,up,f],dtype='f')
        self.prog["eye"].value=tuple(eye)
        self.prog["basis"].write(b.T.copy().tobytes())
        self.prog["focal"].value=focal
        self.fb.use()
        self.fb.clear(*background,alpha=0)
        for layer in (backdrop,data):
            if layer is None: continue
            z=np.sum((layer[:,:3]-eye)*f,axis=1)
            ids=np.flatnonzero(z>.8)
            ids=ids[np.argsort(-z[ids],kind='stable')]
            buf=self.ctx.buffer(np.ascontiguousarray(layer[ids],dtype='f').tobytes())
            vao=self.ctx.vertex_array(self.prog,[(buf,'3f 3f 3f 3f 1f','pos','axis_a','axis_b','rgb','opacity')])
            vao.render(mode=moderngl.POINTS)
            vao.release()
            buf.release()
        if vehicle is not None: vehicle.draw(b,eye,focal)
        result=np.frombuffer(self.fb.read(components=3,alignment=1),np.uint8).reshape(HEIGHT,WIDTH,3)[::-1].copy()
        return result


def pack(pos,a,b,color,alpha):
    shape=pos.shape
    arrays=[np.broadcast_to(x,shape) for x in (pos,a,b,color)]
    arrays.append(np.broadcast_to(alpha,shape[:-1])[...,None])
    return np.concatenate(arrays,axis=-1).reshape(-1,13).astype('f')
