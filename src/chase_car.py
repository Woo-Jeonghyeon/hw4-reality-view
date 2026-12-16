"""Draw the attributed Khronos Car Concept proxy at ego pose."""
import json
import struct
import moderngl
import numpy as np
import cv2
from scipy.spatial.transform import Rotation


def load_mesh(path, wheel_rig=False, neutral_steering=False):
    blob=path.read_bytes()
    size=struct.unpack_from('<I',blob,12)[0]
    doc=json.loads(blob[20:20+size])
    raw=memoryview(blob)[28+size:]
    def array(i):
        a=doc["accessors"][i]; v=doc["bufferViews"][a["bufferView"]]
        dt=np.dtype({5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a["componentType"]])
        dim={"VEC3":3,"SCALAR":1}[a["type"]]
        return np.ndarray((a["count"],dim),dtype=dt,buffer=raw,
            offset=v.get("byteOffset",0)+a.get("byteOffset",0),
            strides=(v.get("byteStride",dim*dt.itemsize),dt.itemsize))
    parts=[]
    landmarks={}
    groups=[]
    tires={}
    wheel_axes={}
    def visit(index,parent,wheel=None):
        node=doc["nodes"][index]
        node_name=node.get("name","")
        if node_name in ("WheelFrontL","WheelFrontR","WheelRearL","WheelRearR"):
            wheel=node_name
        mat=np.eye(4)
        if "matrix" in node: mat=np.reshape(node["matrix"],(4,4)).T
        else:
            mat[:3,3]=node.get("translation",[0,0,0])
            mat[:3,:3]=Rotation.from_quat(node.get("rotation",[0,0,0,1])).as_matrix()@np.diag(node.get("scale",[1,1,1]))
        mat=parent@mat
        if wheel is not None and node_name==wheel:
            wheel_axes[wheel]=mat[:3,0].copy()
        if "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                attr=prim["attributes"]; idx=array(prim["indices"]).ravel()
                p=array(attr["POSITION"])[idx]@mat[:3,:3].T+mat[:3,3]
                n=array(attr["NORMAL"])[idx]@np.linalg.inv(mat[:3,:3])
                if node.get("name"): landmarks[node["name"]]=p.mean(0)
                name=doc["materials"][prim["material"]].get("name","Interior")
                rgb,kind=[.15,.16,.17],0
                if "Paint 1" in name: rgb,kind=[.53,.66,.72],1
                elif "Paint 2" in name: rgb,kind=[.21,.28,.32],1
                elif name in ("Glass","Mirror"): rgb,kind=[.052,.083,.105],2
                elif name in ("Signallight","Brakelight"): rgb,kind=[.86,.045,.03],3
                elif name=="Headlight": rgb,kind=[.71,.83,.90],3
                elif name.startswith("Tire"): rgb=[.075,.078,.08]
                elif name in ("Rim2","Hardware","Disc"): rgb,kind=[.58,.62,.64],1
                elif name=="License": rgb=[.66,.70,.70]
                parts.append(np.column_stack([p,n,np.tile(rgb,(len(p),1)),np.full(len(p),kind)]))
                groups.append((wheel,"BrakePad" in node_name,len(p)))
                if wheel and name.startswith("Tire"):
                    tires.setdefault(wheel,[]).append(p)
        for child in node.get("children",[]): visit(child,mat,wheel)
    for node in doc["scenes"][0]["nodes"]: visit(node,np.eye(4))
    data=np.vstack(parts)
    forward=landmarks["BodyHeadlights"]-landmarks["BodyTaillights"]
    forward[1]=0; forward/=np.linalg.norm(forward)
    up=np.array([0.,1.,0.]);right=np.cross(forward,up)
    basis=np.array([right,forward,up])
    data[:,:3]=data[:,:3]@basis.T
    data[:,3:6]=data[:,3:6]@basis.T
    p=data[:,:3];lo=p.min(0);hi=p.max(0)
    origin=np.array([(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]])
    scale=4.68/(hi[1]-lo[1])
    p-=origin
    p*=scale
    if not wheel_rig:
        return data.astype('f')
    centers={}
    for name,parts_xyz in tires.items():
        xyz=(np.vstack(parts_xyz)@basis.T-origin)*scale
        centers[name]=(xyz.min(0)+xyz.max(0))/2
    rig=np.zeros((len(data),4),'f')
    start=0
    for wheel,pad,count in groups:
        if wheel:
            if neutral_steering and wheel.startswith("WheelFront"):
                # CarConcept is authored with steered front wheels. Remove its
                # display pose before spinning the mesh on the vehicle X axis.
                axle=basis@wheel_axes[wheel]
                axle*=np.sign(axle[0])
                c,s=axle[:2]/np.linalg.norm(axle[:2])
                unsteer=np.array([[c,-s],[s,c]])
                vertices=data[start:start+count]
                pivot=centers[wheel][:2]
                vertices[:,:2]=(vertices[:,:2]-pivot)@unsteer+pivot
                vertices[:,3:5]=vertices[:,3:5]@unsteer
            rig[start:start+count,:3]=centers[wheel]
            rig[start:start+count,3]=(2 if "Front" in wheel else 1)*(-1 if pad else 1)
        start+=count
    return np.column_stack([data,rig]).astype('f'),centers


class Vehicle:
    def __init__(self,ctx,path,neutral_steering=False,mesh_loader=load_mesh):
        self.ctx=ctx
        self.prog=ctx.program(vertex_shader="""
        #version 330
        in vec3 pos,norm,tint; in float kind; uniform mat3 basis; uniform vec3 trafficPaint;
        uniform vec3 eye; uniform float focal;
        in vec4 wheel; uniform float distanceM, steer, roll, pitch;
        out vec3 P,N,C; flat out int M;
        mat2 turn(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
        void main(){
          P=pos;N=norm;
          if(wheel.w!=0.){
            P-=wheel.xyz;
            if(wheel.w>0.){
              mat2 spin=turn(-distanceM/wheel.z);
              P.yz=spin*P.yz;N.yz=spin*N.yz;
            }
            if(abs(wheel.w)>1.){
              mat2 yaw=turn(-steer);
              P.xy=yaw*P.xy;N.xy=yaw*N.xy;
            }
            P+=wheel.xyz;
          }else{
            P.z-=.48;
            P.yz=turn(pitch)*P.yz;N.yz=turn(pitch)*N.yz;
            P.xz=turn(roll)*P.xz;N.xz=turn(roll)*N.xz;
            P.z+=.48;
          }
          vec3 q=basis*(P-eye);
          gl_Position=vec4(2.*focal*q.x/1152.,2.*focal*q.y/648.,q.z-.8,q.z);
          M=int(kind+.1);C=(M==4)?trafficPaint:tint;if(M==4)M=1;}
        """,fragment_shader="""
        #version 330
        in vec3 P,N,C; flat in int M; uniform vec3 eye; uniform sampler2D envmap; out vec4 frag;
        uniform bool usePhoto; uniform sampler2D sourcePhoto;
        uniform vec3 sourceEye; uniform mat3 sourceBasis; uniform vec2 sourceLens;
        uniform vec4 sourceAffine;
        void main(){vec3 n=normalize(N),v=normalize(eye-P),r=reflect(-v,n);
          vec3 l=normalize(vec3(-.45,-.5,1.));
          float sun=max(dot(n,l),0.);
          vec3 col=C*(.40+.48*sun+.17*max(0.,n.z));
          float f=pow(1.-max(dot(n,v),0.),3.);
          vec3 env=mix(vec3(.09,.12,.12),vec3(.76,.82,.84),smoothstep(-.13,.14,r.z));
          env+=.15*exp(-abs(r.z-.21)*15.);
          vec2 uv=vec2(.5+.47*sin(atan(r.x,r.y)),clamp(.5-.65*r.z,.03,.96));
          env=mix(env,texture(envmap,uv).rgb,.57);
          if(M==1) col=mix(col,env,.23+.40*f)+.14*pow(max(dot(r,l),0.),22.);
          if(M==2) col=C*.62+env*(.38+.52*f);
          if(M==3) col=C*(.85+.2*sun);
          if(usePhoto){
            vec3 q=sourceBasis*(P-sourceEye);
            float scale=2.*sourceLens.x/max(.01,q.z+sqrt(max(.0001,
              q.z*q.z+4.*sourceLens.y*dot(q.xy,q.xy))));
            vec2 px=(vec2(319.5,207.5)+q.xy*scale)*sourceAffine.xy+sourceAffine.zw;
            vec4 sampleRgb=texture(sourcePhoto,(px+.5)/vec2(640.,416.));
            float incidence=dot(n,normalize(sourceEye-P));
            float support=smoothstep(.05,.45,incidence)*sampleRgb.a*step(.1,q.z);
            col=mix(col,sampleRgb.rgb,.93*support);
          }
          frag=vec4(col,1.);}
        """)
        data,self.wheels=mesh_loader(path,wheel_rig=True,neutral_steering=neutral_steering)
        self.buf=ctx.buffer(data.tobytes())
        self.vao=ctx.vertex_array(self.prog,[(self.buf,'3f 3f 3f 1f 4f','pos','norm','tint','kind','wheel')])
        self.texture=ctx.texture((256,160),3)
        self.texture.filter=(moderngl.LINEAR,moderngl.LINEAR)
        self.prog['sourcePhoto'].value=1

    def environment(self,image):
        rgb=cv2.resize(image,(256,160),interpolation=cv2.INTER_AREA)[:,:,::-1]
        self.texture.write(cv2.GaussianBlur(rgb,(5,5),1.2).tobytes())
        self.texture.use(0)

    def draw(self,b,eye,focal,distance=0.,steer=0.,roll=0.,pitch=0.):
        for name,value in [('distanceM',distance),('steer',steer),('roll',roll),('pitch',pitch)]:
            self.prog[name].value=float(value)
        self.prog['basis'].write(b.T.copy().tobytes())
        self.prog['eye'].value=tuple(eye)
        self.prog['focal'].value=focal
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.vao.render(moderngl.TRIANGLES)
        self.ctx.disable(moderngl.DEPTH_TEST)
