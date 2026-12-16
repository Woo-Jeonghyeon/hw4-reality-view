"""Incremental source appearance and mesh shared by both vehicle renderers."""
from dataclasses import dataclass, field
import cv2
import numpy as np
from hw4_frame_tracking import box_points, project
from calibrate_hw4_road import basis
import base64


STATIONS=np.linspace(-1,1,17)
# A metric prior until the track supplies a useful side view. Both ends are
# initially symmetric because a single head-on mask cannot show the rear.
PRIOR=np.interp(abs(STATIONS),[0,.4,.77,1],[1.58,1.55,1.10,.86])


@dataclass
class Appearance:
    roof: np.ndarray=field(default_factory=lambda:PRIOR.copy())
    paint: np.ndarray=field(default_factory=lambda:np.full(3,.40))
    length: float=4.65
    width: float=1.88
    samples: int=0
    world: np.ndarray|None=None
    velocity: np.ndarray=field(default_factory=lambda:np.zeros(2))
    last: int=0

    @property
    def dimensions(self):
        return self.width,self.length,float(self.roof.max())

    def observe(self,image,det,model,center,orientation):
        l,t,r,b=det['box']
        w,h=r-l,b-t
        poly=np.asarray(det['poly'],np.int32)-[l,t]
        mask=np.zeros((h,w),np.uint8)
        cv2.fillPoly(mask,[poly.astype(np.int32)],1)
        band=mask.copy()
        band[:int(.48*h)]=0
        band[int(.75*h):]=0
        band[:,:int(.10*w)]=0
        band[:,int(.90*w):]=0
        pixels=image[t:b,l:r][band>0]
        if len(pixels)>8:
            # A representative observed body pixel preserves chroma and rejects
            # most dark wheel/window and bright highlight samples.
            lum=pixels@np.array([.114,.587,.299])
            q0,q1=np.percentile(lum,[30,80])
            chosen=pixels[(lum>=q0)&(lum<=q1)]
            if len(chosen):
                rgb=np.median(chosen,axis=0)[::-1]/255
                self.paint+= (1 if self.samples==0 else .22)*(np.clip(rgb*1.22,.035,.98)-self.paint)
        self.samples+=1
        if min(l,t,640-r,416-b)<3 or w<30 or h<15:
            return
        ray=model[6:8]-center
        side=abs(ray@orientation[0])/max(.001,np.linalg.norm(ray))
        if side<.48:
            return
        # Intersect the observed upper silhouette with vertical sample lines
        # along the camera-facing side. This retains a bed step or sloping roof
        # as observed, without assigning the instance a body-style label.
        near=np.sign(ray@orientation[0])*self.width*.39*orientation[0]
        xy=center+near+STATIONS[:,None]*self.length*.47*orientation[1]
        floor=project(model,np.column_stack((xy,np.zeros(len(xy)))))[0]
        top=project(model,np.column_stack((xy,np.full(len(xy),2.0))))[0]
        columns=np.rint(.5*(floor[:,0]+top[:,0])-l).astype(int)
        has=mask.any(0)
        good=(columns>=0)&(columns<w)
        col=np.clip(columns,0,w-1)
        good&=has[col] & ((floor[:,1]-top[:,1])>5)
        measured=2*(floor[:,1]-(mask.argmax(0)[col]+t))/np.maximum(1,floor[:,1]-top[:,1])
        if good.sum()<7:
            return
        smooth=np.convolve(np.pad(np.clip(measured,.76,2.45),(1,1),mode='edge'),[.18,.64,.18],'valid')
        weight=.27*side*det['score']
        self.roof[good]+=weight*(smooth[good]-self.roof[good])
        # Estimate length only where the complete side silhouette is visible.
        uv,_=project(model,box_points(center,orientation,*self.dimensions))
        if side>.72:
            self.length+=.12*(np.clip(self.length*w/max(1,np.ptp(uv[:,0])),3.65,6.1)-self.length)


def mesh_topology():
    """Fixed triangle connectivity. Only the observed dimensions change."""
    # A ring is traced around each transverse section, starting at the sill.
    ring=np.array([[-.88,.0],[-1.,.13],[-.98,.51],[-.81,.91],[-.62,1.],
                   [.62,1.],[.81,.91],[.98,.51],[1.,.13],[.88,0.]])
    n=len(ring)
    triangles=[]
    for j in range(len(STATIONS)-1):
        for a in range(n):
            b=(a+1)%n
            q=np.array([j*n+a,j*n+b,(j+1)*n+b,(j+1)*n+a])
            triangles.extend([q[[0,1,2]],q[[0,2,3]]])
    for offset in [0,(len(STATIONS)-1)*n]:
        triangles.extend([[offset,offset+i,offset+i+1] for i in range(1,n-1)])
    return ring,np.array(triangles)


RING,TRI=mesh_topology()


def make_mesh(state):
    w,length,_=state.dimensions
    ys=STATIONS*length*.5
    half_width=w*.5*(1-.13*abs(STATIONS)**4)
    x=half_width[:,None]*RING[:,0]
    y=np.broadcast_to(ys[:,None],x.shape)
    tire_r=np.clip(length*.074,.29,.42)
    wheel_y=length*.30
    clearance=np.sqrt(np.maximum(0,(tire_r*1.13)**2-(np.abs(ys)-wheel_y)**2))
    bottom=.32+clearance
    z=bottom[:,None]+(state.roof-bottom)[:,None]*RING[:,1]
    pts=np.stack((x,y,z),axis=2).reshape(-1,3)[TRI]
    center=pts.mean(1)
    normals=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])
    normals/=np.maximum(1e-7,np.linalg.norm(normals,axis=1))[:,None]
    normals[(normals*(center-[0,0,.83])).sum(1)<0]*=-1
    body=np.zeros((len(TRI),3,14),'f')
    body[:,:,:3]=pts
    body[:,:,3:6]=normals[:,None,:]
    body[:,:,9]=4
    windows=(center[:,2]>1.04)&(abs(center[:,1])<length*.36)&(abs(normals[:,2])<.82)
    body[windows,:,6:9]=[.065,.095,.11]
    body[windows,:,9]=2
    return np.concatenate((body.reshape(-1,14),wheels(w,length,tire_r,wheel_y)))


def unit_wheel():
    angles=np.arange(17)*2*np.pi/16
    circle=np.column_stack((np.cos(angles),np.sin(angles)))
    rings=[np.column_stack((np.full(17,x),circle*r)) for x,r in
           ((-.10,1),(.10,1),(.11,.65),(.115,0))]
    points=[];colors=[]
    for j in range(3):
        for i in range(16):
            q=np.array([rings[j][i],rings[j][i+1],rings[j+1][i+1],rings[j+1][i]])
            points.extend(q[[0,1,2,0,2,3]])
            colors.extend([[.065,.07,.075] if j<2 else [.44,.45,.46]]*6)
    return np.array(points),np.array(colors)


WHEEL,WHEEL_COLORS=unit_wheel()


def wheels(width,length,radius,axle):
    offsets=np.array([[sgn*width*.45,y,radius] for sgn in (-1,1) for y in (-axle,axle)])
    result=np.zeros((4,len(WHEEL),14),'f')
    result[:,:,:3]=WHEEL*[1,radius,radius]
    result[:2,:,0]*=-1
    result[:,:,:3]+=offsets[:,None,:]
    result[:,:,3]=np.sign(offsets[:,0,None])
    result[:,:,6:9]=WHEEL_COLORS
    return result.reshape(-1,14)


def observed_surface(image,det,model,center,orient,dimensions):
    """Current source pixels and calibrated object-local projection for WebGL."""
    bounds=np.array(det["box"])
    l,t,r,b=bounds
    mask=np.zeros((b-t,r-l),np.uint8)
    cv2.fillPoly(mask,[np.array(det["poly"],np.int32)-[l,t]],255)
    mask=cv2.erode(mask,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    factor=min(1.,160/(r-l),128/(b-t))
    size=(max(1,round((r-l)*factor)),max(1,round((b-t)*factor)))
    rgb=cv2.resize(image[t:b,l:r],size,interpolation=cv2.INTER_AREA).astype(np.uint16)
    alpha=cv2.resize(mask,size,interpolation=cv2.INTER_AREA)>210
    packed=((rgb[:,:,2]>>3)<<11)|((rgb[:,:,1]>>3)<<6)|((rgb[:,:,0]>>3)<<1)|alpha
    projection=surface_projection(bounds,model,center,orient,dimensions)
    if projection is None:return None
    return dict(size=size,rgba=base64.b64encode(packed.astype("<u2").tobytes()).decode(),**projection)


def surface_projection(bounds,model,center,orient,dimensions):
    """Map the clipped camera patch to the vehicle at the exposure time."""
    l,t,r,b=bounds
    corners=box_points(center,orient,*dimensions)
    uv,depth=project(model,corners)
    if min(depth)<.15:return None
    lo,hi=uv.min(0),uv.max(0)
    scale=np.clip((bounds[2:]-bounds[:2])/np.maximum(1,hi-lo),.82,1.22)
    shift=.5*(bounds[:2]+bounds[2:]-scale*(lo+hi))
    clipped=(bounds[:2]<2)|(bounds[2:]>=[638,414])
    scale[clipped]=1
    shift[clipped]=0
    local=np.eye(3)
    local[:2,:2]=orient
    return dict(eye=(local@(np.r_[model[6:8],model[4]]-np.r_[center,0])).tolist(),
                axes=(basis(*model[1:4])@local.T).T.ravel().tolist(),lens=[model[0],model[5]],
                rect=[int(l),int(t),int(r-l),int(b-t)],affine=np.r_[scale,shift].tolist())


def viewer_mesh():
    # Preserve the original triangle topology while encoding the variable
    # roof height and wheel clearance parametrically for a shared GPU buffer.
    s=Appearance()
    mesh=make_mesh(s)
    n=len(TRI)*3
    xyz=mesh[:,:3].copy()
    station=np.rint((xyz[:n,1]/s.length+.5)*16).astype(int)
    rad=np.clip(s.length*.074,.29,.42)
    def sill(y):
        return .32+np.sqrt(np.maximum(0,(rad*1.13)**2-(abs(y)-s.length*.30)**2))
    base=sill(xyz[:n,1])
    xyz[:n,2]=(xyz[:n,2]-base)/(s.roof[station]-base)
    xyz[n:,2]/=rad
    xyz[:,0]/=s.width
    xyz[:,1]/=s.length
    # tc.x is the original material: 4 paint, 2 glass, 0 wheels.
    return np.column_stack((xyz,mesh[:,6:9],mesh[:,9],np.zeros(len(mesh)))).astype("<f4")


# Coarse solids for mask comparison. The two-piece cargo profile preserves
# the cab-to-box height step, and the pickup has a separate open bed.
TEMPLATES={
    "pickup":(2.04,5.75,1.99,[( -1,.67),(-.37,.67),(-.28,1),(.19,1),(.44,.68),(.94,.64),(1,.58)]),
    "cargo":(2.48,7.4,3.2,[(-1,1),(.55,1),(.55,.81),(.93,.81),(1,.65)]),
    "round":(1.88,4.65,1.58,[(-1,.54),(-.77,.70),(-.4,.97),(0,1),(.4,.97),(.77,.70),(1,.54)]),
}

def profile_vertices(width,length,height,stations):
    # Separate adjacent sections so concave bed/cab gaps survive projection.
    return np.array([[[width*x,length*y/2,z] for x in (-.5,.5) for z in (.18,height*h)]
                     for y,h in stations])

PROFILES={name:profile_vertices(*spec) for name,spec in TEMPLATES.items()}

def classify_profile(image_box,polygon,model,center,orient):
    l,t,r,b=image_box
    if min(l,t,640-r,416-b)<3 or r-l<38 or b-t<18:return None
    mask=np.zeros((48,72),np.uint8)
    cv2.fillPoly(mask,[np.rint((np.asarray(polygon)-[l,t])*[71/(r-l),47/(b-t)]).astype("i4")],1)
    scores={}
    for name,points in PROFILES.items():
        for sign in (1,-1):
            xy=points[:,:,:2]@(sign*orient)+center
            uv,depth=project(model,np.dstack((xy,points[:,:,2])))
            if np.min(depth)<.2:return None
            lo=uv.min(axis=(0,1));hi=uv.max(axis=(0,1))
            pixels=np.rint((uv-lo)*[71,47]/np.maximum(hi-lo,1)).astype("i4")
            shape=np.zeros_like(mask)
            for a,d in zip(pixels,pixels[1:]):
                cv2.fillConvexPoly(shape,cv2.convexHull(np.vstack((a,d))),1)
            iou=np.sum(mask&shape)/max(1,np.sum(mask|shape))
            aspect=np.log(max(.01,(hi[0]-lo[0])/(hi[1]-lo[1]))/((r-l)/(b-t)))
            scores[name,sign]=float(iou-.09*min(2,abs(aspect)))
    return scores


def choose_truck_shape(track,observation,models,origin,rotation):
    if track["cls"]!=7:return None
    cam=observation["key"][0]
    det=observation["det"]
    scores=classify_profile(det["box"],det["poly"],models[cam],origin,rotation)
    if scores:
        # Detector already selected the truck class. A generic curved body is
        # the fallback when neither cargo shape explains the mask.
        pickup=max(scores["pickup",1],scores["pickup",-1])
        cargo=max(scores["cargo",1],scores["cargo",-1])
        l,t,r,b=det["box"]
        support=(r-l)*(b-t)*det["score"]
        track["shape_support"]=max(support,track.get("shape_support",0))
        if track.get("shape") and support<.45*track["shape_support"]:
            return track["shape"]
        delta=pickup-cargo
        track["shape_margin"]=.8*track.get("shape_margin",delta)+.2*delta
        track["shape_samples"]=track.get("shape_samples",0)+1
        if track["shape_samples"]>=3 and max(pickup,cargo)>.67 and abs(track["shape_margin"])>.018:
            track["shape"]="pickup" if track["shape_margin"]>0 else "cargo"
    return track.get("shape")
