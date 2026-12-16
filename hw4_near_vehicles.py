"""Causal near vehicle refinement in the original calibrated camera frames."""
from dataclasses import replace
import math
import numpy as np

from hw4_frame_tracking import project,box_points
from hw4_vehicle_motion import angle,rot,wheels,wheel_peaks,local_pose,world_pose


def full_box(box):
    l,t,r,b=box
    return l>=3 and t>=3 and r<=637 and b<=413 and r-l>=28 and b-t>=19


def fit_box(seed,yaw,size,views):
    """Fit centre only. A wide lens can image points past the optical plane.

    Reject points outside the lens domain, rather than truncating the 3D box
    at the pinhole near plane. All inputs are from one synchronized exposure.
    """
    items=[(c,np.asarray(b,float),s)for c,b,s in views if full_box(b) and s>=.32]
    if not items:return None
    p=np.array(seed,float)
    vertices=box_points(np.zeros(2),rot(yaw).T,*size)
    diff=np.array([[0.,0.,0.],[.04,0.,0.],[0.,.04,0.]])[:,None,:]
    prior=np.eye(2)/(1.+.19*np.linalg.norm(p))**2
    for _ in range(5):
        A=prior.copy()
        b=A@(seed-p)
        count=0
        for c,box,score in items:
            uv,d=project(c,vertices[None]+[*p,0.]+diff)
            # The division lens is continuous at 90 degrees for k>0.
            # Keep the whole fit on the sensor-facing branch with a margin.
            if (d.min()<=.3 and c[5]<=0) or np.max(abs(uv-[319.5,207.5]))>410.:continue
            wh=box[2:]-box[:2]
            sigma=np.r_[1.5+.036*wh,2.+.105*wh]/math.sqrt(score)
            lo=uv.min(1);hi=uv.max(1)
            pred=np.column_stack(((lo+hi)*.5,hi-lo))
            error=(np.r_[(box[2:]+box[:2])*.5,wh]-pred[0])/sigma
            jac=((pred[1:]-pred[0])/(.04*sigma)).T
            weight=1/np.maximum(1.,np.abs(error)/2.5)
            A+=(jac.T*weight)@jac
            b+=jac.T@(weight*error)
            count+=1
        if not count:return None
        shift=np.linalg.solve(A,b)
        p+=shift/max(1.,np.linalg.norm(shift)/3.)
        if np.linalg.norm(shift)<.01:break
    return p


def fit_axles(seed,yaw,size,shape,views):
    """Associate visible tyres and solve x,y,heading jointly in pixel space."""
    start=np.r_[seed,yaw]
    p=start.copy()
    prior=np.diag([1/.35**2,1/.35**2,1/.13**2])
    for iteration in range(5):
        A=prior.copy()
        b=A@(start-p)
        axles=set()
        for c,peaks in views:
            if peaks is None or not len(peaks):continue
            feet=wheels(p[:2],rot(p[2]).T,size,c,shape)
            if feet is None:continue
            a=feet-p[:2]
            delta=np.array([[0.,0.],[.02,0.],[0.,.02]])[:,None]
            points=np.concatenate([feet+delta,(feet+.003*np.column_stack((a[:,1],-a[:,0])))[None]])
            uv,depth=project(c,np.pad(points,((0,0),(0,0),(0,1))))
            if depth[0].max()<.3:continue
            sep=np.linalg.norm(uv[0,0]-uv[0,1])
            if sep<32:continue
            bound=np.clip(sep*.18,12.,50.)
            distances=np.linalg.norm(peaks[:,None]-uv[0],axis=-1)
            for j in range(2):
                q=distances[:,j].argmin()
                if distances[q,j]>bound or distances[q,1-j]<=distances[q,j]:continue
                err=peaks[q]-uv[0,j]
                jac=((uv[1:,j]-uv[0,j])/np.array([.02,.02,.003])[:,None]).T
                w=1/(4.**2*max(1.,np.linalg.norm(err)/14.))
                A+=w*jac.T@jac
                b+=w*jac.T@err
                axles.add(j)
        if len(axles)<2:return None
        step=np.linalg.solve(A,b)
        p+=step
        if np.linalg.norm(step)<.001:break
    if abs(p[2]-yaw)>.32 or np.linalg.norm(p[:2]-seed)>.62:return None
    return p


class NearTracker:
    """One exposure at a time. The original tracker owns identity and visibility.

    The second filter consumes independent camera fits, never future poses.
    Holding the same visibility policy permits a paired comparison including
    short periods with no detection.
    """
    def __init__(self):
        from hw4_stable_vehicles import Stabilizer
        self.track=Stabilizer()
        self.last={}
        self.previous={}

    def step(self,ego,measurements,base,observations):
        inputs={i:adjusted(m,observations.get(i),acquired=(i in self.last and
                  self.last[i].segment==m['segment'] and self.last[i].state.count>6))
                for i,m in measurements.items()}
        result=self.track.step(ego,inputs)
        shown={}
        for i,old in base.items():
            d=result.get(i,old)
            if d.segment!=old.segment or d.body!=old.body:
                raise ValueError('Unexpected vehicle template change')
            prev=self.last.get(i)
            st=d.state
            if prev and prev.segment!=d.segment:prev=None
            z=st.observation
            feature=observations.get(i)
            if st.coast and prev:
                dt=(ego.seq-prev.state.seq)/self.track.tracker.rate
                x=prev.state.x.copy()
                x[:2]+=x[2:]*dt
                # At a one-exposure dropout use a bounded part of the
                # last measured displacement. Do not extrapolate this
                # extra term again or turn it into persistent velocity.
                older=self.previous.get(i)
                if (older and older.segment==d.segment and not prev.state.coast
                        and not older.state.coast and z.radius<28 and prev.status!='stopped'):
                    span=(prev.state.seq-older.state.seq)/self.track.tracker.rate
                    if 0.<span<.09:
                        err=(prev.state.x[:2]-older.state.x[:2])*dt/span-x[2:]*dt
                        x[:2]+=.5*err/max(1.,np.linalg.norm(err)/.38)
                st=replace(st,x=x,yaw=prev.state.yaw)
            elif (not st.coast and d.status!='stopped' and feature and feature[1] is not None
                  and z.radius<=10. and len(z.cameras)>1):
                # If the front and rear wheels straddle two views, give the
                # joint axle direction more weight than the filtered heading.
                xy,yaw=feature[1]
                disp=xy-st.x[:2]
                x=st.x.copy()
                x[:2]+=.5*disp/max(1.,np.linalg.norm(disp)/.09)
                theta=angle(st.yaw+.60*np.clip(angle(yaw-st.yaw),-.075,.075))
                if prev:
                    dt=(ego.seq-prev.state.seq)/self.track.tracker.rate
                    delta=angle(theta-prev.state.yaw)
                    theta=angle(prev.state.yaw+np.clip(delta,-1.25*dt,1.25*dt))
                st=replace(st,x=x,yaw=theta)
            shown[i]=damped(old,replace(d,state=st),prev)
        self.previous,self.last=self.last,shown
        return shown


def edge_box(seed,yaw,size,views):
    """One clipped horizontal edge leaves the full height and three contours."""
    for c,b,s in views:
        l,t,r,h=b
        if ((l<3)==(r>637) or t<3 or h>413 or h-t<38 or r-l<28 or s<.3):
            continue
        p=np.array(seed,float)
        verts=box_points(np.zeros(2),rot(yaw).T,*size)
        diff=np.array([[0.,0.,0.],[.04,0.,0.],[0.,.04,0.]])[:,None]
        prior=np.eye(2)/(1.+.23*np.linalg.norm(p))**2
        for _ in range(6):
            uv,d=project(c,verts[None]+[*p,0.]+diff)
            if (d.min()<=.3 and c[5]<=0) or np.max(abs(uv-[319.5,207.5]))>410:break
            pred=np.column_stack((uv.min(1),uv.max(1)))
            valid=np.array([l>=3 or pred[0,0]>l,True,r<=637 or pred[0,2]<r,True])
            sigma=(2.+.09*(h-t))/math.sqrt(s)
            err=(b-pred[0])[valid]/sigma
            jac=((pred[1:]-pred[0])[:,valid]/(.04*sigma)).T
            shift=np.linalg.solve(jac.T@jac+prior,jac.T@err+prior@(seed-p))
            p+=shift/max(1.,np.linalg.norm(shift)/2.)
            if np.linalg.norm(shift)<.01:return p
        else:return p
    return None

def tyre_bases(poly,box):
    """Use the midline of a large tyre's lower arc, not the first peak pixel."""
    peaks=wheel_peaks(poly,box)
    if peaks is None or box[2]-box[0]<165 or box[3]-box[1]<95:return peaks
    import cv2
    l,t,r,b=map(int,box)
    mask=np.zeros((b-t,r-l),np.uint8)
    cv2.fillPoly(mask,[(np.asarray(poly)-[l,t]).astype(np.int32)],1)
    bottom=mask.shape[0]-1-np.argmax(mask[::-1],axis=0)
    bottom[~mask.any(axis=0)]=0
    refined=peaks.astype(float)
    for j,(x,y) in enumerate(peaks):
        mids=[]
        for f in (.015,.035,.055,.08,.105):
            good=bottom>=y-t-f*(b-t)
            a=z=x-l
            while a>0 and good[a-1]:a-=1
            while z+1<len(good) and good[z+1]:z+=1
            if a<1 or z==len(good)-1 or z-a>.45*(b-t):continue
            mids.append(.5*(a+z)+l)
        if len(mids)>=2:refined[j,0]=np.median(mids)
    return refined

def damped(old,new,prev,weight=.4):
    """Low-pass only the innovation, not the vehicle's actual travel."""
    a,b=old.state,new.state
    if (prev is None or prev.segment!=new.segment or b.coast or new.status=='stopped'
        or (b.observation.contact and b.observation.radius<=10.)
        or b.count<=2 or b.observation.radius>=28 or np.linalg.norm(b.x[:2]-a.x[:2])<.001):
        return new
    v=prev.state
    dt=(b.seq-v.seq)/36.
    if not 0.<dt<=.09:return new
    predicted=v.x[:2]+.5*dt*(v.x[2:]+b.x[2:])
    delta=predicted-b.x[:2]
    x=b.x.copy()
    x[:2]+=weight*delta/max(1.,np.linalg.norm(delta)/.21)
    return replace(new,state=replace(b,x=x))


def features(ego,m,groups,models):
    z=m['obs']
    if z.radius>30 or not m['body']:return None
    p=local_pose(z.xy,z.yaw,ego.pose())
    views=[(models[c],b,s) for c,b,s in m['views']]
    box=fit_box(p[:2],p[2],z.size,views)
    if box is None and len(views)==1:box=edge_box(p[:2],p[2],z.size,views)
    ax=None
    if z.contact:
        peaks=[(models[c],tyre_bases(poly,obj['box'])) for c,obj,poly in groups]
        ax=fit_axles(p[:2],p[2],z.size,m['body']['shape'],peaks)
    return (world_pose([*box,p[2]],ego.pose())[0] if box is not None else None,
            world_pose(ax,ego.pose()) if ax is not None else None)
def adjusted(m,feature,weight=.88,acquired=False):
    """Preserve head-on geometry and use resolved sides for range and yaw."""
    z=m['obs']
    if feature is None or z.radius>=28:return m
    box,ax=feature
    blend=min(1.,(28.-z.radius)/8.)
    if ax is not None and z.radius<=10.:
        pos,yaw=ax
        return dict(m,obs=replace(z,xy=pos,yaw=yaw))
    if box is None or z.radius<9 or z.cameras==('front',):return m
    # Complete independent views already constrain the range. Replacing both
    # with a single rectangular silhouette loses wheel and bumper information.
    full=[(cam,b) for cam,b,s in m['views'] if full_box(b)]
    if len(full)>1:return m
    if full and full[0][0]=='back':
        b=full[0][1]
        if abs(.5*(b[0]+b[2])-319.5)<.65*(b[2]-b[0]):return m
    quality=weight*blend
    # A sudden large range change on a partial view is ambiguous if a
    # track already has a trajectory. Retain the original multi-view fit
    # but downweight jumps in depth once a vehicle is well established.
    if acquired and (z.clipped or z.border):
        scale=max(1.,np.linalg.norm(box-z.xy)/(.12*z.radius))
        quality/=scale**2
    cov=z.cov.copy()
    eigen=np.linalg.eigvalsh(cov)
    if eigen.min()>.18:
        cov*=max(.12,.18/eigen.min())
    return dict(m,obs=replace(z,xy=z.xy+quality*(box-z.xy),cov=cov))
