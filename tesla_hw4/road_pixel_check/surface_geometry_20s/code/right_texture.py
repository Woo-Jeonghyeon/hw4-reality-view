"""World-locked right lane image. Eligibility is determined at the observation time."""
from right_road import *
from clip import POSE,ROT
from lane_lock import ramp
from lane_sources import STUDY
from right_marks import marks
from render_review import LOCAL,INDEX,display_world,lookup
from collections import defaultdict
import json,sys


def confirmed(old,new,margin,value,previous):
    return (old==6)&(new==6)&(margin>=4)&(np.abs(value.astype('f')-previous)<69.)


def visibility(times,k):
    return np.where((times!=0)&(times<=k+1),np.where(times==k+1,.5,1.),0.).astype('f')


def axes_frame():
    m=np.load(STUDY/'levelled.npz')
    step=float(m['step']);axes=m['axes'];origin=m['origin']
    return axes,origin,step,tuple(m['shape'].astype(int))


def remap_grid(bev,x,y):
    return cv2.remap(bev,((x-XMIN)/DX).astype('f'),((y-YMIN)/DY).astype('f'),cv2.INTER_LINEAR)


def side_image(bev):
    lab=bev[:,:,3]
    valid=(lab==6)&(bev[:,:,4]>=4)
    # Filter before texture resampling. Only road samples may contribute.
    border=cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)
    out=np.empty((*lab.shape,4),'u1')
    out[:,:,:3]=bev[:,:,:3]
    out[:,:,3]=np.minimum(np.rint(35*border),255).astype('u1')
    return out


def bounds(k,axes,origin,step,shape,low,high):
    lim=np.array([[2.7,low],[11.3,low],[2.7,high],[11.3,high]])
    uv=(world_from_local(k,lim)@axes.T-origin)/step
    x0,y0=np.maximum(np.floor(uv.min(0)).astype(int),0)
    x1,y1=np.minimum(np.ceil(uv.max(0)).astype(int)+1,shape[::-1])
    v,u=np.mgrid[y0:y1,x0:x1]
    p=(np.stack((u,v),axis=2)*step+origin)@axes
    local=local_from_world(k,p)
    return (slice(y0,y1),slice(x0,x1)),p,local[:,:,0],local[:,:,1]


def make_texture(name='trial',lead=6.4,align=0.,front_weight=1.,height=1.,lateral_gain=None,guide=0.,edge_guard=0.):
    data=rectified(bool(height))
    axes,origin,step,shape=axes_frame()
    time=np.zeros(shape,'u2')
    opacity=np.zeros(shape,'u1')
    rgb=np.zeros((*shape,3),'u1')
    prior=None
    stats=defaultdict(int)
    if edge_guard:
        from right_warp import corrections
        models=corrections()
    if align:
        from right_warp import corrections,sample_warp
        models=corrections()
        if guide:
            from right_guide import adjustments,guided_uv
            delta=adjustments(lead,align,front_weight,lateral_gain)
        def warp(k,x,y):
            u,v=sample_warp(x,y,models[k],align,front_weight,lateral_gain)
            return guided_uv(u,v,x,models[k],delta[k],guide) if guide else (u,v)
    with source_clock(True):
        for k in frame_split()[0]:
            image=side_image(data[k,1])
            if prior is None:
                prior=(k,image);continue
            last,pic=prior
            prior=(k,image)
            # Revisit an unconfirmed point for up to four metres of travel.
            area,p,x,y=bounds(k,axes,origin,step,shape,lead-4.5,lead+.04)
            ok=(time[area]==0)&(x>2.95)&(y<=lead)&(y>=lead-4.5)
            if not ok.any():continue
            pts=local_from_world(last,p)
            if align:
                a=remap_grid(image,*warp(k,x,y))
                b=remap_grid(pic,*warp(last,pts[:,:,0],pts[:,:,1]))
            else:
                a=remap_grid(image,x,y)
                b=remap_grid(pic,pts[:,:,0],pts[:,:,1])
            good=confirmed(np.where(b[:,:,3]>37,6,0),np.where(a[:,:,3]>37,6,0),
                           a[:,:,3],a[:,:,1],b[:,:,1])
            alpha=ramp(x,3.05,3.82)*(1-ramp(x,9.0,10.4))*ramp(np.minimum(a[:,:,3],b[:,:,3]).astype('f'),37.,203.)
            if edge_guard:
                # Keep the white boundary and an asphalt margin. Do not replace
                # the whole shoulder with an oblique photo outside that edge.
                edge=models[k,0]
                alpha*=1.-ramp(x-edge,.30,.30+edge_guard)
            keep=ok&good&(alpha>.004)
            time[area][keep]=k+1
            opacity[area][keep]=np.rint(255*alpha[keep]).astype('u1')
            rgb[area][keep]=a[keep,:3]
            stats['accepted']+=int(keep.sum())
    ix=np.flatnonzero(opacity)
    m=dict(ix=ix.astype('i'),rgb=rgb.reshape(-1,3)[ix],opacity=opacity.ravel()[ix],time=time.ravel()[ix],
           step=step,axes=axes,origin=origin,shape=np.array(shape),count=np.full(len(ix),2,'u1'))
    np.savez(RDIR/(name+'.npz'),**m)
    print(name,'confirmed',len(ix),dict(stats),flush=True)
    return m


class Preview:
    """Cheap approximation for hypothesis screening only. Final metrics use WebGL."""
    def __init__(self,*names,fade=2):
        self.fade=fade
        self.blobs=[]
        valid=(LOCAL[:,0]>1.)&(LOCAL[:,0]<13.)&(LOCAL[:,1]<19.)
        self.points=LOCAL[valid]
        self.idx=INDEX[valid]
        for name in names:
            m=dict(np.load(RDIR/(name+'.npz')))
            c=np.zeros((*m['shape'],4),'u1')
            t=np.zeros(m['shape'],'u2')
            c.reshape(-1,4)[m['ix'],:3]=m['rgb']
            c[:,:,3].flat[m['ix']]=m['opacity']
            t.flat[m['ix']]=m['time']
            self.blobs.append((m['axes'],m['origin'],float(m['step']),c,t))

    def __call__(self,im,k):
        w=display_world(k,self.points)[:,:2]
        for axes,origin,step,c,t in self.blobs:
            uv=((w@axes.T-origin)/step).astype('f')
            p=lookup(c,uv)
            s=lookup(t,uv,True)
            visible=visibility(s,k) if self.fade==2 else ramp(k+2.-s,0.,self.fade)*(s>0)
            a=(p[:,3].astype('f')/255.*visible)[:,None]
            dst=im.reshape(-1,3)
            dst[self.idx]=np.rint(dst[self.idx]*(1.-a)+p[:,:3]*a).astype('u1')
        return im


if __name__=='__main__':
    make_texture(sys.argv[1],*map(float,sys.argv[2:]))
    from right_eval import evaluate
    evaluate(sys.argv[1],Preview(sys.argv[1]),frames=range(0,len(SEQ),3))
