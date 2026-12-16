"""Causal registration of near-field paint and adjacent road photos.

The old front-priority atlas stays under this pass. Each cell is published once.
Colour comes solely from road-labelled pixels; no generated paint or inpainting.
The map's packaging axes do not enter the vehicle pose or any camera model.

Rebuild in this directory with the existing HW4 rig and observed_surface files:
    python lane_lock.py
    python lane_exposure.py
    python pack_lane_lock.py
    python check_lane_cache.py
For a different recording or calibration, rebuild the model-specific caches.
"""
import argparse
import base64
import json
from pathlib import Path

from clip import CAMS, MODELS, SEQ, POSE, ROT, FIXED, cv2, frame, labels, np, source_clock
from fixed_floor import RegisteredFloor
from lane_sources import STUDY, observations, lifted, elevation
from render_review import lookup


def ramp(x,lo,hi):
    u=np.clip((x-lo)/(hi-lo),0.,1.)
    return u*u*(3.-2.*u)


class Guide:
    """A causal list of stripe centres in each transverse section of the map."""
    def __init__(self,rows,step):
        self.step=step
        self.bank={c:np.full((rows,8),np.nan,'f') for c in ['yellow','white']}
        self.age={c:np.full((rows,8),-10000,'i') for c in self.bank}
        self.n={c:np.zeros((rows,8),'i') for c in self.bank}
        self.slope={c:np.zeros((rows,8),'f') for c in self.bank}

    def accept(self,y,x,kind,k,front=None):
        bank=self.bank[kind]; age=self.age[kind]; n=self.n[kind]; slopes=self.slope[kind]
        x=np.asarray(x,dtype='f')
        slope=np.gradient(x,self.step) if len(x)>1 else np.zeros_like(x)
        diff=np.abs(bank[y]-x[:,None])
        angle=np.abs(np.arctan(slopes[y])-np.arctan(slope[:,None]))
        ok=(diff<.22)&(age[y]>=k-30)&(angle<np.deg2rad(12))
        dt=np.where(ok,diff,100.)
        slot=dt.argmin(1)
        found=ok.any(1)
        slot=np.where(found,slot,age[y].argmin(1))
        key=(y,slot)
        old=np.where(found,bank[key],x)
        counts=np.where(found,n[key],0)
        # Trust the new close observation, retaining continuity with the past.
        # Reject remote strokes rather than moving them towards the current one.
        shift=np.clip(old-x,-.085,.085)*np.minimum(.23,counts/(counts+1.))
        target=x+shift
        if front is not None:
            # Reuse a recent front centre at a pillar hand-off only if the
            # colour, lateral residual and tangent all agree in world space.
            age0=front.age[kind][y]
            old0=front.bank[kind][y]
            angle0=np.abs(np.arctan(front.slope[kind][y])-np.arctan(slope[:,None]))
            gap=np.abs(old0-x[:,None])
            verified=(front.n[kind][y]>=2)&(age0>=k-42)&(angle0<np.deg2rad(9))&(gap<.15)
            pos=np.where(verified,gap,100.).argmin(1)
            cross=np.where(verified.any(1),old0[np.arange(len(y)),pos],target)
            target+=np.clip(cross-target,-.08,.08)*.65
        write=age[key]<k
        key=(y[write],slot[write])
        bank[key]=target[write]
        age[key]=k; n[key]=counts[write]+1; slopes[key]=slope[write]
        return target,counts


class Memory:
    """No mutation after publication, including when a pillar comes into view."""
    def __init__(self,shape):
        self.shape=shape
        m=int(np.prod(shape))
        self.time=np.zeros(m,'uint16')
        self.rgb=np.zeros((m,3),'uint8')
        self.opacity=np.zeros(m,'uint8')
        self.count=np.zeros(m,'uint16')
        self.total=np.zeros(m,'f')
        self.weight=np.zeros(m,'f')
        self.mean=np.zeros((m,3),'f')
        self.best=np.zeros((m,3),'uint8')
        self.quality=np.zeros(m,'f')
        self.cam=np.zeros(m,'uint8')
        self.releases=[]

    def push(self,k,ii,rgb,weight,confidence,commit,cam=1):
        use=(self.time[ii]==0)&(weight>.035)&(confidence>.02)
        i=ii[use]
        if len(i)==0:return
        v=rgb[use]; w=weight[use]
        # No averaging across different cameras. A side source is admitted
        # only where a front source has never been published.
        other=self.cam[i]!=cam
        if other.any():
            j=i[other]
            self.total[j]=0;self.count[j]=0;self.weight[j]=0;self.quality[j]=0
            self.cam[j]=cam
        best=w>self.weight[i]
        self.best[i[best]]=np.clip(v[best]+.5,0,255)
        self.weight[i[best]]=w[best]
        total=self.total[i]+w
        self.mean[i]+=((v-self.mean[i])*(w/total)[:,None])
        self.total[i]=total
        self.count[i]+=1
        self.quality[i]=np.maximum(self.quality[i],confidence[use])
        self.commit(k,i[commit[use]])

    def commit(self,k,indices):
        eligible=(self.count[indices]>=2)&(self.time[indices]==0)
        j=indices[eligible]
        if not len(j):return
        top=self.best[j].astype('f')
        mix=self.mean[j]-top
        safe=1.-ramp(np.max(abs(mix),1),5.,17.)
        self.rgb[j]=np.clip(top+mix*safe[:,None]+.5,0.,255.)
        self.opacity[j]=np.rint(255*np.clip(self.quality[j],0.,1.))
        self.time[j]=k+1
        self.releases.append(j)

    def feather(self,step):
        """Compute the footprint from already observed source support.

        A cell can have support well before its best photograph is chosen.
        Its publication date is not the physical edge of a road.
        """
        if not self.releases:return
        points=np.concatenate(self.releases)
        self.releases.clear()
        h,w=self.shape
        pad=round(1.45/step)
        for c in np.unique(self.cam[points]):
            j=points[self.cam[points]==c]
            y,x=np.divmod(j,w)
            ya=max(0,y.min()-pad);yb=min(h,y.max()+pad+1)
            xa=max(0,x.min()-pad);xb=min(w,x.max()+pad+1)
            region=np.s_[ya:yb,xa:xb]
            support=(self.cam.reshape(h,w)[region]==c)&(self.count.reshape(h,w)[region]>0)
            strength=support*self.quality.reshape(h,w)[region]
            # Blur only confidence. Colour, position and paint width are untouched.
            blur=cv2.GaussianBlur(strength,(0,0),.32/step,
                                  borderType=cv2.BORDER_CONSTANT)
            confidence=blur[y-ya,x-xa]
            a=ramp(confidence,.29,.89)
            self.opacity[j]=np.rint(255*np.minimum(self.quality[j],a))


class Bake:
    def __init__(self,rig,step=.035):
        self.rig=rig;self.step=step
        # Choose a compact rectangle for storage only, from the frozen trajectory.
        pos=POSE[:,:2]
        f=np.linalg.svd(pos-pos.mean(0),full_matrices=False)[2][0]
        f*=np.sign(f@(pos[-1]-pos[0]))
        self.axes=np.array([[f[1],-f[0]],f])
        p=pos@self.axes.T
        self.origin=np.floor(p.min(0)-[12.,9.])
        self.width,self.height=np.ceil((p.max(0)+[12.,19.]-self.origin)/step).astype(int)
        self.guide={name:Guide(self.height,step) for name in CAMS}
        self.mem=Memory((self.height,self.width))
        self.stats={c:[] for c in CAMS}
        # Last unobstructed geometric distance at each lateral coordinate.
        # Real paint must also pass the separate semantic and colour checks.
        self.lateral=np.arange(-7.5,7.51,.025)
        xx,yy=np.meshgrid(self.lateral,np.arange(4.,20.,.025))
        uv=rig.drive.floor_uv('front',int(SEQ[0]),np.c_[xx.ravel(),yy.ravel()])
        u,v=uv.T
        usable=((u>5)&(u<635)&(v>202)&(v<412)).reshape(xx.shape)
        self.limit=np.where(usable,yy,99.).min(0)

    def traces(self,k,cam,records):
        guide=self.guide[cam]
        parts=[]
        lead=np.inf
        if cam=='front':
            for camera,t,_,w in records:
                if camera!=cam or t!='yellow' or len(w)<4:continue
                q=(w[:,:2]-POSE[k,:2])@ROT[k]
                visible=(q[:,1]>6.)&(q[:,1]<14.)
                if visible.sum()>=4:lead=min(lead,float(np.min(abs(q[visible,0]))))
        for c,t,uv,w in records:
            if c!=cam or len(w)<4:continue
            local=(w[:,:2]-POSE[k,:2])@ROT[k]
            x,y=local.T
            if cam=='front':
                allowed=(y>6.)&(y<14.)&(abs(x)<6.5)
                # A second yellow stripe across a median has its own side
                # observations. Do not let a marginal front view pre-empt it.
                if t=='yellow' and allowed.any() and abs(x[allowed]).min()>lead+1.25:continue
            else:
                allowed=(abs(x)<9.)&(y>-2.8)&(y<8.)
            if allowed.sum()<4:continue
            p=lifted(k,c,w[allowed])
            q=p[:,:2]@self.axes.T-self.origin
            if q[-1,1]<q[0,1]:q=q[::-1]
            if np.ptp(q[:,1])<.64 or np.ptp(q[:,0])>.6*np.ptp(q[:,1]):continue
            if (np.diff(q[:,1])<-.025).any():continue
            q=q[q[:,1].argsort()]
            if np.diff(q[:,1]).max()>.95:continue
            a,b=np.ceil(q[0,1]/self.step).astype(int),int(q[-1,1]/self.step)+1
            rows=np.arange(max(a,0),min(b,self.height))
            if len(rows)<6:continue
            raw=np.interp(rows*self.step,q[:,1],q[:,0])
            # Local linear continuation at each end. No bending straight paint
            # towards a zero-slope Gaussian padding boundary.
            pad=min(len(raw)-1,round(.45/self.step))
            ext=np.pad(raw,pad,mode='reflect',reflect_type='odd')
            smooth=cv2.GaussianBlur(ext[None,:],(2*pad+1,1),.16/self.step)[0,pad:-pad]
            if np.percentile(np.abs(raw-smooth),90)>.10:continue
            target,count=guide.accept(rows,smooth,t,k,self.guide['front'] if cam!='front' else None)
            parts.append((rows,raw,target,count,t))
            self.stats[c].append([k,t,len(rows),int((count>0).sum()),float(np.mean(abs(target-raw)))])
        return parts

    def observe(self,k,cam,records):
        prior=self.traces(k,cam,records)
        front=cam=='front'
        sign=-1. if cam=='left_pillar' else 1.
        # In the front camera the most detailed complete section of the line
        # is usually 6.5–10 m from the vehicle. Off-axis shots need more margin.
        if front:
            xlo,xhi,ylo,yhi=-6.55,5.5,5.75,14.0
        else:
            if not prior:return
            xlo,xhi=sorted((sign*2.1,sign*9.5))
            ylo,yhi=-1.5,9.
        tr=ROT[k].T@self.axes.T
        p=POSE[k,:2]@self.axes.T-self.origin
        box=(np.array([[x,y] for x in [xlo,xhi] for y in [ylo,yhi]])@tr+p)/self.step
        a,b=np.maximum(0,np.floor(box.min(0)).astype(int))
        c,d=np.minimum([self.width,self.height],np.ceil(box.max(0)).astype(int))
        if a>=c or b>=d:return
        iy,ix=np.mgrid[b:d,a:c]
        ii=iy*self.width+ix
        xx,yy=ix*self.step-p[0],iy*self.step-p[1]
        x=xx*tr[0,0]+yy*tr[0,1];y=xx*tr[1,0]+yy*tr[1,1]
        # A sample seen twice can leave a curved image border between shots.
        # Publish it on passing the near band even if this frame no longer
        # sees it. The evidence still comes from earlier road pixels.
        threshold=np.maximum(8.7,np.interp(x,self.lateral,self.limit)+.94) if front else 4.8
        self.mem.commit(k,ii[(y<threshold-.63)&(self.mem.cam[ii]==CAMS.index(cam)+1)])
        ok=(self.mem.time[ii]==0)&(x>xlo)&(x<xhi)&(y>ylo)&(y<yhi)
        if not ok.any():return
        # Apply the same continuous displacement to both edges of a marking
        # and to its adjacent asphalt. No synthesized stripe or colour strip.
        dx=np.zeros_like(x,'f');support=np.zeros_like(x,'f')
        for rows,raw,target,count,col in prior:
            lo=max(b,rows[0]-int(1.8/self.step));hi=min(d,rows[-1]+int(1.8/self.step)+1)
            if lo>=hi:continue
            r=slice(lo-b,hi-b)
            j=np.clip(np.arange(lo,hi)-rows[0],0,len(rows)-1)
            u=ix[r]*self.step-target[j,None]
            v=(iy[r]-rows[j,None])*self.step
            dist=np.sqrt(u*u+v*v)
            strength=(1.-ramp(dist,.83,3.3))*(1.-ramp(abs(v),.3,1.8))
            strength*=np.where(count[j,None]>0,1.,.72)
            use=strength>support[r]
            support[r]=np.maximum(support[r],strength)
            s=(raw-target)[j,None]*(1.-ramp(dist,.24,1.18))*(1.-ramp(abs(v),0.,.90))
            dx[r]=np.where(use,s,dx[r])
        if not front:ok&=support>.05
        if not ok.any():return
        i=ii[ok]; x=x[ok]; y=y[ok]; strength=support[ok]
        off=dx[ok]
        xy=np.stack((x+off*tr[0,0],y+off*tr[1,0]),axis=-1)
        world=xy@ROT[k].T+POSE[k,:2]
        z=elevation(k,world)
        eye=MODELS[cam][[6,7,4]]
        if np.any(z):
            xy=eye[:2]+(xy-eye[:2])*(eye[2]/(eye[2]-z))[:,None]
        uv=self.rig.drive.floor_uv(cam,int(SEQ[k]),xy)
        u,v=uv.T
        keep=(u>3)&(u<636)&(v>203)&(v<413)
        if not keep.any():return
        i=i[keep];x=x[keep];y=y[keep];strength=strength[keep];uv=uv[keep]
        mask=(labels(k,cam)==6).astype('uint8')
        valid=lookup(mask,uv,True)>0
        if not valid.any():return
        uv=uv[valid];i=i[valid];x=x[valid];y=y[valid];strength=strength[valid]
        im=frame(k,cam)
        border=lookup(cv2.distanceTransform(mask,cv2.DIST_L2,3),uv)
        rgb=lookup(im,uv).astype('f')
        u,v=uv.T
        edge=ramp(np.minimum(np.minimum(u,639-u),np.minimum(v-198,415-v)),2.,20.)
        clear=ramp(border,.7,5.)
        if front:
            margin=y-np.interp(x,self.lateral,self.limit)
            # A smooth kernel in metres stops the last source row producing
            # a repeated exposure stripe when a cell crosses the footprint.
            quality=np.exp(-.5*((margin-1.28)/1.14)**2)*ramp(margin,.00,.85)
            lateral=(1.-ramp(abs(x),5.25,6.35))*(1.-ramp(y,13.,14.))
            # Keep unmarked neighbouring road but do not force the entire image.
            alpha=np.maximum(.90*(1.-ramp(abs(x),1.55,3.45)),strength)*lateral
            commit=(margin<.94)|(y<8.7)
        else:
            quality=np.exp(-.5*((y-3.55)/1.85)**2)
            lateral=ramp(abs(x),2.2,3.8)*(1.-ramp(abs(x),8.25,9.48))
            alpha=lateral*strength
            commit=(y<threshold)
        weight=quality*edge*clear
        self.mem.push(k,i,rgb,weight,alpha*edge*clear,commit,CAMS.index(cam)+1)

    def save(self,path):
        m=self.mem
        idx=np.flatnonzero(m.time)
        summary={}
        for ci,cam in enumerate(CAMS):
            rows=self.stats[cam]
            sum_n=sum(t[2] for t in rows)
            summary[cam]=dict(cells=int(np.sum(m.cam[idx]==ci+1)),strokes=len(rows),
                              samples=sum_n,paired=sum(t[3] for t in rows),
                              correction_cm=round(100*sum(t[4]*t[2] for t in rows)/max(1,sum_n),3))
        print(summary,flush=True)
        np.savez_compressed(path,ix=idx.astype('i'),rgb=m.rgb[idx],time=m.time[idx],
                            opacity=m.opacity[idx],cam=m.cam[idx],count=m.count[idx],
                            origin=self.origin,axes=self.axes,shape=m.shape,step=self.step)
        path.with_suffix('.json').write_text(json.dumps(summary,indent=2))


def build(stop=600,name='lead'):
    data=observations()
    rig=RegisteredFloor()
    try:
        with source_clock(True):
            bake=Bake(rig)
            for k in range(stop):
                # Hold out one in three exposures from the new registration.
                if k%3==1:continue
                for cam in CAMS:bake.observe(k,cam,data[k])
                bake.mem.feather(bake.step)
                if k%60==0:print('Aligned',k,flush=True)
            bake.save(STUDY/(name+'.npz'))
    finally:rig.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stop',type=int,default=len(SEQ))
    parser.add_argument('--name',default='lead')
    args=parser.parse_args()
    build(args.stop,args.name)
