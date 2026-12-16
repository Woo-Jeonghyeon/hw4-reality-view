"""Fit a shared local road surface from geometric witnesses, never validation images."""
import argparse
import pickle
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from clip import CACHE,CAMS,POSE,source_clock,intersect,screen,to_ego
from fixed_floor import RegisteredFloor
from markings import normal_dist


def fold(frame,block):
    """Alternating time blocks. The whole target fold stays out of the fit."""
    return (np.asarray(frame,dtype=int)//block)%2


class RigFloor:
    def from_front(self,j,uv):
        return intersect(j,'front',np.atleast_2d(uv))
    def per_metre(self,j,flat):
        from clip import MODELS,to_world
        origin=to_world(j,MODELS['front'][[6,7,4]])
        return (origin-flat)/origin[2]
    def project(self,k,cam,xyz):
        return screen(k,cam,np.atleast_2d(xyz))[0]
    def close(self):
        pass


def height_witnesses(floor,pairs,lanes):
    anchors=[]
    hs=np.linspace(-.32,.32,65)
    for row in pairs:
        k,j,ci=row[:3].astype(int)
        if row[7]<.76 or row[8]<.075:continue
        flat=floor.from_front(j,row[3:5])
        xyz=flat+floor.per_metre(j,flat)*hs[:,None]
        q=floor.project(k,CAMS[ci],xyz)
        dist=np.linalg.norm(q-row[5:7],axis=1)
        i=dist.argmin()
        if i in (0,len(hs)-1) or dist[i]>9:continue
        if np.linalg.norm(q[i+1]-q[i-1])/.02<35:continue
        anchors.append([k,j,*xyz[i],ci,0,1.,dist[i]])
    for r in lanes:
        j,k,cam,seg=[r[n] for n in ('j','k','cam','seg')]
        xs,ys=r['xs'],r['ys']
        # Keep at most a few nodes per stripe. A stripe constrains the normal
        # direction only. Evaluate directly at the projected (moving) column.
        for uv in seg[::max(1,len(seg)//5)]:
            flat=floor.from_front(j,uv)
            xyz=flat+floor.per_metre(j,flat)*hs[:,None]
            q=floor.project(k,cam,xyz)
            residual=q[:,1]-np.interp(q[:,0],xs,ys,left=np.nan,right=np.nan)
            if np.isfinite(residual).sum()<7:continue
            i=np.nanargmin(abs(residual))
            if i in (0,len(hs)-1) or abs(residual[i])>1.2:continue
            derivative=abs(residual[i+1]-residual[i-1])/.02
            if not np.isfinite(derivative) or derivative<24:continue
            anchors.append([k,j,*xyz[i],CAMS.index(cam),1 if r['kind']=='yellow' else 2,.8,abs(residual[i])])
    return np.array(anchors)


class Surface:
    def __init__(self,anchors,block):
        self.a=anchors
        self.tree=cKDTree(anchors[:,2:4])
        self.block=block

    @lru_cache(maxsize=50000)
    def node(self,k,ix,iy,offline):
        # Metric 1 m control lattice. Bilinear interpolation avoids switching
        # source observations at each display pixel.
        xy=np.array([ix,iy],float)
        a=self.a[self.tree.query_ball_point(xy,9.)]
        eligible=fold(a[:,0],self.block)!=fold(k,self.block)
        if not offline:eligible&=a[:,0]<k
        a=a[eligible]
        if len(a)<4:return 0.,False
        poses=POSE if offline else POSE[:k+1]
        nearest=np.argmin(((poses[:,:2]-xy)**2).sum(1))
        yaw=POSE[nearest,2]
        lateral=np.array([np.cos(yaw),-np.sin(yaw)])
        along=np.array([np.sin(yaw),np.cos(yaw)])
        delta=a[:,2:4]-xy
        x,y=delta@lateral,delta@along
        keep=(abs(x)<2.5)&(abs(y)<8)
        a,x,y=a[keep],x[keep],y[keep]
        if len(a)<4 or len(np.unique(a[:,0]))<2:return 0.,False
        cells,ixs=np.unique(np.floor(a[:,2:4]/.7).astype(int),axis=0,return_inverse=True)
        if len(cells)<3:return 0.,False
        p=np.array([np.median(np.c_[x,y,a[:,4]][ixs==i],axis=0) for i in range(len(cells))])
        if np.min(np.hypot(p[:,0],p[:,1]))>3.:return 0.,False
        w=np.exp(-.5*((p[:,0]/1.5)**2+(p[:,1]/4.)**2))
        A=np.c_[np.ones(len(p)),p[:,:2]]
        beta=np.zeros(3)
        for _ in range(4):
            residual=p[:,2]-A@beta
            weight=w*np.minimum(1,.045/np.maximum(abs(residual),.001))
            beta=np.linalg.solve(A.T@(weight[:,None]*A)+np.diag([.5,6.,9.]),A.T@(weight*p[:,2]))
            beta=np.clip(beta,[-.25,-.06,-.06],[.25,.06,.06])
        # Do not extend a height hypothesis across contradictory observations.
        if np.median(abs(p[:,2]-A@beta))>.09:return 0.,False
        return beta[0],True

    def heights(self,k,xy,offline=False):
        xy=np.atleast_2d(xy)
        ij=np.floor(xy).astype(int)
        f=xy-ij
        h=np.zeros(len(xy));support=np.zeros(len(xy))
        for dx,dy in ((0,0),(0,1),(1,0),(1,1)):
            w=(f[:,0] if dx else 1-f[:,0])*(f[:,1] if dy else 1-f[:,1])
            unique,inv=np.unique(ij+[dx,dy],axis=0,return_inverse=True)
            a=np.array([self.node(int(k),int(i),int(j),offline) for i,j in unique])[inv]
            h+=w*a[:,0];support+=w*a[:,1]
        return h,support

    def draw(self,k,j,cam,uv,floor,offline=False):
        flat=floor.from_front(j,uv)
        dh=floor.per_metre(j,flat)
        xyz=flat
        for _ in range(3):
            h,w=self.heights(k,xyz[:,:2],offline)
            xyz=flat+dh*h[:,None]
        return floor.project(k,cam,xyz),w,xyz


def score(data):
    for ci in (0,1,2):
        rows=data if ci==0 else data[data[:,2]==ci]
        es=[np.linalg.norm(rows[:,s:s+2]-rows[:,5:7],axis=1) for s in (10,12,14)]
        print('points',ci,len(rows),'causal support',int((rows[:,16]>.01).sum()),
              'median',np.round(np.median(es,axis=1),2),'p90',np.round(np.percentile(es,90,axis=1),2),flush=True)


def lane_scores(lanes):
    for cam in CAMS[1:]:
        for kind in ('yellow','white'):
            rows=[r for r in lanes if r['cam']==cam and r['kind']==kind]
            if not rows:continue
            errs=[]
            for r in rows:
                a=np.array(r['res']);ok=np.isfinite(a).all(0)
                if ok.sum()>=3:errs.append(np.median(abs(a[:,ok]),axis=1))
            if errs:print('paint',cam,kind,len(errs),np.round(np.median(errs,axis=0),2),flush=True)


def run(name,block):
    floor=RegisteredFloor() if name=='registered' else RigFloor()
    pairs=np.load(CACHE/'observations.npz')['pairs']
    lanes=pickle.loads((CACHE/'markings.pkl').read_bytes())
    output=f'{name}_{block}'
    try:
        with source_clock(True):
            if isinstance(floor,RegisteredFloor):floor.verify()
            anchors=height_witnesses(floor,pairs,lanes)
            np.save(CACHE/f'{name}_witness.npy',anchors)
            surface=Surface(anchors,block)
            print('witnesses',len(anchors),'points, yellow, white',np.unique(anchors[:,6],return_counts=True)[1],flush=True)
            table=[]
            for row in pairs:
                k,j,ci=row[:3].astype(int);cam=CAMS[ci]
                uv=row[3:5];flat=floor.from_front(j,uv)
                q0=floor.project(k,cam,flat)
                qc,w,xc=surface.draw(k,j,cam,uv,floor)
                qo,wo,xo=surface.draw(k,j,cam,uv,floor,True)
                table.append([*row,*q0[0],*qc[0],*qo[0],w[0],wo[0],xc[0,2],xo[0,2]])
            table=np.array(table)
            np.save(CACHE/f'{output}_points.npy',table)
            score(table)
            result=[]
            for r in lanes:
                k,j,cam,uv=[r[v] for v in ('k','j','cam','seg')]
                flat=floor.from_front(j,uv)
                q0=floor.project(k,cam,flat)
                qc,w,xc=surface.draw(k,j,cam,uv,floor)
                qo,wo,xo=surface.draw(k,j,cam,uv,floor,True)
                qs=[q0,qc,qo]
                es=[normal_dist(q,r['xs'],r['ys'],r['ny']) for q in qs]
                result.append({**r,'qs':qs,'res':es,'support':w,'xyz0':flat,'xyzc':xc})
            (CACHE/f'{output}_lanes.pkl').write_bytes(pickle.dumps(result))
            lane_scores(result)
    finally:
        floor.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--floor',choices=('registered','rig'),required=True)
    p.add_argument('--block',type=int,default=12)
    a=p.parse_args()
    run(a.floor,a.block)
