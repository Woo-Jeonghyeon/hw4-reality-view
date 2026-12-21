"""Frame-local camera geometry and tracking shared by offline and streaming renderers."""
from functools import lru_cache
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from calibrate_hw4_road import basis
from refit_hw4_public import ground
from render_hw4_chase import ROOT


def rotations(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c,s,-s,c],axis=-1).reshape(-1,2,2)


class Reader:
    def __init__(self,cam,mapping,*,folder=None):
        directory = ROOT/'videos/clip_00' if folder is None else folder
        self.cap=cv2.VideoCapture(str(directory/f'{cam}.mp4'))
        self.mapping=mapping;self.next=0

    def read(self,seq):
        return cv2.resize(self.read_native(seq),(640,416),interpolation=cv2.INTER_AREA)

    def read_native(self,seq):
        index=self.mapping[seq]
        if self.next==0 or index<self.next:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,index);self.next=index
        while self.next<index:
            if not self.cap.grab():raise EOFError(seq)
            self.next+=1
        ok,img=self.cap.read();self.next+=1
        if not ok:raise EOFError(seq)
        return img


@lru_cache(maxsize=32)
def _projection_basis(yaw, pitch, roll):
    return basis(yaw, pitch, roll).T


def project(model, p):
    q=(np.asarray(p)-[model[6],model[7],model[4]]) @ _projection_basis(*model[1:4])
    z=q[...,2]
    scale=2*model[0]/np.maximum(.01,z+np.sqrt(np.maximum(.0001,z*z+4*model[5]*np.sum(q[...,:2]**2,axis=-1))))
    return [319.5,207.5]+q[...,:2]*scale[...,None],z


def box_points(center, orient, width, length, height):
    footprint=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[width/2,length/2]
    ring=footprint@orient+center
    return np.column_stack((np.tile(ring,(2,1)),np.repeat([0.,height],4)))


class ImageTracker:
    """Assign camera-local IDs using just the two latest boxes per track."""
    def __init__(self):
        self.active={}
        self.serial=0

    def step(self,seq,det):
        self.active={i:path for i,path in self.active.items() if seq-path[-1][0]<=8}
        ids=list(self.active)
        boxes=np.array([d['box'] for d in det],float).reshape(-1,4)
        matches={}
        if ids and len(det):
            predicted=[]
            for i in ids:
                path=self.active[i]
                s,box=path[-1]
                if len(path)>1:
                    prev,older=path[-2]
                    box=box+(box-older)*(seq-s)/(s-prev)
                predicted.append(box)
            a=np.array(predicted)[:,None,:]
            widths=np.maximum(4,a[:,:,2:]-a[:,:,:2])
            center_dist=np.linalg.norm(((a[:,:,:2]+a[:,:,2:])-(boxes[:,:2]+boxes[:,2:]))/(2*widths),axis=2)
            area_change=np.abs(np.log(np.maximum(1,(boxes[:,2:]-boxes[:,:2]).prod(1))/widths.prod(2)))
            cost=center_dist+.44*area_change
            for j,k in zip(*linear_sum_assignment(cost)):
                if cost[j,k]<.92:
                    matches[k]=ids[j]
        result=[]
        for k,box in enumerate(boxes):
            if k not in matches:
                self.serial+=1
            i=matches.get(k,self.serial)
            self.active[i]=[*self.active.get(i,[])[-1:],(seq,box)]
            result.append(i)
        return result


def fitted_center(model,bb,orientation,dims=(1.85,4.65,1.55)):
    l,t,r,b=bb
    xy=ground(model,np.array([(l+r)*.5,b-.5]))
    if not np.isfinite(xy).all() or np.linalg.norm(xy)>125:
        return None
    corners=box_points(np.zeros(2),orientation,*dims)
    def edges(xy):
        uv,depth=project(model,corners+np.r_[xy,0])
        return np.r_[uv.min(0),uv.max(0)]
    # Fit the visible four silhouette limits. Ground contact carries more weight
    # and clipped image edges carry no metric size information.
    weight=np.array([l>2,t>2,r<637,b<413],float)*[.85,.55,.85,1.5]
    for _ in range(4):
        base=edges(xy)
        jac=np.stack([(edges(xy+v)-base)/.08 for v in ([.08,0],[0,.08])],axis=1)
        delta=np.linalg.lstsq(jac*weight[:,None],(bb-base)*weight,rcond=None)[0]
        xy+=delta/max(1.,np.linalg.norm(delta)/4)
    if np.mean(abs((edges(xy)-bb)*weight))>max(8,.18*(r-l)):
        return None
    return xy
