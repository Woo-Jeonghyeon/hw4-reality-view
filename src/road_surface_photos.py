"""Blend observed near-field asphalt into the fixed road map, avoiding paint and objects."""
import cv2
import numpy as np
from pickup_track import CAMERAS, POSES, project
from refit_hw4_public import ground
import fit_hw4_gaussians as gs

def add_photos(base,axes,x0,y0,step,front,side_models):
    h,w=base.shape[:2];total=np.zeros((h,w),dtype='f');rgb=np.zeros_like(base)
    for s in range(372,551,6):
        pos,rot=POSES[s]
        for cam in ('front','right_pillar','left_pillar'):
            if cam=="left_pillar" and s<480:continue
            model=front if cam=="front" else side_models[cam]
            if cam=="front":l,t,r,b=19,270,621,397
            else:l,t,r,b=46,268,595,367
            # Tight bounding box keeps projection work proportional to each photo.
            uu,vv=np.meshgrid(np.linspace(l,r,22),np.linspace(t,b,6))
            xy=ground(model,np.stack((uu,vv),axis=-1)).reshape(-1,2)
            m=((xy@rot.T+pos)@axes.T-[x0,y0])/step
            lo=np.maximum(0,np.floor(np.nanmin(m,axis=0)-2)).astype(int)
            hi=np.minimum([w,h],np.ceil(np.nanmax(m,axis=0)+2)).astype(int)
            if np.any(hi<=lo):continue
            sl=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
            y,x=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
            road=np.stack((x0+x*step,y0+y*step),axis=-1)
            local=(road@axes-pos)@rot
            uv,d=project(model,np.dstack((local,np.zeros_like(x))))
            u,v=uv.transpose(2,0,1)
            edge=np.minimum.reduce((u-l,r-u,(v-t)*1.4,b-v))
            wt=np.clip(edge/23,0,1)*np.clip((25-d)/12,0,1)*(d>0.8)
            if cam=='front':
                a,top,right,bot=gs.box(s)
                wt[(u>a-8)&(u<right+8)&(v>top-10)&(v<bot+12)]=0
            im=cv2.imread(str(gs.ROOT/"side_reconstruction/observations"/cam/f"{s}.jpg"))
            col=cv2.remap(im,((u+.5)*im.shape[1]/640-.5).astype('f'),((v+.5)*im.shape[0]/416-.5).astype('f'),cv2.INTER_LINEAR)
            # Asphalt appearance only. Paint is reconstructed at measured coordinates.
            hsv=cv2.cvtColor(col,cv2.COLOR_BGR2HSV);gray=cv2.cvtColor(col,cv2.COLOR_BGR2GRAY)
            wt*=np.clip((145.-gray)/18,0,1)*np.clip((gray.astype('f')-62)/23,0,1)
            yellow=(hsv[:,:,0]>10)&(hsv[:,:,0]<48)&(hsv[:,:,1]>54)
            wt[yellow]=0
            wt*=1 if cam=='front' else .68
            rgb[sl]+=col*wt[:,:,None];total[sl]+=wt
    rgb/=np.maximum(.0001,total[:,:,None])
    mix=(.70*np.clip(total/.7,0,1))[:,:,None]
    return base+(rgb-base)*mix
