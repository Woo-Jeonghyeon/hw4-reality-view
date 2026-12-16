"""Metric, exposure-time samples for automatic right-hand road reconstruction."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from clip import SEQ, cv2, np, frame, labels, source_clock, to_ego, to_world
from lane_sources import STUDY,elevation
from fixed_floor import RegisteredFloor

RDIR=STUDY/'right_study'
RDIR.mkdir(exist_ok=True)
DX=.04
DY=.08
XMIN=2.0
YMIN=-3.2
EYES=('front','right_pillar')


def uniform_grid():
    return np.meshgrid(XMIN+np.arange(241)*DX,YMIN+np.arange(321)*DY)


def world_from_local(k,xy):
    return to_world(k,xy)


def local_from_world(k,xy):
    return to_ego(k,xy)


def source_valid(uv,lab):
    u,v=uv.T
    return (u>3)&(u<636)&(v>203)&(v<411)&(lab==6)


def frame_split():
    frames=np.arange(len(SEQ))
    return frames[frames%3!=1],frames[frames%3==1]


def rectified(use_height=True):
    """BGR, source label (255 outside valid lens), margin from lens edge."""
    path=RDIR/('right_bev.npy' if use_height else 'right_plane.npy')
    if path.exists():return np.load(path,mmap_mode='r')
    tmp=path.with_suffix('.partial')
    xx,yy=uniform_grid()
    xyz=np.c_[xx.ravel(),yy.ravel(),np.zeros(xx.size)]
    out=np.lib.format.open_memmap(tmp,mode='w+',dtype='u1',shape=(len(SEQ),len(EYES),*xx.shape,5))
    rig=RegisteredFloor()
    try:
        with source_clock(True):
            for k in range(len(SEQ)):
                w=world_from_local(k,xyz)
                if use_height:w[:,2]=elevation(k,w)
                for j,cam in enumerate(EYES):
                    uv=rig.project(k,cam,w).astype('f')
                    uv[~np.isfinite(uv)]=-100
                    u,v=uv.T
                    xy=uv.reshape(*xx.shape,2)
                    dst=out[k,j]
                    dst[:,:,:3]=cv2.remap(frame(k,cam),xy,None,cv2.INTER_LINEAR)
                    lab=cv2.remap(labels(k,cam),xy,None,cv2.INTER_NEAREST)
                    lab[~source_valid(uv,6).reshape(xx.shape)]=255
                    dst[:,:,3]=lab
                    margin=np.minimum.reduce((u-3,636-u,v-203,411-v))
                    dst[:,:,4]=np.clip(margin,0,255).reshape(xx.shape).astype('u1')
                if k%100==0:print('Rectified',k,flush=True)
    finally:rig.close()
    out.flush()
    del dst,out
    tmp.replace(path)
    return np.load(path,mmap_mode='r')


if __name__=='__main__':print(rectified().shape)
