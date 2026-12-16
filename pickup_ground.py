"""Build a common ground texture from unobstructed views of this five-second junction."""
import cv2
import numpy as np
from pickup_track import CAMERAS, POSES, OUT, project
import fit_hw4_gaussians as gs

ORIGIN=np.array([-52.,-17.],dtype="f")
STEP=.055
SIZE=(1120,800)

def make_atlas(reference):
    w,h=SIZE
    y,x=np.indices((h,w),dtype='f')
    world=np.stack((x,y),axis=-1)*STEP+ORIGIN
    # Average source colors in luminance bins so a dark vehicle seen in only
    # one view cannot win over repeated observations of the exposed pavement.
    nb=15
    counts=np.zeros((h,w,nb),np.float32)
    sums=np.zeros((h,w,nb,3),np.float32)
    for s in range(372,551,6):
        org,rot=POSES[s]
        local=np.empty((h,w,3),'f');local[:,:,:2]=(world-org)@rot;local[:,:,2]=0
        for c in ("left_pillar","back","front","left_repeater","right_pillar"):
            m=CAMERAS[c]
            uv,z=project(m,local)
            if c=="back":bottom=324
            else:bottom=382
            keep=(uv[:,:,0]>12)&(uv[:,:,0]<628)&(uv[:,:,1]>100)&(uv[:,:,1]<bottom)&(z>1.2)&(z<39)
            if not np.any(keep):continue
            yy,xx=np.where(keep);u,v=uv[yy,xx].T;d=z[yy,xx]
            img,mask=reference(c,s)
            cols=cv2.remap(img,((uv[:,:,0]+.5)*1.25-.5).astype('f'),((uv[:,:,1]+.5)*1.25-.5).astype('f'),cv2.INTER_LINEAR)[yy,xx]
            ui,vi=np.rint(u).astype(int),np.rint(v).astype(int)
            available=mask[vi,ui]==0
            if c=="front":
                l,t,r,b=gs.box(s);available&=~((u>=l-7)&(u<=r+7)&(v>=t-4)&(v<=b+7))
            if c=="left_pillar":
                # Additional passing passenger car. Mask it until its rear exits.
                knot=np.array([[372,358,360],[390,336,360],[402,318,360],[414,300,360],
                    [422,283,360],[430,244,360],[442,139,308],[450,61,241],[462,0,64],[470,0,0]])
                if s<470:
                    l,r=[np.interp(s,knot[:,0],knot[:,j])/.5625 for j in (1,2)]
                    available&=~((u>l-5)&(u<r+5)&(v>145)&(v<315))
            gray=cols@np.array([.114,.587,.299],dtype="f")
            edge=np.minimum.reduce([u-10,630-u,(v-40)*2,bottom-v])
            weight=np.clip(edge/42,.03,1)/(2.+d*d*.034)
            # Rear fisheye calibration at its extreme sides is less consistent.
            if c=="back":weight*=.65*np.clip((290-abs(u-320))/100,.04,1)
            weight*=np.clip((gray-46)/29,.015,1)*available
            bin_id=np.clip((gray//18).astype(int),0,nb-1)
            counts[yy,xx,bin_id]+=weight
            sums[yy,xx,bin_id]+=cols*weight[:,None]
    total=np.zeros_like(counts)
    total[:]=counts
    total[:,:,1:]+=.49*counts[:,:,:-1]
    total[:,:,:-1]+=.49*counts[:,:,1:]
    best=total.argmax(axis=2)
    yy,xx=np.indices((h,w))
    color=sums[yy,xx,best].copy()
    weight=counts[yy,xx,best].copy()
    for offset in [-1,1]:
        idx=np.clip(best+offset,0,nb-1)
        gain=.49*(idx!=best)
        color+=sums[yy,xx,idx]*gain[:,:,None]
        weight+=counts[yy,xx,idx]*gain
    atlas=np.uint8(np.clip(color/np.maximum(weight[:,:,None],1e-7),0,255))
    cv2.imwrite(str(OUT/"static_ground.png"),atlas)
    cv2.imwrite(str(OUT/"static_support.png"),np.uint8(np.clip(weight*400,0,255)))

if __name__=="__main__":
    from render_hw4_pickup import side,prepare_rear,reference
    side.setup(True);cv2.setNumThreads(2);prepare_rear()
    make_atlas(reference)
