"""A support map for the existing height-aware camera pass, never a color map.

All distances are in the current ego frame. The maps only select real projected
photos. They cannot introduce a stripe where there is no road-labelled donor.
"""
from collections import deque
import base64
import json
import sys
from clip import FIXED, MODELS, SEQ, cv2, np, source_clock, to_ego
from lane_sources import observations, lifted, STUDY
from lane_lock import ramp

H,W=168,160
PITCH=.125
ORIGIN=np.array([-10.,-5.])
Y,X=np.indices((H,W),dtype='f')
X=ORIGIN[0]+(X+.5)*PITCH
Y=ORIGIN[1]+(Y+.5)*PITCH


def sample_mask(image,x,y):
    a,b=np.floor((np.array([x,y])-ORIGIN)/PITCH).astype(int)
    return int(image[b,a])


def make_mask(records):
    # Strong support in the measured stripe and adjacent asphalt. Feather the
    # photo edge, without morphology or interpolation of the source colour.
    masks=np.zeros((2,H,W),'u1')
    for kind,p in records:
        if len(p)<2:continue
        x,y=p[:,:2].T
        span=np.ptp(y)
        if span<.58 or np.ptp(x)>.42*span:continue
        if y.max()<-2 or y.min()>17 or x.min()>11 or x.max()<-11:continue
        outer=kind=='yellow'
        if outer and x.min()>-3.4:continue
        if not outer and (abs(x).min()>4.2 or y.max()<3.):continue
        idx=np.argsort(y)
        pts=((p[idx,:2]-ORIGIN)/PITCH-.5).round().astype('i')
        cv2.polylines(masks[int(outer)],[pts],False,1,1,cv2.LINE_8)
    def band(a,start,end):
        if not a.any():return 0.
        d=cv2.distanceTransform(1-a,cv2.DIST_L2,5)*PITCH
        return 1.-ramp(d,start,end)
    # Never replace the primary yellow line with a competing side view.
    yellow=band(masks[1],.48,1.20)*ramp(-X,3.64,4.34)*ramp(Y,-1.75,.45)
    # At an oblique bearing, front and pillar donors alternate as their
    # footprint moves over the image border. Ease back toward the stable atlas.
    cx,cy=MODELS['left_pillar'][[6,7]]
    bearing=np.arctan2(Y-cy,np.maximum(1.,cx-X))
    yellow*=1.-.70*ramp(bearing,np.deg2rad(50.),np.deg2rad(62.))
    white=band(masks[0],.31,.83)*ramp(Y,3.55,5.5)*(1.-ramp(abs(X),3.6,4.35))
    return np.rint(255*np.maximum(yellow,white)*(1.-ramp(Y,13.5,15.8))).astype('u1')


def sequence(stop=600):
    src=observations()
    tracks=[]
    with source_clock(True):
        for k,rows in enumerate(src[:stop]):
            group=[]
            if k%3!=1:
                for cam,t,uv,w in rows:
                    if len(w)<4:continue
                    if t=='white' and cam!='front':continue
                    if t=='yellow' and cam=='right_pillar':continue
                    xy=to_ego(k,w)
                    keep=(xy[:,1]>-2.5)&(xy[:,1]<19.)&(abs(xy[:,0])<10.)
                    if t=='white':keep&=(xy[:,1]>6.)&(abs(xy[:,0])<4.25)
                    else:keep&=(xy[:,0]<-3.4)
                    if keep.sum()<3:continue
                    # Split any discontinuity instead of bridging a missing dash.
                    indices=np.flatnonzero(keep)
                    for ids in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1):
                        if len(ids)<3:continue
                        world=lifted(k,cam,w[ids])
                        if np.linalg.norm(np.diff(world[:,:2],axis=0),axis=1).max()>1.45:continue
                        group.append((t,world))
            tracks.append(group)
    recent=deque(maxlen=12)
    results=[]
    for k,group in enumerate(tracks):
        recent.append(group)
        results.append(make_mask([(kind,to_ego(k,p)) for batch in recent for kind,p in batch]))
    return np.stack(results)


def pack_masks(a):
    return a.reshape(24,25,H,W).transpose(0,2,1,3).reshape(24*H,25*W)


def unpack_masks(p):
    return p.reshape(24,H,25,W).transpose(0,2,1,3).reshape(600,H,W)


def export():
    layers=sequence(len(SEQ))
    assert layers.shape==(600,H,W)
    atlas=pack_masks(layers)
    ok,data=cv2.imencode('.png',atlas,[cv2.IMWRITE_PNG_COMPRESSION,6])
    assert ok
    np.testing.assert_array_equal(unpack_masks(cv2.imdecode(data,0)),layers)
    np.save(STUDY/'lane_support.npy',layers)
    target=FIXED/'joint_fit/lane_support.js'
    info=dict(origin=ORIGIN.tolist(),pitch=PITCH,size=[W,H],frames=len(SEQ),
              first=int(SEQ[0]),last=int(SEQ[-1]),columns=25,png=base64.b64encode(data).decode('ascii'))
    tmp=target.with_suffix('.tmp')
    tmp.write_text('window.laneEvidence='+json.dumps(info,separators=(',',':'))+';',encoding='ascii')
    tmp.replace(target)
    print('Photo support',target.stat().st_size,'bytes, frames with support',int((layers.max((1,2))>0).sum()))


if __name__=='__main__':export()
