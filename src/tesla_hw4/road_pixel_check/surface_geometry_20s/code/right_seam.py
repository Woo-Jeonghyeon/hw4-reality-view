"""Space-time registration at the white outer line. No generated pavement.

Publish a row only after the last exposure it actually uses. Changes in a
later exposure can neither smooth an earlier row nor pull a past photo ahead.
"""
from right_road import *
from right_warp import corrections
from lane_lock import ramp
from clip import POSE, ROT
import sys


def anchor_to_previous(x,stamp,old,old_stamp,step,strength):
    d=(old-x)*step
    useful=(old_stamp>0)&(stamp>=old_stamp)&(abs(d)<.375)&np.isfinite(d)
    return x+np.where(useful,np.clip(d,-.235,.235)*strength/step,0.)


def smooth_ridge(x,stamp,step):
    """A one-sided metric fit, robust to sensor dropouts and height discontinuity."""
    weight=np.zeros(len(x));total=np.zeros(len(x))
    for offset in range(-int(1.8/step),int(.66/step)+1):
        x0=np.roll(x,-offset);t0=np.roll(stamp,-offset)
        if offset<0:t0[:-offset]=0
        if offset>0:t0[-offset:]=0
        diff=(x0-x)*step
        ok=(t0>0)&(t0<=stamp)&(abs(diff)<.29)&np.isfinite(diff)
        w=np.exp(-.5*(offset*step/.76)**2)*np.where(ok,1./(1.+(diff/.16)**2),0.)
        weight+=w;total+=np.where(ok,w*x0,0.)
    return np.where(weight>4.,total/np.maximum(weight,1.),x)


def planes(m):
    h,w=m['shape'];step=m['step']
    ids=m['ix']
    # Compact rolling strip rather than a full route image.
    x0=max(int((ids%w).min())-2,0); x1=min(int((ids%w).max())+3,int(w))
    shape=(h,x1-x0)
    ix=ids//w,ids%w-x0
    pic=np.zeros((*shape,3),'u1');pic[ix]=m['rgb']
    alpha=np.zeros(shape,'u1');alpha[ix]=m['opacity']
    t=np.zeros(shape,'u2');t[ix]=m['time']
    return x0,pic,alpha,t,ix


def identify(m,x0,rgb,alpha,t,lead):
    step=float(m['step'])
    n,w=alpha.shape
    gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY).astype('f')
    # Estimate the plausible corridor from the measured continuous mark.
    # Texture data and offsets are used only inside this causal publication.
    row=np.arange(n)
    times=np.min(np.where(t>0,t,65535),axis=1)
    times[times==65535]=0
    k=np.maximum(times.astype('i')-1,0)
    shape=m['axes']
    models=corrections()
    with source_clock(True):
        col=(POSE[k,:2]@shape[0]+(ROT[k,:,0]@shape[0])*models[k,0]+
            (ROT[k,:,1]@shape[0])*lead-m['origin'][0])/step-x0
    right=(col[:,None]+np.arange(-18,19)).round().astype('i')
    right=np.clip(right,10,w-11)
    y=row[:,None]
    val=gray[y,right];bright=np.minimum(val-gray[y,right-8],val-gray[y,right+8])
    # Both sides of paint must have been observed on road.
    good=(val>120)&(bright>8)&(alpha[y,right]>110)&(alpha[y,right-8]>20)&(alpha[y,right+8]>18)
    available=np.maximum.reduce([t[y,right],t[y,right-8],t[y,right+8]])
    good&=(available<=times[:,None]+1)
    score=np.where(good,bright-np.abs(right-col[:,None])*.49,-1000)
    peak=np.argmax(score,1)
    ix=right[row,peak]
    around=abs(right-ix[:,None])<5
    weighted=np.where(good&around,np.maximum(bright-6.,0.),0.)
    centre=(weighted*right).sum(1)/np.maximum(weighted.sum(1),.001)
    valid=(times>0)&(score[row,peak]>5.)&(weighted.sum(1)>16.)
    centre[~valid]=np.nan
    times=np.maximum(times,np.max(np.where(good,available,0),axis=1))
    times[~valid]=0
    return centre+x0,times


def adjust(name,out,lead,prior=None,blend=.83,smoothing=.86):
    m=dict(np.load(RDIR/(name+'.npz')))
    x0,rgb,alpha,clock,ix=planes(m)
    step=float(m['step'])
    centre,when=identify(m,x0,rgb,alpha,clock,lead)
    target=centre+(smooth_ridge(centre,when,step)-centre)*smoothing
    if prior is not None:target=anchor_to_previous(target,when,prior[0],prior[1],step,blend)
    shift=np.nan_to_num(target-centre)
    row,col=ix
    radius=abs(col+x0-np.nan_to_num(centre)[row])*step
    delta=shift[row]*(1.-ramp(radius,.24,1.03))
    dst=np.flatnonzero(abs(delta)>.015)
    r,c=row[dst],col[dst]
    u=np.clip(c-delta[dst],0,rgb.shape[1]-1.001)
    q=np.floor(u).astype(int);f=u-q
    # Only sample valid road texels. New time includes all material contributing
    # to a decision on this row. Leave the original boundary alpha untouched.
    good=(alpha[r,q]>=45)&(alpha[r,q+1]>=45)&(when[r]>0)
    changed=dst[good]
    value=rgb[r,q]*(1.-f[:,None])+rgb[r,q+1]*f[:,None]
    m['rgb'][changed]=np.rint(value[good]).astype('u1')
    m['time'][changed]=np.maximum.reduce([when[r],clock[r,c],clock[r,q],clock[r,q+1]])[good]
    np.savez(RDIR/(out+'.npz'),**m)
    print(out,len(changed),'texels',np.isfinite(centre).sum(),'rows',
          np.round(np.percentile(np.abs(shift)*step,[50,90,99])*100,1),'cm',flush=True)
    return target,when


def align(prefix,blend=.83,smoothing=.86):
    prev=None
    for src,lead in [('edge90',9.),('edge64',6.4),('edge37',3.7)]:
        prev=adjust(src,prefix+src[4:],lead,prev,blend,smoothing)


if __name__=='__main__':align(sys.argv[1],*map(float,sys.argv[2:]))
