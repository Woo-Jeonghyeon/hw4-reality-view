"""Source-only reference masks for nearby thin vertical structures.

Independent of training, geometry proposals and rendered pixels. The source image
is cylindrically rectified so image verticals follow the gravity axis of the fixed
rig. Apparent width, vertical span and visible lower end select large, foreground
members. These are proxies for proximity, not metric depth or human labels.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from functools import lru_cache
from pathlib import Path
import sys, json
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
sys.path.append(str(ROOT/'.gs_runtime'))
from hw4_fixed_calibration import physical_models
from calibrate_hw4_road import basis
cv2.setNumThreads(1)
MODELS=physical_models()
# Fixed angular raster, 450 samples per radian independent of sensor.
SCALE=450
SIGN=np.zeros(256,bool)
SIGN[[0,1,4,5,7,8,16,17,18,25,32,38,43,46,48,51,53,61,66,68,72,87,93,94,101,104,128,136,140]]=True
TREE=np.isin(np.arange(256),[4,72])

@lru_cache(maxsize=3)
def optical(c):
    f,yaw,pitch,roll,h,b=MODELS[c][:6]
    # Ray azimuth relative to the camera's axis, and angle of declination.
    a=np.deg2rad(yaw)
    u=np.arange(-1.02,1.02,1/SCALE)+a
    v=np.arange(-.65,.84,1/SCALE)
    rays=np.stack(np.broadcast_arrays(np.sin(u),np.cos(u),-np.tan(v)[:,None]),axis=2)
    xyz=rays@basis(yaw,pitch,roll).T
    z=xyz[:,:,2]
    f2=2*f/np.maximum(.00001,z+np.sqrt(z*z+4*b*np.sum(xyz[:,:,:2]**2,axis=2)))
    uv=xyz[:,:,:2]*f2[:,:,None]+[319.5,207.5]
    inside=(z>0)&(uv[:,:,0]>=1)&(uv[:,:,0]<639)&(uv[:,:,1]>=1)&(uv[:,:,1]<415)
    yy,xx=np.where(inside)
    crop=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
    uv[~inside]=-1
    return uv[crop].astype('f'),v[yy.min():yy.max()+1]

def source_rows(c,rgb,sem):
    uv,elevation=optical(c)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    image=cv2.remap(gray,uv,None,cv2.INTER_LINEAR,borderValue=125)
    label=cv2.remap(sem,uv,None,cv2.INTER_NEAREST,borderValue=254)
    # Pair the opposite horizontal gradients of each possible slender member,
    # requiring both flanks to contrast against the intervening core.
    smooth=cv2.GaussianBlur(image,(5,7),1.1,1.7).astype('f')
    edge=cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3,scale=.125)
    source=SIGN[label]
    result=[]
    for sign in (1,-1):
        light=sign*smooth
        opp=sign*edge
        peak=(opp==cv2.dilate(opp,np.ones((1,7),'u1')))&(opp>2.)
        dip=(opp==cv2.erode(opp,np.ones((1,7),'u1')))&(opp<-2.)
        yy,xx=np.where(dip)
        right=np.argwhere(peak)
        width=light.shape[1]
        key=right[:,0]*width+right[:,1]
        if not len(key):continue
        left=np.searchsorted(key,yy*width+xx+6)
        ids=(left[:,None]+np.arange(7)).clip(0,len(key)-1)
        ends=right[ids]
        ww=ends[:,:,1]-xx[:,None]
        ok=(ww>=6)&(ww<=65)&(ends[:,:,0]==yy[:,None])&(xx[:,None]>.8*ww)&(ends[:,:,1]+.8*ww<width-1)
        iy,ix=np.nonzero(ok)
        y=yy[iy];x=xx[iy];w=ww[iy,ix]
        lookup=lambda p:light[y,x+np.rint(w*p).astype(int)]
        center=(lookup(.30)+lookup(.5)+lookup(.7))/3
        contrast=np.minimum(lookup(-.32),lookup(1.32))-center
        core=x+w//2
        good=(contrast>15)&source[y,core]&(label[y,x]!=254)&(label[y,x+w]!=254)
        y,x,w,core,contrast=[z[good] for z in (y,x,w,core,contrast)]
        if not len(y):continue
        middle=np.zeros_like(label)
        middle[y,core]=1
        # Group continuous row pairs. Permit small gaps from branches or motion blur.
        middle=cv2.dilate(middle,np.ones((1,5),'u1'))
        middle=cv2.morphologyEx(middle,cv2.MORPH_CLOSE,np.ones((15,1),'u1'))
        middle=cv2.morphologyEx(middle,cv2.MORPH_OPEN,np.ones((15,1),'u1'))
        n,indices,stats,_=cv2.connectedComponentsWithStats(middle)
        group=indices[y,core]
        for j in np.flatnonzero(stats[:,3]>=51):
            if not j:continue
            selection=np.flatnonzero(group==j)
            if not len(selection):continue
            yy_order=np.argsort(-contrast[selection])
            jj=selection[yy_order]
            view=jj[np.unique(y[jj],return_index=True)[1]]
            y0=y[view];x0=x[view];w0=w[view]
            # Exclude crossing line pairs and transient branches before extent checks.
            reliable=(w0>=.67*np.median(w0))&(w0<=1.48*np.median(w0))
            view=view[reliable]
            if len(view)<36:continue
            y0=y[view];x0=x[view];w0=w[view]
            span=np.ptp(y0)+1
            size=np.median(w0)
            if len(y0)<.48*span or span<2.5*size or size<9: continue
            if elevation[y0[-1]]<.015:continue
            if np.std(core[view])>max(5,.42*size):continue
            if np.percentile(w0,90)>1.95*np.percentile(w0,10):continue
            material=label[y0,core[view]]
            ratio=TREE[material].mean()
            tree=sign==1 and ratio>=.50
            # For dark shapes exclude ambiguous shadow gaps. For bright ones
            # reject broad openings in canopies and house facades.
            if sign==1 and (not tree or np.median(contrast[view])<40):continue
            if sign<0 and (size/SCALE>.065 or span<3.8*size):continue
            area=[];flank=[];center=[]
            for r,s,t in zip(y0,x0,w0):
                inset=max(1,round(.2*t))
                row=uv[r,s+inset:s+t-inset+1]
                x1,y1=np.rint(row).astype(int).T
                ids=y1*640+x1
                keep=SIGN[sem[y1,x1]]
                area.append(np.unique(ids[keep]))
                loc=s+np.rint(np.array([-.32,.50,1.32])*t).astype(int)
                xp,yp=np.rint(uv[r,loc]).astype(int).T
                if np.any(xp<0) or np.any(yp<0):continue
                if np.any(sem[yp,xp]==254):continue
                center.append(yp*640+xp)
                region=np.r_[s-round(t*.5):s-round(t*.2),s+round(t*1.2):s+round(t*1.5)]
                region=region[(region>=0)&(region<uv.shape[1])]
                xf,yf=np.rint(uv[r,region]).astype(int).T
                clear=np.isin(sem[yf,xf],[2,3,6,9,11,13])&(xf>=0)&(yf>=0)
                flank.extend(yf[clear]*640+xf[clear])
            pixels=np.unique(np.concatenate(area))
            if len(pixels)<180:continue
            if not center: continue
            result.append(dict(group='trunk' if tree else 'bright',sign=sign,core=pixels,rows=area,
                flank=np.unique(np.asarray(flank,dtype=int)),centers=np.asarray(center,dtype=int),
                coordinates=(y0,x0,w0),ang_width=float(size/SCALE),ang_height=float(span/SCALE),
                bottom=float(elevation[y0[-1]]),tree_ratio=float(ratio),contrast=float(np.median(contrast[view]))))
    return result

def validation_frames():
    for filename in sorted((ROOT/'.orbit-review/rigfit').glob('val_*.npz')):
        _,k,c=filename.stem.split('_',2)
        assert int(k)%15==10
        with np.load(filename) as z:
            yield int(k),c,z['rgb'],z['sem']

def patch(frame,obj,mask=True):
    ii=obj['core']
    y,x=ii//640,ii%640
    cx=int(np.median(x));cy=int((y.max()+y.min())/2)
    cx=np.clip(cx,70,570);cy=np.clip(cy,115,301)
    pic=frame.copy()
    if mask:
        pic[y,x]=(pic[y,x].astype('f')*.55+np.array([255,230,0])*.45).astype('u1')
    return pic[cy-115:cy+115,cx-70:cx+70,:3].copy()
def source_audit():
    summary=[];crops=[];frames=0
    for k,c,image,labels in validation_frames():
        frames+=1
        obs=source_rows(c,image,labels)
        for x in obs:
            clean={a:b for a,b in x.items() if a not in ('coordinates','core','rows','flank','centers')}
            summary.append(dict(k=k,camera=c,n=len(x['core']),**clean))
            crop=patch(image,x)
            cv2.putText(crop,f"{c[0]}{k} {x['group']}",(3,18),0,.54,(255,245,180),1,cv2.LINE_AA)
            crops.append(crop)
    assert frames==120,frames
    if crops:
        while len(crops)%8:crops.append(np.zeros_like(crops[-1]))
        img=np.vstack([np.hstack(crops[i:i+8]) for i in range(0,len(crops),8)])
        cv2.imwrite(str(HERE/'source_mask_validation.jpg'),img[:,:,::-1])
    (HERE/'source_mask_validation.json').write_text(json.dumps(summary,indent=2))
    from collections import Counter
    print(frames,Counter((o['camera'],o['group']) for o in summary))
if __name__=='__main__':
    source_audit()
