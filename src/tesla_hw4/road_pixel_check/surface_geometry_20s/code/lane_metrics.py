"""Evaluate the real 640x360 output, never the track used to generate it."""
import json
import sys
from pathlib import Path

from clip import SEQ, DISPLAY_POSE, cv2, np, to_ego, source_clock
from lane_sources import STUDY, observations
from render_review import EYE, TILT, FOCAL


def chase_uv(p):
    x,y,z=np.moveaxis(p-EYE,-1,0)
    c,s=np.cos(TILT),np.sin(TILT)
    scale=FOCAL/(c*y-s*z)
    return np.stack((319.5+scale*x,179.5-scale*(s*y+c*z)),-1).astype('f')


def independent():
    # Only the middle exposure of each triple is used to score new corrections.
    # The original atlas/GS may have seen these frames. This tests agreement
    # with original observations, not prediction of a completely unseen route.
    samples=[]
    src=observations()
    with source_clock(True):
        for j in range(1,len(SEQ),3):
            for c,t,uv,xyz in src[j]:
                if t!='yellow' or c=='right_pillar' or len(uv)<4:continue
                q=to_ego(j,xyz)
                if c=='front':
                    keep=(q[:,1]>=6.55)&(q[:,1]<=9.5)&(q[:,0]>-4.)&(q[:,0]<-1.)
                else:
                    keep=(q[:,1]>=-1.)&(q[:,1]<=4.)&(q[:,0]>-8.3)&(q[:,0]<-4.)
                if keep.sum()<3 or np.ptp(q[keep,1])<.4:continue
                if np.ptp(q[keep,0])>.55*np.ptp(q[keep,1]):continue
                # Keep distinct cross sections along continuous painted lines.
                part=xyz[keep]; local=q[keep]
                if local[-1,1]<local[0,1]:part,local=part[::-1],local[::-1]
                for y in np.arange(np.ceil(local[0,1]*2),np.floor(local[-1,1]*2)+1)/2:
                    world=[np.interp(y,local[:,1],part[:,col]) for col in range(3)]
                    samples.append([j,int(c!='front'),*world])
    return np.array(samples)


def witnesses(k,samples):
    local=to_ego(k,samples[:,2:])
    ok=(local[:,1]>-5.5)&(local[:,1]<14)&(abs(local[:,0])<9.)
    # At most one reference per half metre, per stripe, per output.
    tab={}
    for i in np.flatnonzero(ok):
        j,side=samples[i,:2]
        key=(int(side),round(local[i,1]*2))
        if key not in tab or abs(j-k)<abs(samples[tab[key],0]-k):tab[key]=i
    ref=np.array(list(tab.values()),int)
    return ref,local[ref]


DX=np.arange(-32,33,dtype='f')*.025
def profile(im,xyz):
    pts=xyz[:,None,:]+np.stack([DX,DX*0,DX*0],-1)
    uv=chase_uv(pts)
    valid=np.all((uv[:,:,0]>1)&(uv[:,:,0]<638)&(uv[:,:,1]>1)&(uv[:,:,1]<358),axis=1)
    b,g,r=cv2.remap(im,uv,None,cv2.INTER_LINEAR).astype('f').transpose(2,0,1)
    signal=.5*(r+g)-b
    mask=(signal>=18)&(r-b>12)&(g-b>9)&(g>66)
    result=[]
    for s,m,valid_row in zip(signal,mask,valid):
        if not valid_row:result.append([0,0,np.nan,0,0]);continue
        a,b=np.where(np.diff(np.r_[0,m,0])==1)[0],np.where(np.diff(np.r_[0,m,0])==-1)[0]
        peaks=[]
        for i,j in zip(a,b):
            if (j-i)<2:continue
            center=float(np.average(DX[i:j],weights=s[i:j]-14))
            peaks.append((float(s[i:j].max()),center,i,j))
        if not peaks:result.append([1,0,np.nan,0,0]);continue
        peaks.sort(reverse=True)
        top,center,i,j=peaks[0]
        split=any((abs(center-c)>.18 and max(i-r,l-j)>=2 and h>=.40*top) for h,c,l,r in peaks[1:])
        result.append([1,1,center,int(split),top])
    return np.asarray(result)


def summary(a):
    if not len(a): return {}
    valid=a[:,6]>0
    ok=valid & (a[:,7]>0)
    err=np.abs(a[ok,8])
    out=dict(frames=len(np.unique(a[valid,0])),sections=int(valid.sum()),detected=int(ok.sum()),
             within_12cm=int((err<.12).sum()),double=int(a[ok,9].sum()),
             double_frames=len(np.unique(a[ok&(a[:,9]>0),0])),
             median_cm=round(float(100*np.median(err)),2) if len(err) else None,
             p90_cm=round(float(100*np.percentile(err,90)),2) if len(err) else None,
             chroma=round(float(np.median(a[ok,10])),1) if len(err) else None)
    # Timesteps refer to the same withheld physical centre, regardless of viewpoint.
    b=a[ok]; b=b[np.lexsort((b[:,0],b[:,1]))]
    use=(np.diff(b[:,0])==1)&(np.diff(b[:,1])==0)
    jump=np.abs(np.diff(b[:,8])[use])
    out.update(pairs=len(jump),jumps=int((jump>.1).sum()))
    return out


def score(name,refs):
    folder=STUDY/name
    records=[]
    for k in range(len(SEQ)):
        image=cv2.imread(str(folder/f'{k:03}.png'))
        assert image is not None and image.shape==(360,640,3)
        ids,at=witnesses(k,refs)
        if len(ids):
            scores=profile(image,at)
            records.append(np.c_[np.full(len(at),k),ids,refs[ids,:2],at[:,:2],scores])
    a=np.vstack(records)
    np.save(STUDY/(name+'_eval.npy'),a)
    out={}
    for side,code in [(0,'inside'),(1,'outside')]:
        b=a[a[:,3]==side]
        for lo,hi in [(0,600),(0,120),(120,300),(300,600)]:out[f'{code}_{lo}_{hi}']=summary(b[(b[:,0]>=lo)&(b[:,0]<hi)])
        for lo,hi in [(-6,0),(0,6),(6,10),(10,14)]:out[f'{code}_y{lo}_{hi}']=summary(b[(b[:,5]>=lo)&(b[:,5]<hi)])
    (STUDY/(name+'_eval.json')).write_text(json.dumps(out,indent=2))
    for key in ['inside_0_600','inside_0_120','outside_0_600']:
        print(name,key,out[key],flush=True)


if __name__=='__main__':
    refs=independent()
    for name in sys.argv[1:]:score(name,refs)
