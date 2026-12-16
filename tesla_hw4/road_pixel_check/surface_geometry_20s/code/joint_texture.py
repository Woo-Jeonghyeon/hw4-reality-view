"""A shared offline texture for the measured part of the right shoulder.
Only the pillar supplies texture. The shape is constrained by both cameras.
No line is drawn and no time- or screen-specific offsets are used.
"""
import json,base64
from joint_geometry import WORK, KEYS, AXES, split, raw_observations, rays_of
from clip import cv2, np, screen, frame, labels, source_clock, SEQ, inside
from right_sidewalk import DEST
from scipy.ndimage import gaussian_filter1d

X=np.arange(5.,20.,.035)
Y=np.arange(0.,395.,.10)

def profile(rows,y):
    """X, Z, confidence at each station. Taper inside the two observed ends."""
    p=np.zeros((len(y),3))
    for tag in np.unique(rows[:,4]):
        r=rows[rows[:,4]==tag]
        ok=(y>=r[0,0])&(y<=r[-1,0])
        for i in range(3):
            p[ok,i]=np.interp(y[ok],r[:,0],r[:,i+1])
        p[ok,2]*=np.clip(np.minimum(y[ok]-r[0,0],r[-1,0]-y[ok])/1.7,0,1)
    return p

def gather(a,p,y):
    # Source residual at each surface intersection, in metres.
    out=np.zeros((2,len(y)))
    q=a[:,3]
    for _ in range(3):
        h=np.interp(q,y,p[:,1])
        q=a[:,3]+h*a[:,5]
    err=a[:,2]+h*a[:,4]-np.interp(q,y,p[:,0])
    valid=(abs(err)<.34)&(np.interp(q,y,p[:,2])>.22)
    ix=np.flatnonzero(valid);ix=ix[np.argsort(q[ix])]
    for v in np.split(ix,1+np.flatnonzero(np.diff(q[ix])>.76)):
        if len(v)<3 or np.ptp(q[v])<.60:continue
        take=(y>=q[v[0]])&(y<=q[v[-1]])
        med=np.median(err[v])
        robust=np.clip(err[v],med-.085,med+.085)
        out[0,take]=np.interp(y[take],q[v],robust)
        score=a[v,8]/(1+(err[v]/.14)**2)/(1+(a[v,6]/.14)**2)
        out[1,take]=np.interp(y[take],q[v],score)
    return out

def encode(pic):
    ok,data=cv2.imencode('.png',pic,[cv2.IMWRITE_PNG_COMPRESSION,6])
    assert ok
    return base64.b64encode(data).decode('ascii')

def make():
    data=np.load(WORK/'curves.npz')
    solid,curb=profiles=[profile(data[name],Y) for name in KEYS]
    measurements=[]
    for obs in raw_observations():
        a,_=split(obs)
        measurements.append(rays_of(a[a[:,1]==1]))
    xx=X[None,:]
    ys=Y[:,None]
    gap=curb[:,0]-solid[:,0]
    common=(solid[:,2]>.1)&(curb[:,2]>.1)
    # Discard implausible ordering, near crossings and unresolved duplicate edges.
    bad=common&((gap<.50)|(gap>2.8))
    for p in profiles:p[bad,2]=0.
    amount=np.clip((xx-solid[:,0,None])/np.maximum(gap[:,None],.5),0,1)
    amount[solid[:,2]==0]=1;amount[curb[:,2]==0]=0
    height=solid[:,1,None]*(1-amount)+curb[:,1,None]*amount
    # Preserve an unbroken surface and never leak exterior grass over the line.
    sw,ew=xx-solid[:,0,None],xx-curb[:,0,None]
    def soft(x):
        a=x.clip(0,1)
        return a*a*(3.-2.*a)
    s=soft((.82-abs(sw))/.42)*soft((solid[:,2,None]-.24)/.54)
    e=soft((ew+.63)/.38)*soft((1.55-ew)/.85)*soft((curb[:,2,None]-.26)/.50)
    e*=np.where(solid[:,2,None]>.15,soft((sw-.24)/.32),1.)
    # Offsets outside measurement support may never warp a neighbouring stripe.
    rgb=np.zeros((*height.shape,3),'f')
    den=np.zeros(height.shape,'f');count=np.zeros_like(den,dtype='i2')
    cam='right_pillar'
    observed=np.zeros(len(SEQ),int)
    with source_clock(True):
        for k in range(len(SEQ)):
            if k%3==1:continue
            (sd,sc),(ed,ec)=[gather(a[a[:,0]==k],p,Y) for a,p in zip(measurements,profiles)]
            y=np.flatnonzero((sc+ec)>.025)
            if not len(y):continue
            ws=s[y]*sc[y,None];we=e[y]*ec[y,None]
            weight=ws+we
            dx=(ws*sd[y,None]+we*ed[y,None])/np.maximum(weight,.0001)
            r,i=np.nonzero(weight>.008)
            if not len(i):continue
            j=y[r]
            xy=np.c_[X[i]+dx[r,i],Y[j]]@AXES
            uv,z=screen(k,cam,np.c_[xy,height[j,i]])
            ok=inside(uv,z,5)
            col,row=np.rint(uv).astype(int).T
            t=labels(k,cam)[row.clip(0,415),col.clip(0,639)]
            ok&=(t==6)|((ew[j,i]>-.26)&(we[r,i]>0)&np.isin(t,[9,11,13]))
            # A measured shoulder can be contaminated by wheels, vegetation
            # and sidewalk posts. Require valid ground labels in the source.
            w=weight[r,i][ok]**1.55
            if not len(w):continue
            src=cv2.remap(frame(k,cam),uv[ok].astype('f').reshape(-1,1,2),None,cv2.INTER_LINEAR)[:,0]
            target=(j[ok],i[ok])
            rgb[target]+=src*w[:,None]
            den[target]+=w
            count[target]+=1
            observed[k]=len(w)
    col=rgb/np.maximum(den,.0001)[:,:,None]
    opacity=soft((den-.008)/.13)*soft((count-1)/2.)*np.maximum(s,e)
    opacity*=np.minimum(1.,cv2.GaussianBlur((opacity>.03).astype('f'),(9,13),2.2))
    mask=np.rint(opacity*255).astype('u1')
    result=np.rint(col).clip(0,255).astype('u1')
    result[mask==0]=0
    # RGB stores valid texture, mask and height use a separate lossless RGB
    # texture. Keeping alpha separate avoids premultiplication in browsers.
    stamp=np.zeros_like(result)
    stamp[:,:,2]=mask
    stamp[:,:,1]=np.clip(np.rint(height*500)+128,0,255).astype('u1')
    payload=dict(axes=AXES.ravel().tolist(),start=[float(X[0]),float(Y[0])],step=[float(np.diff(X)[0]),float(np.diff(Y)[0])],
                 shape=[len(X),len(Y)],image=encode(result),stamp=encode(stamp))
    dest=DEST/'joint_texture.js'
    dest.write_text('window.jointTexture='+json.dumps(payload,separators=(',',':'))+';\n',encoding='ascii')
    np.savez_compressed(WORK/'joint_texture.npz',mask=mask,height=height.astype('f'),count=count,observed=observed)
    assert not observed[1::3].any() and (count[mask>0]>=2).all()
    print('frames',np.count_nonzero(observed),'mask',np.count_nonzero(mask),'area',np.count_nonzero(mask)*.0035,
          'rows with 50% opacity',np.sum(mask.max(1)>127),'size',dest.stat().st_size)

if __name__=='__main__':make()
