"""Measure the centers of three identifiable interior bars in the projected photos."""
import cv2
import numpy as np
import check_hw4_road_pixels as diag

def center(im,ok,normal,guess):
    y=int(np.argmin(abs(diag.NORMAL-normal)))
    select=(abs(diag.LATERAL-guess)<.86)
    x=np.flatnonzero(select)
    if y<4 or y+4>=len(im) or not np.all(ok[y-3:y+4,x]):return None
    line=np.mean(im[y-3:y+4,x],axis=0)
    line=cv2.GaussianBlur(line.reshape(1,-1),(9,1),1.5).ravel()
    low,high=np.percentile(line,[20,85])
    if high-low<15:return None
    threshold=low+(high-low)*.52
    edges=np.diff(np.r_[0,(line>=threshold).astype(int),0])
    candidates=[]
    for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
        width=(b-a)*diag.PIX
        if a<2 or b>=len(line)-2 or not .23<width<.94:continue
        mid=float(np.mean(diag.LATERAL[x[a:b]]))
        if abs(mid-guess)<.52:candidates.append(mid)
    return candidates[0] if len(candidates)==1 else None

def observations(c,s):
    im,ok=diag.patch(c,s);im=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    rows={}
    for bar,nominal in enumerate([7.7,9.59,11.54]):
        points=[]
        for n in np.arange(-3.3,-.46,.14):
            hint=nominal+.14*(n+1.35)+(.38 if c==diag.CAMS[1] else 0.)
            value=center(im,ok,n,hint)
            if value is not None:points.append((n,value))
        if len(points)>2:rows[bar]=np.array(points)
    return rows

def correspondences(f,r):
    front=observations("front",f);right=observations(diag.CAMS[1],r)
    rows=[]
    for bar,a in front.items():
        if bar not in right:continue
        for n,v in right[bar][::3]:
            if a[0,0]<=n<=a[-1,0]:
                slope,inter=np.polyfit(a[:,0],a[:,1],1)
                rows.append((bar,n,v,float(inter+slope*n),float(slope),float(a[0,0]),float(a[-1,0])))
    return rows
