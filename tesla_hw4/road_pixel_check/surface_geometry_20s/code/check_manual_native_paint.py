"""Re-measure paint centres in native camera space on unchanged baseline supports.

The same marker identities and intervals come from the baseline cutouts. Only
colour samples from the unscaled camera file contribute to this second fit.
This is a sensitivity check; it is not an independent survey or a new camera fit.
"""
import os
os.environ['OPENCV_FFMPEG_THREADS']='2'
from pillar_manual_alignment import *
from scipy.ndimage import gaussian_filter1d

def projected(cam,points):
    xy=apply_h(points,GI)
    return project(MODELS[cam],np.column_stack((xy,np.zeros(len(xy)))))[0]

def to_line(t,x,h):
    if len(t)<8 or np.ptp(t)<6:return
    z=np.polyfit(t,x,1)
    for _ in range(3):
        d=x-np.polyval(z,t)
        sigma=1.483*np.median(abs(d))
        ok=abs(d)<max(.26,2.6*sigma)
        if ok.sum()<7 or np.ptp(t[ok])<5:return
        z=np.polyfit(t[ok],x[ok],1)
    m,b=z
    return lines.Line(m,b,min(t[ok]),max(t[ok]),np.median(abs(x[ok]-m*t[ok]-b)),ok.sum(),h)

def refine(img,cam,seg,horizontal,near=False):
    m,b,lo,hi=seg[:4]
    t=np.linspace(lo,hi,1+int((hi-lo)*2))
    q=np.c_[t,m*t+b] if horizontal else np.c_[m*t+b,t]
    normal=(np.array([-m,1.]) if horizontal else np.array([1.,-m])) / np.hypot(1,m)
    scale=np.array([img.shape[1]/640,img.shape[0]/416])
    center=(projected(cam,q)+.5)*scale-.5
    # Search orthogonally to the projected paint, in true native sensor pixels.
    v=np.gradient(center,axis=0)
    u=np.c_[v[:,1],-v[:,0]]
    u/=np.maximum(.0001,np.linalg.norm(u,axis=1,keepdims=True))
    d=np.sum(((projected(cam,q+normal)+.5)*scale-.5-center)*u,axis=1)
    u*=np.sign(d[:,None])
    # The nearest yellow stripe is up to 50+ native pixels wide on this rig.
    limit=68 if near else 26
    dist=np.arange(-limit,limit+.05,.5)
    pix=center[:,None,:]+dist[None,:,None]*u[:,None,:]
    valid=(np.min(pix[:,:,0],axis=1)>=1)&(np.max(pix[:,:,0],axis=1)<img.shape[1]-1)
    valid&=(np.min(pix[:,:,1],axis=1)>=1)&(np.max(pix[:,:,1],axis=1)<img.shape[0]-1)
    data=cv2.remap(img,pix.astype('f'),None,cv2.INTER_LINEAR).astype('f')
    ch_b,ch_g,ch_r=data.transpose(2,0,1)
    signal=(ch_b+.9*ch_g+ch_r)/2.9 if horizontal else .48*ch_g+.52*ch_r-ch_b
    sm=gaussian_filter1d(signal,1.65,axis=1)
    # Choose the paint ridge around the pre-existing mark, estimating background
    # separately on each side to keep the surrounding curb out of the centroid.
    left=np.median(sm[:,:14],axis=1);right=np.median(sm[:,-14:],axis=1)
    floor=np.maximum(left,right)
    central=abs(dist)<=(25 if near else 12)
    amplitude=sm[:,central].max(axis=1)-floor
    valid&=(amplitude>(10. if horizontal else 13.))
    a=sm-floor[:,None]-.45*amplitude[:,None]
    keep=(a>0)&(abs(dist)<limit-6)
    pos=np.argmax(np.where(keep,a,-1),axis=1)
    peak=np.zeros(len(t))
    for i in np.flatnonzero(valid):
        j=int(pos[i])
        l=r=j
        while l>0 and keep[i,l-1]:l-=1
        while r<len(dist)-1 and keep[i,r+1]:r+=1
        if r-l<3 or l<14 or r>=len(dist)-14:
            valid[i]=False;continue
        peak[i]=np.average(dist[l:r+1],weights=a[i,l:r+1])
    valid&=(abs(peak)<=np.maximum(4,abs(d)*2.8))
    uv=(center[valid]+peak[valid,None]*u[valid]+.5)/scale-.5
    if len(uv)<max(8,.45*len(q)):return
    projected_road=apply_h(ground(MODELS[cam],uv),G)
    t,x=projected_road.T if horizontal else projected_road.T[::-1]
    result=to_line(t,x,horizontal)
    if not result or result.hi-result.lo<.65*(hi-lo) or result.err>.58:return
    return uv,result,float(np.sum(np.linalg.norm(np.diff(center,axis=0),axis=1)))

def run():
    summary=json.loads((D/'before_after.json').read_text())
    sy=summary['rows']
    data={}
    readers=open_sources()
    try:
        for k,s in enumerate(SEQ):
            pics={}
            for cam in KEYS:
                r=sy[k][cam]
                if not r:continue
                entry=[]
                for j,sensor in enumerate(['front',cam]):
                    if sensor not in pics:pics[sensor]=readers[sensor].read_native(int(s))
                    v=refine(pics[sensor],sensor,r['segments'][j],cam==RP,cam==LR)
                    if v is None:break
                    entry.append(v)
                if len(entry)==2:
                    data[f'{cam}_{k}_f']=entry[0][0].astype('f')
                    data[f'{cam}_{k}_s']=entry[1][0].astype('f')
                    data[f'{cam}_{k}_n']=np.array([v[2] for v in entry])
            if not k%60:print('native paint',k,len(data)//3,flush=True)
    finally:
        for r in readers.values():r.cap.release()
    data['sourceSeq']=SEQ
    np.savez_compressed(D/'sensor_paint.npz',**data)

def metrics():
    summary=json.loads((D/'before_after.json').read_text())
    sy=summary['rows']
    data=np.load(D/'sensor_paint.npz')
    assert np.array_equal(data['sourceSeq'],SEQ)
    report={}
    for cam in KEYS:
        a=[]
        h=cam==RP
        for k,s in enumerate(SEQ):
            tag=f'{cam}_{k}'
            if tag+'_f' not in data:continue
            estimates=[]
            for name,sensor,adj in [('_f','front',Adjust()),('_s',cam,Adjust()),('_s',cam,HAND[cam])]:
                q=apply_h(ground(MODELS[sensor],data[tag+name]),adj.matrix()@G)
                t,x=q.T if h else q.T[::-1]
                estimates.append(to_line(t,x,h))
            if not all(estimates):continue
            f,old,new=estimates
            lo=max(old.lo,new.lo);hi=min(old.hi,new.hi)
            if hi-lo<7:continue
            p=(lo+hi)/2
            row=sy[k][cam]
            prior=row['middle']
            diffs=[float(g.at(p)-f.at(p)) for g in (old,new)]
            angle=[np.degrees(np.arctan(g.m)-np.arctan(f.m)) for g in (old,new)]
            # Sensitivity to the first or last 20% of a short segment.
            pred=[]
            q=apply_h(ground(MODELS['front'],data[tag+'_f']),G)
            t,x=q.T if h else q.T[::-1]
            for f1,f2 in [(0,.8),(.2,1)]:
                sel=(t>=np.quantile(t,f1))&(t<=np.quantile(t,f2))
                r=to_line(t[sel],x[sel],h)
                if r:pred.append(r.at(p))
            span=float(abs(pred[0]-pred[1])) if len(pred)==2 else np.nan
            a.append([k,s,*prior,*diffs,*angle,span,f.hi-f.lo,p-f.hi,*data[tag+'_n']])
        a=np.asarray(a)
        np.savetxt(D/f'native_{cam}.csv',a,delimiter=',',fmt='%.5f',
            header='k,seq,cut_old,cut_new,native_old,native_new,angle_old,angle_new,span20,visible_span,extension,front_native_len,side_native_len')
        result={}
        for i,j in ((0,600),(0,150),(150,300),(300,450),(450,600)):
            b=a[(a[:,0]>=i)&(a[:,0]<j)]
            if len(b):
                result[f'{i}-{j}']=dict(n=len(b),med_abs=np.nanmedian(abs(b[:,2:9]),axis=0).round(3).tolist(),
                   p90_abs=np.nanpercentile(abs(b[:,2:9]),90,axis=0).round(3).tolist(),
                   span20_n=int(np.isfinite(b[:,8]).sum()),better=int((abs(b[:,5])<abs(b[:,4])).sum()))
        report[cam]=result
        print(cam,result['0-600'])
        for k in [60,112,521,566]:
            if k in a[:,0]:print(k,a[a[:,0]==k,2:].round(2).ravel().tolist())
    (D/'native_paint.json').write_text(json.dumps(report,indent=1))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:run()
    metrics()
