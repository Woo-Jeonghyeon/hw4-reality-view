"""Probe unpainted intervals bracketed by independently observed white dashes."""
from right_eval import *
from clip import ROT,POSE


def gaps():
    samples=[]
    src=marks()
    imgs=rectified()
    with source_clock(True):
        for k in frame_split()[1]:
            gray=cv2.cvtColor(imgs[k,1,:,:,:3],cv2.COLOR_BGR2GRAY)
            accepted=[]
            for p in src[k][1]:
                x,y,s,w=p.T
                if np.median(s)<21 or not .60<np.ptp(y)<2.55 or np.median(w)<.11:continue
                if y[0]<-1.62 or y[-1]>10.1 or not 3.05<np.mean(x)<6.72:continue
                accepted.append(p)
            for a in accepted:
                for b in accepted:
                    delta=b[0,:2]-a[-1,:2]
                    if not .86<delta[1]<4.1 or abs(delta[0])>.51:continue
                    for t in [.3,.50,.70]:
                        x,y=a[-1,:2]+t*delta
                        j=round((x-XMIN)/DX);i=round((y-YMIN)/DY)
                        group=np.s_[i-1:i+2,j-4:j+5]
                        if not np.all(imgs[k,1,:,:,3][group]==6):continue
                        if np.percentile(gray[group],85)>150:continue
                        if np.median(gray[group])>min(np.median(gray[i,j-10:j-6]),np.median(gray[i,j+6:j+10]))+8:continue
                        samples.append([k,*world_from_local(k,[x,y])])
    return np.array(samples)


def check(name,transform=None,step=1):
    data=RDIR/'gaps.npy'
    if not data.exists():np.save(data,gaps())
    d=np.load(data);records=[]
    for k in range(0,600,step):
        ids,q=pick(k,d)
        if not len(ids):continue
        im=cv2.imread(str(STUDY/(name if transform is None else 'laneFusion')/f'{k:03}.png'))
        if transform is not None:im=transform(im,k)
        scan=SCAN[np.abs(SCAN)<=.14]
        uv,ok=sample_uv(q[:,None,:]+np.stack((scan,scan*0),1))
        values=cv2.remap(im,uv,None,cv2.INTER_LINEAR).mean(2)
        valid,peak,center=cross_sections(im,q)
        painted=(peak>=16.)&(abs(center)<.18)&(values.max(1)>155.)
        records.extend(np.c_[np.full(len(ids),k),ids,q,painted,values.mean(1)][ok.all(1)&valid])
    a=np.array(records)
    result=dict(frames=len(np.unique(a[:,0])),source_points=len(d),n=len(a),white_count=int(a[:,4].sum()),
            white_pct=round(float(a[:,4].mean()*100),3),median_tone=round(float(np.median(a[:,5])),1))
    print(name,result,flush=True)
    (RDIR/(name+'_gaps.json')).write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    for name in sys.argv[1:]:check(name)
