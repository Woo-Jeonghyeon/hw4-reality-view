"""Independent white-mark contrast and localisation at the same chase pose."""
from clip import np, cv2, SEQ, source_clock, to_ego, frame
from lane_sources import STUDY, observations
from lane_metrics import chase_uv, DX
from render_review import lookup
import json
import sys


def locate():
    src=observations()
    rows=[]
    with source_clock(True):
        for j in range(1,len(SEQ),3):
            for c,t,p,w in src[j]:
                if c!='front' or t!='white' or len(p)<5:continue
                q=to_ego(j,w)
                near=(q[:,1]>7.)&(q[:,1]<13.5)&(abs(q[:,0])<3.1)
                if near.sum()<4:continue
                if np.ptp(q[near,0])>.20*np.ptp(q[near,1]) or np.ptp(q[near,1])<.9:continue
                u=p[near]
                im=frame(j,c)
                center=lookup(im,u).astype('f')
                side=np.maximum(lookup(im,u+[-10.,0.]),lookup(im,u+[10.,0.]))
                valid=((center-side).mean(1)>11)&(center.mean(1)>117)
                if valid.sum()<3:continue
                mid=np.flatnonzero(valid)[valid.sum()//2]
                rows.append([j,*w[near][mid]])
    return np.array(rows)


def score(name,ref):
    results=[]
    for k in range(len(SEQ)):
        ids=np.flatnonzero((ref[:,0]>=k-52)&(ref[:,0]<k))
        if not len(ids):continue
        v=to_ego(k,ref[ids,1:])
        x,y=v[:,:2].T
        ok=(y>-5.4)&(y<10.)&((abs(x+.42)>1.68)|(abs(y)>3.6))
        if not ok.any():continue
        ids=ids[ok];v=v[ok]
        uv=chase_uv(v[:,None,:]+np.stack((DX,DX*0,DX*0),-1))
        im=cv2.imread(str(STUDY/name/f'{k:03d}.png'))
        rgb=cv2.remap(im,uv,None,cv2.INTER_LINEAR).astype('f')
        light=rgb.mean(2)
        left=light[:,DX<-.4].mean(1);right=light[:,DX>.4].mean(1)
        contrast=light-np.maximum(left,right)[:,None]
        signal=(rgb.max(2)-rgb.min(2)<43)&(light>96)
        contrast[~signal]=-100
        window=abs(DX)<.35
        peak=contrast[:,window].max(1)
        pos=DX[window][contrast[:,window].argmax(1)]
        for i,j in enumerate(ids):
            results.append([k,int(j),round(float(pos[i]),4),round(float(peak[i]),3)])
    a=np.array(results)
    np.save(STUDY/(name+'_white_rows.npy'),a)
    vis=a[:,3]>=10
    hit=vis&(np.abs(a[:,2])<=.15)
    stats=dict(n=len(a),exposures=len(set(ref[:,0])),probes=len(ref),frames=len(np.unique(a[:,0])),
               detected=int(vis.sum()),near=int(hit.sum()),hit_pct=round(hit.mean()*100,2),
               p50_contrast=round(float(np.median(a[:,3])),2))
    print(name,stats,flush=True)
    (STUDY/(name+'_white.json')).write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    p=STUDY/'white_validation.npy'
    if not p.exists():np.save(p,locate())
    refs=np.load(p)
    for arg in sys.argv[1:]:score(arg,refs)
