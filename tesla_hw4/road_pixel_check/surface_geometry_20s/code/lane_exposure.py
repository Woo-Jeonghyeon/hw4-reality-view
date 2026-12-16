"""Match low-frequency exposure across photo seams on unmarked asphalt.

Only the row being published and previously committed neighbours can be read.
All three channels receive the same small bias. Paint and strong edges are
excluded. This stage never changes geometry, timestamps or visibility.
"""
import sys
import json
import numpy as np
from lane_sources import STUDY
from lane_lock import ramp


def level(source='lead',output='levelled'):
    m=dict(np.load(STUDY/(source+'.npz')))
    h,w=map(int,m['shape']);ids=m['ix']
    stamp=np.zeros(h*w,'i');stamp[ids]=m['time'];stamp=stamp.reshape(h,w)
    owner=np.zeros(h*w,'u1');owner[ids]=m['cam'];owner=owner.reshape(h,w)
    pix=np.zeros((h*w,3),'u1');pix[ids]=m['rgb'];pix=pix.reshape(h,w,3)
    b,g,r=pix.astype('f').transpose(2,0,1)
    d=np.zeros((h,w),'f')
    ok=(owner==1)&(g>70)&(g<150)&((r+g)*.5-b<12)
    order=np.argsort(m['time'],kind='stable')
    for block in np.split(order,np.flatnonzero(np.diff(m['time'][order]))+1):
        t=m['time'][block[0]];pos=block[m['cam'][block]==1]
        if not len(pos):continue
        y,x=np.divmod(ids[pos],w)
        # Use one vote per column to estimate the common exposure step.
        a=np.full(w,h,'i');z=np.zeros(w,'i')
        np.minimum.at(a,x,y);np.maximum.at(z,x,y)
        u=np.flatnonzero((a>2)&(z-a>=3)&(a<h-3))
        v=a[u]
        good=ok[v,u]&ok[v-1,u]&ok[v-2,u]&ok[v+1,u]&ok[v+2,u]
        good&=(stamp[v-1,u]<t)&(stamp[v-2,u]<t)&(stamp[v+1,u]==t)&(stamp[v+2,u]==t)
        delta=g[v,u]-g[v-1,u]
        grad=(g[v+2,u]-g[v,u]+g[v-1,u]-g[v-2,u])/3.
        good&=(abs(delta)<8)&(abs(grad)<2.1)
        if good.sum()<24:continue
        bias=np.median((delta-grad)[good])
        if abs(bias)<.45:continue
        distance=(y-a[x])/np.maximum(1,np.minimum(z[x]-a[x],round(.85/float(m['step']))))
        falloff=1.-ramp(distance,0.,1.)
        asphalt=ok[y,x]*ramp(g[y,x],70.,89.)*(1.-ramp(g[y,x],125.,150.))
        d[y,x]=np.rint(-np.clip(bias,-4.,4.)*asphalt*falloff)
    vl=d.ravel()[ids]
    original=m['rgb'].astype('i')
    m['rgb']=np.clip(original+vl[:,None],0.,255.).astype('u1')
    assert np.all((m['rgb'].astype('i')-original)==vl[:,None])
    np.savez_compressed(STUDY/(output+'.npz'),**m)
    compare=ok[1:]&ok[:-1]
    border=(np.diff(stamp,axis=0)>0)&compare
    inner=(~border)&compare
    def summary(arr):
        dif=np.abs(np.diff(arr,axis=0))
        return [round(float(dif[border].mean()),4),round(float(dif[inner].mean()),4)]
    out=dict(before=summary(g),after=summary(g+d),adjusted=int((vl!=0).sum()),largest=float(np.max(abs(vl))))
    print(output,out,flush=True)
    (STUDY/(output+'.json')).write_text(json.dumps(out,indent=2))


if __name__=='__main__':level(*sys.argv[1:])
