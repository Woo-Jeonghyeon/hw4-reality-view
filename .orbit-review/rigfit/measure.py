"""Confidence-aware color fitting and visibility pruning for a static global model."""
from fit import *
from refine import compact
import os
def evidence(name):
    m=np.load(exp/(name+'.npy'))
    dst=exp/(name+'_votes.npy')
    if not dst.exists():
        ss=Scene(m,False)
        accum=Buf((len(m),7)).zero()
        code='\n'.join((here/f).read_text(encoding='utf-8-sig') for f in ['splat.cu','measure.cu'])
        ev=Module(code).evidence;start=time.monotonic()
        for i,(k,c) in enumerate(ids()):
            rgb,sem,_=read(k,c)
            gt=supervision(k,c,rgb,sem)
            ss.prepare(k,c);ss.target.put(gt)
            ev(640*416,ss.data,ss.spots,ss.draw_keys,ss.offset,ss.target,accum,threads=64)
            if i%160==0:print(i,round(time.monotonic()-start,1))
        np.save(dst,accum.get());ss.close()
    a=np.load(dst)
    print('observed weight',np.percentile(a[:,0],[1,5,10,25,50,75,95,99]).round(2))
    print('sky/road conflict',np.percentile((a[:,5]+a[:,6])/(.001+a[:,0]),[5,25,50,75,90,95,99]).round(2))
    return m,a
def shrink(m,a,minimum,conflict,blend):
    weight=a[:,0];bad=a[:,5]+a[:,6]
    active=(weight>minimum)&(bad<conflict*(weight+.1))&(m[:,12]>.011)
    y=m[active].copy();votes=a[active];den=votes[:,0]
    color=votes[:,1:4]/den[:,None]
    variance=np.sqrt(np.maximum(0,votes[:,4]/den-(color*color).mean(1)))
    fc=.08+.15*np.minimum(1.,variance/.16)
    residual=y[:,9:12]-color
    amount=np.clip(residual,-fc[:,None],fc[:,None])
    y[:,9:12]=np.clip(color+(1.-blend)*amount,0,1)
    return y
def choose(name):
    m,a=evidence(name)
    check=list(val_data())
    for i,(lo,hi,blend) in enumerate([(.05,6.,.45),(.35,2.,.75),(1,1.35,.76),(3.,1.,.78),(7.,.85,.8),(12.,.6,.86)]):
        y=shrink(m,a,lo,hi,blend)
        print('candidate',i,len(y),lo,hi,blend)
        sc=Scene(y,False);validate(sc,'prune'+str(i),check,i in [1,4]);sc.close()
    print('done')
if __name__=='__main__':choose(sys.argv[1])
