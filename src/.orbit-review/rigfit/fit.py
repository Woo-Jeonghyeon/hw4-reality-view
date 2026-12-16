"""Joint fit, fixed cameras. Validation times select candidate; test is only run at export."""
from render import *
from evaluate import score,summarize,store
import argparse
def val_data():
    for k in range(600):
        if split(k)=='val':
            for c in ORDER:
                with np.load(exp/f'val_{k:03}_{c}.npz') as f:yield k,c,f['rgb'],f['sem']
def validate(scene,name,checks,save_image=True):
    rec=[];img=[];start=time.monotonic()
    for k,c,rgb,sem in checks:
        scene.run(k,c)
        a=np.clip(np.rint(255*scene.out.get()),0,255).astype('u1')
        rec.append((k,c,score(a,rgb,sem)))
        if save_image and k in [10,145,280,505]:
            img.append(np.concatenate((rgb,a[:,:,:3]),axis=0))
    if img:
        panel=np.vstack([np.hstack(img[i:i+3]) for i in range(0,len(img),3)])
        panel=cv2.resize(panel,None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(exp/(name+'.jpg')),panel[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,95])
    store(name,rec)
    stats=summarize(rec)['all']
    print(name,' '.join(f'{k}={v:.2f}' for k,v in stats.items()),'val s',round(time.monotonic()-start,1),flush=True)
    return stats
def improvements(data,s,ep):
    # Cull underconstrained / transparent seeds. Split elongated splats with
    # high residual and gradient along the strongest covariance direction.
    a=s.stats.get();vis=a[:,0];weight=a[:,1]
    err=a[:,2]/np.maximum(weight,.1)
    mag=a[:,3]/np.maximum(1,vis)
    retain=(data[:,12]>.016)&(weight>.08)
    allow=retain&(vis>=4)&(weight>4)&(data[:,12]>.085)&(err>.040)
    ids=np.where(allow)[0]
    quality=mag*np.minimum(err,.15)*np.minimum(1,vis/7)
    n=min(len(ids),int(retain.sum()*.17))
    ids=ids[np.argsort(-quality[ids])[:n]]
    p=data[ids].copy()
    a=p[:,3:6];b=p[:,6:9]
    along=np.linalg.norm(a,axis=1)>np.linalg.norm(b,axis=1)
    delta=.48*np.where(along[:,None],a,b)
    a[along]*=.69;b[~along]*=.69
    p[:,12]=np.clip(p[:,12]*.71,.03,.92)
    data[ids]=p;data[ids,:3]-=delta;p[:,:3]+=delta
    out=np.vstack([data[retain],p]);out[:,2]=np.maximum(.181,out[:,2])
    print('density',ep,'removed',int((~retain).sum()),'split',n,'retained',len(out))
    return out
def save(p,name):
    dst=exp/(name+'.npy')
    tmp=dst.with_suffix('.part.npy');np.save(tmp,p);tmp.replace(dst)
def train_model(arg):
    t0=time.monotonic()
    check=list(val_data())
    print('validation views',len(check))
    model=np.load(exp/(arg.input+'.npy'));s=Scene(model)
    print('init',arg.input,len(model),free())
    validate(s,arg.prefix+'00',check)
    rng=np.random.default_rng(64)
    sequence=ids()
    cache={}
    def photo(k,c):
        if (k,c) not in cache:
            rgb,sem,_=read(k,c)
            cache[k,c]=supervision(k,c,rgb,sem)
        return cache[k,c]
    for epoch in range(1,arg.epochs+1):
        rng.shuffle(sequence)
        start=time.monotonic();cnt=[]
        lr=arg.rate*(.20+.8*(.5+.5*np.cos((epoch-1)/arg.epochs*np.pi)))
        for j,(k,c) in enumerate(sequence):
            gt=photo(k,c)
            s.run(k,c,gt,backward=True,sky=arg.sky,road=arg.road)
            s.update(lr*(1. if c in ORDER else .56),arg.move,arg.shape,arg.prune)
            cnt.append((s.n_active,s.n_keys))
            if (j+1)%240==0:
                sync()
                print('epoch',epoch,j+1,'seconds',round(time.monotonic()-start,2),'active/tiles',np.mean(cnt,axis=0).astype(int),'free',free()[0],flush=True)
        m=s.data.get()
        assert np.isfinite(m).all()
        print('opacity',np.round(np.percentile(m[:,12],[5,25,50,75,95]),3),round(time.monotonic()-t0,1),'s',flush=True)
        if epoch in (1,2,4,6,9,12,16,20,24,32,40,arg.epochs):
            name=arg.prefix+f'{epoch:02}'
            save(m,name)
            validate(s,name,check)
        if epoch in arg.density:
            data=improvements(m,s,epoch)
            s.close();s=Scene(data)
    s.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='seed');p.add_argument('--prefix',default='joint')
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--rate',type=float,default=.88);p.add_argument('--move',type=float,default=.021)
    p.add_argument('--shape',type=float,default=.016);p.add_argument('--sky',type=float,default=.38)
    p.add_argument('--road',type=float,default=.29);p.add_argument('--prune',type=float,default=.0015)
    p.add_argument('--density',type=int,nargs='*',default=[2,6])
    train_model(p.parse_args())
