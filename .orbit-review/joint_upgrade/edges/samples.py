"""Training statistics & photo labels. Never mix times across partitions."""
from base import *
from functools import lru_cache
ground_labels=(6,9,11,13,29,52)
@lru_cache(None)
def field(c):
    y,x=np.indices((416,640))
    ok=renderer.good_pixels(c,x,y)
    ray=ds.rays(c,np.stack([x,y],axis=-1))@ds.cal(0,c)[1]
    slope=-ray[:,:,2]/np.sqrt(np.square(ray).sum(2))
    return ok,slope
def kinds(c,rgb,sem):
    mask=np.zeros(sem.shape,'u1')
    ok,slope=field(c)
    mask[renderer.surface(sem)]=1
    mask[sem==2]=2
    mask[(sem==6)|(sem==11)]=3
    mask[(sem==9)|(sem==13)|(sem==29)|(sem==52)]=4
    mask[(mask>=3)&(slope<.032)]=0
    mask[~ok]=0
    # Exclude the ego body and blown-out/ambiguous pixels.
    mask[(rgb.max(2)<=14) | (rgb.min(2)>250)]=0
    return mask
def masks(m):
    edge=lambda a:cv2.dilate(a.astype('u1'),np.ones((25,25),'u1'))!=0
    near=(m>=3)&edge(m==1)
    wall=(m==1)&edge(m>=3)
    return near,wall
def data():
    return np.load(D/'inputs.npy',mmap_mode='r')
def build():
    rows=ds.ids(); n=len(rows)
    samples=np.lib.format.open_memmap(D/'inputs.npy','w+',dtype='u1',shape=(n,416,640,4))
    t=time.monotonic();counts={}
    mem=np.load(U/'data/targets.npy',mmap_mode='r')
    assert json.loads((U/'data/targets.json').read_text())==[list(x) for x in rows]
    for ix,(k,c) in enumerate(rows):
        assert ds.train(k,c)
        with np.load(U/'data'/'fit'/ds.path(k,c).name) as f:
            rgb,sem=f['rgb'],f['kind']
        lab=kinds(c,rgb,sem)
        # Reuse confident static pixel supervision; high confidence semantic labels take priority.
        lab[(mem[ix,:,:,3]==1)&(lab==0)&(sem!=254)&field(c)[0]]=1
        samples[ix,:,:,:3]=rgb
        samples[ix,:,:,3]=lab
        counts[c]=counts.get(c,0)+np.bincount(lab.ravel(),minlength=5)
        if (ix+1)%160==0:print('training',ix+1,round(time.monotonic()-t,1),flush=True)
    samples.flush()
    print(counts)
    save_json(D/'inputs.json',dict(ids=rows,counts={c:v.tolist() for c,v in counts.items()}))
if __name__=='__main__':build()
