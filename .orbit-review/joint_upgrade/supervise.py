"""Cache supervised 6-camera tensors sequentially. Strict split, no test images."""
from common import *
def build(tag='targets',force=False):
    assert renderer.straight
    dest=HOME/'data'/(tag+'.npy')
    if dest.exists() and not force:return
    ids=ds.ids()
    assert len(ids)==960 and len(set(ids))==960
    priority=sorted(range(len(ids)),key=lambda i:(ids[i][1] not in ORDER,ids[i]))
    f=dest.with_suffix('.building.npy')
    tmp=np.lib.format.open_memmap(f,mode='w+',dtype='u1',shape=(len(ids),416,640,4))
    start=time.monotonic()
    for pos,i in enumerate(priority):
        k,c=ids[i]
        assert ds.split(k)=='fit'
        source=HOME/'data'/'fit'/f'{k:03}_{c}.npz'
        while not ds.path(k,c).exists() and not source.exists():
            time.sleep(.35)
            if time.monotonic()-start>1200:raise TimeoutError(source)
        with np.load(source if source.exists() else ds.path(k,c)) as z:
            t=renderer.supervision(k,c,z['rgb'],z['kind'])
            tmp[i]=t
        if pos%60==59:
            tmp.flush()
            print(pos+1,round(time.monotonic()-start,2),flush=True)
    tmp.flush();del tmp
    f.replace(dest)
    save_json(dest.with_suffix('.json'),ids)
    print('Ready',dest)
if __name__=='__main__':build()
