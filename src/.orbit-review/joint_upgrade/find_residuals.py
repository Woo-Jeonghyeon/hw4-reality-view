"""Measure only fitting rays. Return per-pixel missed opacity and photometric error."""
from common import *
def main():
    set_pose(True)
    model=checked_model(BASE)
    scene=renderer.Scene(model,training=False)
    d=HOME/'data'
    keys=[(k,c) for k,c in ds.ids() if c in ORDER]
    assert len(keys)==600 and all(ds.split(k)=='fit' for k,c in keys)
    save_json(d/'rays.json',keys)
    residual=np.lib.format.open_memmap(d/'rays.npy',dtype=np.uint8,mode='w+',shape=(len(keys),416,640,2))
    start=time.monotonic()
    for i,(k,c) in enumerate(keys):
        with np.load(d/'fit'/f'{k:03}_{c}.npz') as z:
            pic=z['rgb']
        img=render8(scene,k,c)
        residual[i,:,:,0]=cv2.cvtColor(cv2.absdiff(img[:,:,:3],pic),cv2.COLOR_RGB2GRAY)
        residual[i,:,:,1]=255-img[:,:,3]
        if i%100==99:
            residual.flush()
            print(i+1,round(time.monotonic()-start,2))
    scene.close()
    (d/'rays.done').write_text(str(len(keys)))
if __name__=='__main__':main()
