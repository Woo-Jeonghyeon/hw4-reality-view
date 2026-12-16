"""Plane sweep using only in-split raw image colors and known poses. No synthetic objects or paint."""
from samples import *
from scipy.spatial import cKDTree
STEP=.105
Z=np.arange(-.36,.55,.06,dtype='f')
def run():
    prog=Module((R/'splat.cu').read_text('utf-8-sig')+(D/'sweep.cu').read_text())
    zbuf=Buf(Z);t=time.monotonic();imgs=data()
    ids=ds.ids();rig=np.stack([renderer.camera(k,c) for k,c in ids])
    assert all(ds.train(k,c) for k,c in ids)
    dims=rig[:,:2]
    xy=EXPOSURES[:,:2];m=xy.min(0)-22;u=xy.max(0)+22
    width=128
    tiles=D/'sweep';tiles.mkdir(exist_ok=True)
    done=0;src=Buf((300,416,640,4),'u1')
    block=Buf((width,width,len(Z),9),'f')
    anchors=cKDTree(xy)
    # Adjacent tiles use the same discrete world grid.
    for i in range(int(np.ceil((u[0]-m[0])/(width*STEP)))):
        for j in range(int(np.ceil((u[1]-m[1])/(width*STEP)))):
            center=(np.array([i,j])+.5)*width*STEP+m
            if anchors.query(center)[0]>29:continue
            valid=np.where(np.linalg.norm(dims-center,axis=1)<38)[0]
            if not len(valid):continue
            fn=tiles/f'{i:02}_{j:02}.npz'
            if fn.exists():continue
            if len(valid)>300:
                # Allow more frames only for slow motion in a small region.
                src.close();src=Buf((len(valid),416,640,4),'u1')
            src.put(imgs[valid])
            cameras=Buf(rig[valid])
            origin=np.array([i,j])*width*STEP+m
            count=width*width*len(Z)
            prog.sweep(count,count,width,float(origin[0]),float(origin[1]),float(STEP),zbuf,len(Z),cameras,src,len(valid),block)
            out=block.get()
            cameras.close()
            assert np.isfinite(out).all()
            sel=(out[:,:,:,7].max(2)>=2)
            # Skip empty cells; retain full profiles elsewhere for threshold experiments.
            y,x=np.where(cv2.dilate(sel.astype('u1'),np.ones((5,5),'u1'))>0)
            np.savez(fn,xy=np.c_[x+i*width,y+j*width].astype('i2'),origin=m,scores=out[y,x].astype('f2'))
            done+=1
            if done%15==0:print(done,round(time.monotonic()-t,1),len(valid),len(x),'free',free()[0],flush=True)
    print('done',done,'seconds',round(time.monotonic()-t,1))
if __name__=='__main__':run()
