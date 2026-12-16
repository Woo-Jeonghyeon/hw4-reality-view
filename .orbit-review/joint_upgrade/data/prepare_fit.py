"""CPU-only early RGB/semantic cache for training, never validation or test."""
from prepare import *

def fast():
    start=time.monotonic()
    split,maps=timeline()
    (HERE/'fit').mkdir(exist_ok=True)
    work=list(jobs(split))
    seg=None
    readers={}
    try:
        for subset in [ds.ORDER,ds.cams[len(ds.ORDER):]]:
            todo=[t for t in work if t[0]=='fit' and t[2] in subset]
            print('group',subset,len(todo))
            for i,(g,k,c,s,full) in enumerate(todo,1):
                assert ds.train(k,c)
                dst=HERE/'fit'/full.name
                if dst.exists():continue
                if full.is_file():
                    with np.load(full,allow_pickle=False) as a:
                        rgb=a['rgb'];sem=a['kind']
                else:
                    if c not in readers:readers[c]=ds.Reader(c,maps[c])
                    pic=readers[c].read(s)
                    assert readers[c].next==maps[c][s]+1
                    rgb=np.ascontiguousarray(pic[:,:,::-1])
                    mask=ds.work/'raw-camera-classes'/f'{c}_{s}.png'
                    if mask.exists(): sem=cv2.imread(str(mask),0)
                    else:
                        assert c not in ds.ORDER
                        if seg is None:
                            opt=ort.SessionOptions()
                            opt.intra_op_num_threads=1
                            opt.inter_op_num_threads=1
                            seg=ort.InferenceSession(str(ds.root/'models'/'segformer_b0_ade.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
                        sem=classes(pic,seg)
                    sem=ds.kinds(k,c,sem)
                assert rgb.shape==(416,640,3) and sem.shape==(416,640)
                assert sem.dtype==np.uint8 and sem.min()!=sem.max()
                save_new(dst,rgb=rgb,kind=sem)
                if i%30==0 or i==1:print(i,k,c,round(time.monotonic()-start,1),flush=True)
            print('ready',subset,flush=True)
            for r in readers.values():r.cap.release()
            readers.clear()
    finally:
        for r in readers.values():r.cap.release()
    hist={c:np.zeros(256,dtype=np.int64) for c in ds.cams}
    expected={(k,c) for k,c in ds.ids()}
    done=set()
    for k,c in sorted(expected):
        with np.load(HERE/'fit'/ds.path(k,c).name,allow_pickle=False) as f:
            assert f['rgb'].shape==(416,640,3) and f['rgb'].any()
            sem=f['kind'];assert sem.shape==(416,640)
            hist[c]+=np.bincount(sem.ravel(),minlength=256)
            done.add((k,c))
    assert done==expected
    for c,h in hist.items():print('verified',c, int(h.sum()//(416*640)),'sky/tree/road/excluded (%)',(100*h[[2,4,6,254]]/h.sum()).round(2))
    print('total sec',time.monotonic()-start,flush=True)

if __name__=='__main__': fast()
