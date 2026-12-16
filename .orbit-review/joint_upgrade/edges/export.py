"""Encode the new 3D buffer as a lossless, reversible delta from the registered refined scene.
Applying the same XOR buffer twice restores each byte of the previous model.
"""
from pathlib import Path
import hashlib,sys,json,gzip,base64,os
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'view'))
from pack_scene import FORMAT,JOINT,sha
def pack(tag,folder):
    base=np.load(D/'packed.npy')
    info=json.loads((D/'audit.json').read_text())
    a=np.load(D/(tag+'.npy'))
    n=len(a)
    assert a.shape==(len(base),13) and a.dtype==np.float32 and np.isfinite(a).all()
    assert a[:,9:].min()>=0 and a[:,9:].max()<=1
    buf=np.empty(n,dtype=FORMAT)
    buf['xyz']=a[:,:3]
    buf['ab']=a[:,3:9]
    buf['rgba']=np.rint(a[:,9:]*255).astype('u1')
    assert np.isfinite(buf['ab']).all()
    changed=base.view('V28')!=buf.view('V28')
    conf=json.loads((JOINT/'final_ground.json').read_text(encoding='utf-8-sig'))
    assert info['calibration']==conf['calibration'] and sha((JOINT/'final_ground.js').read_bytes())==info['floor_hash']
    split=conf['background_unchanged']
    assert sha(base[:split].tobytes())==info['sha']
    assert np.all(a[:split,2]>.16)
    packed=base.view('u1')^buf.view('u1')
    stats=dict(tag=tag,stride=28,count=n,calibration=info['calibration'],source=info['sha'],before=sha(base.tobytes()),after=sha(buf.tobytes()),
        upper=int(changed[:split].sum()),ground=int(changed[split:].sum()))
    z=gzip.compress(packed.tobytes(),compresslevel=2,mtime=0)
    assert sha((np.frombuffer(gzip.decompress(z),'u1')^base.view('u1')).tobytes())==stats['after']
    print(stats,len(z),flush=True)
    folder.mkdir(exist_ok=True)
    target=folder/'joint_boundary.js'
    temp=target.with_suffix('.part')
    temp.write_text('window.hw4JointBoundary='+json.dumps(dict(**stats,packed=base64.b64encode(z).decode('ascii')),separators=(',',':'))+';',encoding='ascii')
    os.replace(temp,target)
    (D/(tag+'_export.json')).write_text(json.dumps(stats,indent=1))
if __name__=='__main__':
    tag=sys.argv[1]
    pack(tag, D/tag)
