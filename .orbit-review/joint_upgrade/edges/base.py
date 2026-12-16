"""Load the actual packed scene after the final rig floor correction, in viewer order."""
from pathlib import Path
import sys,base64,hashlib,json,time,os
D=Path(__file__).resolve().parent
U=D.parent
sys.path[:0]=[str(U),str(U/'view')]
import pack_scene as fmt
from common import *
from gpu import Buf,Module
set_pose(True)
J=fmt.JOINT
def rawfile(n):
    return json.loads((J/n).read_text('utf8').strip().split('=',1)[1].rstrip(';'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def snapshot():
    import gzip
    conf=json.loads((J/'final_ground.json').read_text('utf-8-sig'))
    refined=rawfile('joint_refined.js')
    assert conf['scene_sha256']==refined['base']==sha(J/'scene.js')
    assert conf['calibration']==refined['calibration'] and conf['background_unchanged']==refined['count']==BUDGET
    meta,payload=fmt.read_scene(J/'scene.js')
    packed=np.frombuffer(payload,fmt.FORMAT).copy()
    buf=gzip.decompress(base64.b64decode(refined['packed']))
    assert hashlib.sha256(buf).hexdigest()==refined['sha256']
    packed[:BUDGET]=np.frombuffer(buf,fmt.FORMAT)
    fg=rawfile('final_ground.js')
    fix=np.frombuffer(base64.b64decode(fg['packed']),'<u4').reshape(-1,7)
    idx=fix[:,0]
    assert idx.min()>=BUDGET and len(np.unique(idx))==len(idx)==conf['n'] and len(packed)==conf['count']
    packed.view('<u4').reshape(-1,7)[idx,:6]=fix[:,1:]
    group=np.zeros(len(packed),np.uint8)
    group[BUDGET:]=1
    group[idx]=2
    model=np.column_stack((packed['xyz'],packed['ab'],packed['rgba'].astype('f')/255))
    assert np.isfinite(model).all()
    np.save(D/'base.npy',model)
    np.save(D/'groups.npy',group)
    np.save(D/'route.npy',np.asarray(meta['route']))
    np.save(D/'packed.npy',packed)
    a=model[:,3:6];b=model[:,6:9];cross=np.cross(a,b)
    vertical=np.abs(cross[:,2])/np.maximum(np.linalg.norm(cross,axis=1),1e-10)
    spread=2*np.hypot(a[:,2],b[:,2])
    audit=dict(model=refined['tag'],sha=refined['sha256'],calibration=fg['calibration'],base=conf['scene_sha256'],floor_hash=sha(J/'final_ground.js'),stats={})
    for i,label in enumerate(['elevated','ground_kept','ground_patched']):
        mask=group==i
        ids=mask&(model[:,12]>.005)
        stat=dict(n=int(mask.sum()),active=int(ids.sum()),z=np.percentile(model[ids,2],[0,1,10,50,90,99,100]).round(4).tolist(),normal_z=np.percentile(vertical[ids],[0,1,50,99,100]).round(4).tolist(),crossing2sigma=int((ids&(model[:,2]<spread)).sum()),vertical=int((ids&(vertical<.5)).sum()),elongated=int((ids&(np.maximum(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))>.45)).sum()))
        audit['stats'][label]=stat
        print(label,stat)
    print('source poses',EXPOSURES[::100], 'route',np.asarray(meta['route'])[::60,:4])
    for cam in ds.cams:print(cam,ds.cal(0,cam)[0],ds.lens(cam))
    save_json(D/'audit.json',audit)
def model(tag='base'):
    return np.load(D/(tag+'.npy'),allow_pickle=False)
if __name__=='__main__': snapshot()
