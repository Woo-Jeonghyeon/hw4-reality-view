"""Tag the reallocated verge samples in the exact packed scene. No RGB or pose data."""
from export import D,JOINT,np,base64,hashlib,json,os
def write_mask(name):
    metadata=json.loads((D/(name+'_export.json')).read_text())
    if hashlib.sha256((D/(name+'.npy')).read_bytes()).hexdigest()!=json.loads((D/'locked.json').read_text())['sha256']:
        raise ValueError('Locked scene required')
    ids=np.load(D/'patch_ids.npy')
    flags=np.zeros(metadata['count'],np.uint8)
    flags[ids]=1
    if int(flags.sum())!=len(ids) or np.any(flags[np.load(D/'dense_road.npy')]):raise ValueError('Invalid source allocation')
    bits=np.packbits(flags,bitorder='little')
    assert np.array_equal(np.unpackbits(bits,bitorder='little')[:len(flags)],flags)
    out={'after':metadata['after'],'n':len(flags),'marked':len(ids),'data':base64.b64encode(bits.tobytes()).decode('ascii')}
    target=JOINT/'verge_alloc.js'
    temp=target.with_suffix('.part')
    temp.write_text('window.vergeAllocation='+json.dumps(out,separators=(',',':'))+';',encoding='ascii')
    os.replace(temp,target)
    print('Allocation mask',len(ids),len(flags),flush=True)
if __name__=='__main__':write_mask('lockedpose')
