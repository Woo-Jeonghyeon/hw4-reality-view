"""Export a selected joint fit without changing the original scene, floor, or route."""
import base64
import gzip
import json
import os
from pathlib import Path
import re
import numpy as np
from pack_scene import HERE,JOINT,CLEAN,pack,sha,read_scene

def export():
    selected=json.loads((HERE.parent/'selected.json').read_text('utf8'))
    tag=selected['tag']
    if re.fullmatch('[a-zA-Z0-9_]+',tag) is None:raise ValueError(tag)
    ground=json.loads((JOINT/'final_ground.json').read_text('utf-8-sig'))
    n=ground['background_unchanged']
    if (ground['calibration']!=selected['calibration'] or n!=selected['background']
          or ground['stride']!=28 or ground['count']!=selected['count']):
        raise ValueError('Mismatched rig or record layout')
    src=JOINT/'scene.js'
    if not selected['base']==ground['scene_sha256']==sha(src.read_bytes()):
        raise ValueError('Original scene has changed')
    route,raw=read_scene(src)
    if len(raw)!=28*ground['count'] or route['route'][-1][3]!=ground['count']:
        raise ValueError('Mismatched route')
    if raw[:28*n]!=pack(np.load(CLEAN,allow_pickle=False),n):
        raise ValueError('Initial joint model does not match viewer')
    data=pack(np.load(HERE.parent/(tag+'.npy'),allow_pickle=False),n)
    if not sha(data)==selected['packed']:raise ValueError('Selected checkpoint has changed')
    payload=dict(stride=28,count=n,calibration=ground['calibration'],base=ground['scene_sha256'],
                 tag=tag,sha256=sha(data),packed=base64.b64encode(gzip.compress(data,compresslevel=3,mtime=0)).decode('ascii'))
    file=JOINT/'joint_refined.js'
    js=('window.hw4JointRefined='+json.dumps(payload,separators=(',',':'))+';').encode('ascii')
    if not file.exists() or file.read_bytes()!=js:
        tmp=file.with_suffix('.js.part')
        tmp.write_bytes(js)
        test=json.loads(tmp.read_text('utf8').split('=',1)[1][:-1])
        if gzip.decompress(base64.b64decode(test['packed'],validate=True))!=data:
            raise ValueError('Packed model round trip failed')
        os.replace(tmp,file)
    print(file,sha(js))
if __name__=='__main__':export()
