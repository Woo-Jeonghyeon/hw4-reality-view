"""Prefix replay and lossless viewer package verification."""
import base64
import json
import sys
from clip import np, FIXED, cv2
from lane_sources import STUDY
from lane_lock import build


def check(name='levelled',size=120):
    size=int(size)
    ref=STUDY/f'prefix_{size}.npz'
    if not ref.exists():build(size,ref.stem)
    if name=='levelled':
        from lane_exposure import level
        level(ref.stem,ref.stem+'_levelled')
        ref=ref.with_name(ref.stem+'_levelled.npz')
    partial=np.load(ref);full=np.load(STUDY/(name+'.npz'))
    use=full['time']<=size
    for key in ['time','ix','rgb','cam','opacity','count']:
        np.testing.assert_array_equal(partial[key],full[key][use])
    print('Matching published observations',int(use.sum()),'after',size,'exposures',flush=True)
    data=json.loads((FIXED/'joint_fit/near_lane_photos.js').read_text().split('=',1)[1].rstrip(';'))
    w,h,rows,pages=data['shape']
    def unpack(name):
        data1=cv2.imdecode(np.frombuffer(base64.b64decode(data[name]),'u1'),1)
        return data1.reshape(rows,pages,w,3).transpose(1,0,2,3).reshape(-1,3)[:h*w]
    mark=unpack('clock')
    ids=full['ix']
    np.testing.assert_array_equal(np.flatnonzero(mark[:,1:].max(1)>0),ids)
    np.testing.assert_array_equal(mark[ids,2].astype('i')+256*mark[ids,1].astype('i'),full['time'])
    np.testing.assert_array_equal(mark[ids,0],full['opacity'])
    np.testing.assert_array_equal(unpack('image')[ids],full['rgb'])
    result=dict(prefix_frames=size,identical=int(use.sum()),texels=len(ids),published=int((full['opacity']>0).sum()),
                min_observations=int(full['count'].min()))
    (STUDY/'prefix-check.json').write_text(json.dumps(result,indent=2))
    print('Verified viewer data',result)


if __name__=='__main__':check(*sys.argv[1:])
