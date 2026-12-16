"""Lossless colour and causal reveal clock for the local WebGL viewer."""
import base64
import json
import sys
from lane_sources import STUDY
from clip import FIXED, SEQ, cv2, np


def encode(bgr):
    ok,a=cv2.imencode('.png',bgr,[cv2.IMWRITE_PNG_COMPRESSION,5])
    assert ok
    return base64.b64encode(a).decode('ascii')


def pack(source='levelled'):
    m=np.load(STUDY/(source+'.npz'))
    h,w=map(int,m['shape'])
    pages=(h+3071)//3072
    rows=(h+pages-1)//pages
    assert w*pages<=4096 and rows<=4096
    yy,xx=np.divmod(m['ix'],w)
    page,row=np.divmod(yy,rows)
    inds=row,xx+page*w
    rgb=np.zeros((rows,w*pages,3),'u1')
    rgb[inds]=m['rgb']
    times=m['time']
    assert (m['count']>=2).all() and times.min()>0 and times.max()<=len(SEQ)
    assert np.all((times-1)%3!=1)
    clock=np.zeros_like(rgb)
    opacity=m['opacity']
    clock[inds]=np.stack((opacity,times//256,times%256),axis=1).astype('u1')
    data=dict(shape=[w,h,rows,pages],axes=m['axes'].ravel().tolist(),
              origin=m['origin'].tolist(),step=float(m['step']),frames=len(SEQ),
              first=int(SEQ[0]),last=int(SEQ[-1]),image=encode(rgb),clock=encode(clock))
    path=FIXED/'joint_fit/near_lane_photos.js'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('window.nearLanePhotos='+json.dumps(data,separators=(',',':'))+';',encoding='ascii')
    tmp.replace(path)
    print(len(times),'locked samples',path.stat().st_size,'bytes',data['shape'])


if __name__=='__main__':pack(*sys.argv[1:])
