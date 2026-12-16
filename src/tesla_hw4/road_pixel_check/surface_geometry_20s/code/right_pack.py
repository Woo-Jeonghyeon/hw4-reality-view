"""Losslessly tile spatially cropped world photos and reveal clocks for WebGL."""
from right_road import *
from clip import FIXED
from pack_lane_lock import encode
import base64,json,sys


def encode_levels(records):
    first=records[0]
    h0,w0=map(int,first['shape'])
    levels=len(records)
    cells=[]
    for d in records:
        for field in ('axes','origin','shape','step'):
            if not np.array_equal(d[field],first[field]):raise ValueError('Inconsistent grid')
        if np.any(d['count']<2):raise ValueError('No confirmation')
        t=d['time'].astype('i')
        if np.any((t<1)|(t>len(SEQ))|((t-1)%3==1)):raise ValueError('Invalid exposure')
        if np.any((d['opacity']<1)|(d['opacity']>255)):raise ValueError('Opacity')
        if len(d['ix'])<1 or np.any(np.diff(d['ix'])<=0) or d['ix'][0]<0 or d['ix'][-1]>=h0*w0:
            raise ValueError('Coordinates')
        cells.append(np.divmod(d['ix'],w0))
    u0=max(0,min(int(x.min()) for y,x in cells)-2)
    v0=max(0,min(int(y.min()) for y,x in cells)-2)
    w=min(w0,max(int(x.max()) for y,x in cells)+3)-u0
    h=min(h0,max(int(y.max()) for y,x in cells)+3)-v0
    pages=(h+3999)//4000
    rows=(h+pages-1)//pages
    if w*pages*levels>4096:raise ValueError('Atlas too wide for GPU')
    image=np.zeros((rows,w*pages*levels,3),'u1')
    stamp=np.zeros_like(image)
    for i,(m,(y,x)) in enumerate(zip(records,cells)):
        page,yy=np.divmod(y-v0,rows)
        pos=yy,x-u0+(i*pages+page)*w
        image[pos]=m['rgb']
        t=m['time']
        stamp[pos]=np.stack((m['opacity'],t//256,t%256),1)
    return dict(shape=[w,h,rows,pages],levels=levels,grid=[u0,v0,w0,h0],
          axes=first['axes'].ravel().tolist(),step=float(first['step']),
          origin=(first['origin']+first['step']*np.array([u0,v0])).tolist(),
          frames=len(SEQ),first=int(SEQ[0]),last=int(SEQ[-1]),image=encode(image),clock=encode(stamp))


def decode_level(info,index):
    def unpack(key):
        a=cv2.imdecode(np.frombuffer(base64.b64decode(info[key]),'u1'),1)
        w,h,rows,pages=info['shape']
        part=a[:,index*w*pages:(index+1)*w*pages]
        return part.reshape(rows,pages,w,3).transpose(1,0,2,3).reshape(rows*pages,w,3)[:h]
    stamp=unpack('clock')
    y,x=np.where(stamp[:,:,0]>0)
    u,v,w0,h0=info['grid']
    return dict(ix=(y+v)*w0+x+u,rgb=unpack('image')[y,x],opacity=stamp[y,x,0],
                time=stamp[y,x,1].astype('i')*256+stamp[y,x,2])


def publish(names,verify_only=False):
    data=[dict(np.load(RDIR/(name+'.npz'))) for name in names]
    info=encode_levels(data)
    for j,m in enumerate(data):
        out=decode_level(info,j)
        for key in ['rgb','opacity','time','ix']:np.testing.assert_array_equal(m[key],out[key])
    from right_flow import encode_flow
    info['flow']=encode_flow(data,info)
    dest=FIXED/'joint_fit/right_road_photos.js'
    script='window.rightRoadPhotos='+json.dumps(info,separators=(',',':'))+';'
    if verify_only:
        if script.encode('ascii')!=dest.read_bytes():
            raise ValueError('Rebuilt right road differs from the active asset')
        print('Verified identical viewer asset',dest.stat().st_size,'bytes')
        return
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(script,encoding='ascii')
    tmp.replace(dest)
    print('Roundtrip',info['shape'],dest.stat().st_size,[len(m['ix']) for m in data],flush=True)


if __name__=='__main__':publish(sys.argv[1:] or ['far_registered','middle_registered','right_near'])
