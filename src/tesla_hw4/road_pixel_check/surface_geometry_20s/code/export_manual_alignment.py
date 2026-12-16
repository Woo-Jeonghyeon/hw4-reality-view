"""Package the six synchronized road crops on demand for the one existing GPU viewer.

Pixels are in *source camera* coordinates. The viewer projects them once with
the same equations as ManualCuts, after the independently selected correction.
"""
import base64
from pillar_manual_alignment import *
from compare_projection_cuts import legacy,axes
from calibrate_hw4_road import basis

ASSETS=OUT/'manual_road'
ASSETS.mkdir(exist_ok=True)
CROP=144
ATLAS_W=1920
ATLAS_H=(416-CROP)*2
# Source alpha carries only the binary road mask. Use nonzero values for
# both cases so unmasked left pillar pixels survive even in overview mode.
MASK_ON,MASK_OFF=255,128

def metadata():
    gs=RegisteredFloor()
    details=[]
    try:
        d=gs.drive
        for k,seq in enumerate(SEQ):
            s=int(seq)
            entry=dict(seq=s,lateral=[*(axes[1]@d.world_axes(s)[:2,:2]),d.pos[s-d.first]@axes[1]])
            for cam in (LP,LR):
                box=np.array(legacy.BOXES[cam])
                p=[2.,2.,0.,0.]
                if box[0,0]<=s<=box[-1,0]:
                    p=np.array([np.interp(s,box[:,0],a)/.5625 for a in box[:,1:].T])+[-8,-6,8,8]
                entry[cam]=[float(f) for f in p]
            details.append(entry)
    finally:gs.close()
    return details

def pack(pics,k,quality):
    out=np.empty((ATLAS_H,ATLAS_W,4),'u1')
    for i,cam in enumerate(ORDER):
        y,x=(i//3)*(416-CROP),(i%3)*640
        patch=out[y:y+416-CROP,x:x+640]
        patch[:,:,:3]=pics[cam][CROP:]
        if cam in ('front',LP,RP):
            mask=cv2.dilate((labels(k,cam)==6).astype('u1'),np.ones((5,5),'u1'))
            patch[:,:,3]=np.where(mask[CROP:]>0,MASK_ON,MASK_OFF)
        else:patch[:,:,3]=MASK_ON
        # Regions never sampled by the crop shader, even at the slider limits.
        # Leave a guard band around the valid footprint for bilinear filtering.
        # The right seam comparison also samples observed paint between rows 248 and 298.
        lo,hi={'back':(150,342),LR:(288,416),'right_repeater':(242,416)}.get(cam,(192,416))
        patch[:lo-CROP]=[0,0,0,MASK_ON]
        patch[hi-CROP:]=[0,0,0,MASK_ON]
    ok,enc=cv2.imencode('.webp',out,[cv2.IMWRITE_WEBP_QUALITY,quality])
    if not ok:raise RuntimeError('WebP encode')
    if k%60==0:
        restored=cv2.imdecode(enc,cv2.IMREAD_UNCHANGED)
        assert restored.shape==out.shape
        assert np.array_equal(restored[:,:,3],out[:,:,3])
        print('checked source',k,len(enc),round(float(cv2.absdiff(restored[:,:,:3],out[:,:,:3]).mean()),3),flush=True)
    return base64.b64encode(enc).decode('ascii')

def textures(quality=93):
    temp=D/'raw_camera_crops.partial.js'
    inputs=source_ids()
    readers=open_sources()
    try:
        with temp.open('w',encoding='ascii',newline='\n') as fp:
            fp.write('window.hw4ManualCrops={quality:'+str(quality)+',source:'+json.dumps(inputs)+',frames:[\n')
            for k,s in enumerate(SEQ):
                pics={c:r.read(int(s)) for c,r in readers.items()}
                fp.write('"'+pack(pics,k,quality)+'",\n')
            fp.write(']};\n')
    finally:
        for r in readers.values():r.cap.release()
    assert inputs==source_ids() and len(SEQ)==600
    target=ASSETS/'camera_crops.js'
    temp.replace(target)
    print('source package',target.stat().st_size)

def write_details(c):
    report=json.loads((D/'before_after.json').read_text())
    data=metadata()
    import csv
    with (Path(__file__).parent.parent/'manual_validation'/'left_v.csv').open() as src:
        for v in csv.DictReader(src):
            entry=data[int(v['k'])]
            assert int(v['hw4'])==entry['seq']
            def uv(cam,name):
                p=ground(MODELS[cam],np.array([[float(v[name+'_u']),float(v[name+'_v'])]]))
                return apply_h(p,G)[0].tolist()
            entry['vertex']=dict(number=int(v['name'][4:]),example=bool(int(v['illustrated'])),
                                  p=uv(LP,'lp'),r=uv(LR,'lr'))
    for k,r in enumerate(report['rows']):
        assert data[k]['seq']==r['source']
        # Default comparison uses independent re-detection in both images.
        # When a slider moves, transport only that camera's baseline endpoints.
        data[k]['lines']=[None if not r[cam] else [a[:4] for a in r[cam]['segments']] for cam in KEYS]
    per_cam=[]
    for name in ORDER:
        m=MODELS[name]
        per_cam.append(dict(name=name,location=m[[6,7,4]].tolist(),
                            rotation=basis(*m[1:4]).T.ravel().tolist(),fk=m[[0,5]].tolist()))
    proj=dict(version=1,inputs=source_ids(),camera=per_cam,frame=data,
              projection=G.tolist(),inverse=GI.tolist(),hz=30,keys=KEYS,
              cropTop=CROP,params={key:asdict(c[key]) for key in KEYS})
    path=ASSETS/'projection.js'
    js=json.dumps(proj,separators=(',',':'),default=float,allow_nan=False)
    path.write_text('window.hw4ManualProjection='+js+';\n',encoding='ascii')
    print('projection',path.stat().st_size)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--textures',action='store_true')
    parser.add_argument('--quality',type=int,default=93)
    args=parser.parse_args()
    if args.textures:textures(args.quality)
    write_details(HAND)
