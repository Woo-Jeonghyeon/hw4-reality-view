"""No road-plane assumption: compare actual same-camera renders in image space."""
from clip import FIXED, MODELS, cv2, np, rays, SEQ, TIMELINE, exposure_poses
from joint_geometry import WORK, CAMS, KEYS
import json
from pathlib import Path

GALLERY=FIXED/'joint_fit'
RIG=json.loads((GALLERY/'source_rig.js').read_text().split('=',1)[1].strip().rstrip(';'))
SRC=WORK/'sources'

def virtual(cam,uv):
    m=RIG[cam]
    b=np.array([m['r'],-np.array(m['u']),m['f']])
    p=rays(MODELS[cam],uv)@b.T
    return p[:,:2]/p[:,2,None]*m['focal']+[319.5,179.5]

def local_measure(images,uv,radius=4):
    # Same 9x9 patches for both panels. Do not search for the best offset.
    d=np.arange(-radius,radius+1,dtype='f')
    offset=np.stack(np.meshgrid(d,d),axis=-1).reshape(-1,2)
    p=(uv[:,None]+offset).astype('f')
    orig,before,after=[cv2.remap(im,p,None,cv2.INTER_LINEAR).astype('f') for im in images]
    return np.column_stack([abs(q-orig).mean((1,2)) for q in [before,after]])

def read(cam,k):
    im=cv2.imread(str(SRC/cam/f'{k:03}.png'))
    assert im is not None and im.shape==(360,1280,3), (cam,k)
    return np.hsplit(im,2)

def aggregate(p):
    def stat(t):
        if not len(t):return {}
        ids=np.unique(t[:,0])
        avg=np.array([t[t[:,0]==k,1:].mean(0) for k in ids])
        return dict(samples=len(t),frames=len(avg),mean_pixels=t[:,1:].mean(0).round(3).tolist(),
                    frame_mean=avg.mean(0).round(3).tolist(),frame_median=np.median(avg,axis=0).round(3).tolist(),
                    improved_frames=int((avg[:,1]<avg[:,0]-.05).sum()),worse_frames=int((avg[:,1]>avg[:,0]+.05).sum()))
    return dict(all=stat(p),by_2s=[stat(p[(p[:,0]>=k)&(p[:,0]<k+60)]) for k in range(0,len(SEQ),60)])

def check():
    data=np.load(WORK/'curves.npz')
    np.testing.assert_allclose(np.array(TIMELINE['sourcePoses'])[:,:3],exposure_poses(),atol=1.e-5)
    video=cv2.VideoCapture(str(GALLERY/'source_views.mp4'))
    assert int(video.get(7))==600
    report=dict(note='MAE over 9 x 9 RGB patches at each withheld detection in rectified 640 x 360. [before,after]. Frames equally weighted in frame_mean. No search and no assumed road depth. Same drive, not independent scene training.')
    rows={(cam,kind):[] for cam in CAMS for kind in KEYS}
    for k in range(len(SEQ)):
        assert video.grab()
        if k%3!=1:continue
        ok,strip=video.retrieve()
        assert ok and int(video.get(1))==k+1
        for ci,cam in enumerate(CAMS):
            im=strip[:,0:640] if ci==0 else strip[:,1280:]
            before,after=read(cam,k)
            for kind in KEYS:
                a=data[kind+'_holdout']
                uv=virtual(cam,a[(a[:,0]==k)&(a[:,1]==ci),2:4])
                keep=((uv>5)&(uv<[634,354])).all(1)
                if not keep.any():continue
                m=local_measure([im,before,after],uv[keep])
                rows[cam,kind].append(np.c_[np.full(len(m),k),m])
    video.release()
    for cam in CAMS:
        report[cam]={}
        for kind in KEYS:
            p=np.vstack(rows[cam,kind])
            report[cam][kind]=aggregate(p)
            print(cam,kind,report[cam][kind]['all'])
    (WORK/'joint_source.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__':check()
