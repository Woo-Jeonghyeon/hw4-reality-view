"""Bake current-exposure, ego-local road textures near confidently visible front yellow paint."""
import base64
import hashlib
import json
from pathlib import Path

from hw4_auto_paint import VIEW, COLMAP, cv2, np, Reader, project, indices

STEP=.04
LEFT=-11.
NEAR=2.
PAGE_FRAMES=10


def stripe_alpha(photo, valid):
    b,g,r=photo.astype('f').transpose(2,0,1)
    chroma=(r+g)*.5-b
    yellow=(chroma>21)&(r>b+15)&(g>b+12)&(abs(r-g)<82)&valid
    count,labels,stats,_=cv2.connectedComponentsWithStats(yellow.astype('u1'))
    mask=np.zeros(valid.shape,'u1')
    for n in range(1,count):
        x,y,w,h,area=stats[n]
        if h<25 or area<2*h:continue
        rr,cc=np.where(labels[y:y+h,x:x+w]==n)
        widths=np.bincount(rr,minlength=h)
        good=np.flatnonzero((widths>=2)&(widths<=13))
        if len(good)<max(.69*h,24):continue
        means=np.bincount(rr,weights=cc,minlength=h)[good]/widths[good]
        slope,intercept=np.polyfit(good,means,1)
        if abs(slope)>.60:continue
        good_fit=abs(means-(slope*good+intercept))<2.8
        centers=np.rint(means).astype(int)+x
        rows=y+good
        shoulder=10
        safe=(centers>=shoulder)&(centers+shoulder<photo.shape[1])
        rows,centers=rows[safe],centers[safe]
        contrast=chroma[rows,centers]-np.maximum(chroma[rows,centers-shoulder],chroma[rows,centers+shoulder])
        keep=(contrast>=14)&good_fit[safe]
        if keep.sum()<max(20,.65*len(good)):continue
        mask[rows[keep],centers[keep]]=1
    if not mask.any():return mask
    distance=cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
    # Replace the road surface on either side of the stripe as well, so a
    # displaced older stripe cannot show through as a second yellow edge.
    weight=np.clip((1.-STEP*distance)/.25,0,1)
    border=cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)
    return np.rint(255*weight*np.clip(border/3,0,1)).astype('u1')


def bake(*,legacy=False):
    # The old front_road pages are the historical comparison. Keep their
    # geometry, image data and index untouched for a regular calibrated bake.
    masks_path=COLMAP.parent.parent/'vehicle_tracks20_contact/traffic_masks.json'
    metadata={}
    prefix="window.front" if legacy else "window.approvedFront"
    if legacy:
        calibration=json.loads((COLMAP.parent/'hw4_final_calibration_20s_640_4px'/'calibration.json').read_text())
        model=np.array(calibration['models']['front'])
        playback_path=VIEW/'playback_30.js'
        folder=VIEW/'front_road'
    else:
        from hw4_approved_road import CAMERAS,CONFIG,IDENTITY,camera_from_ground
        model=np.asarray(CAMERAS['front'])
        playback_path=VIEW/'fixed_calibration/playback_30.js'
        folder=VIEW/'fixed_calibration/approved_front_road'
        for p in (masks_path,COLMAP/'trajectory.csv'):
            if hashlib.sha256(p.read_bytes()).hexdigest()!=CONFIG['inputs'][p.name]:
                raise ValueError(f'{p.name} differs from the pinned road profile')
        metadata['calibration']=IDENTITY
    playback=json.loads(playback_path.read_text().split('=',1)[1].strip(';\r\n '))
    seqs=playback['sourceSeq']
    if not legacy:
        clock=CONFIG['clock']
        assert len(seqs)==clock['frames'] and seqs[0]==clock['first_seq'] and seqs[-1]==clock['last_seq']
        assert np.all(np.diff(seqs)>0)
    masks=json.loads(masks_path.read_text())['front']
    y,x=np.indices((825,550),dtype='f')
    local=np.dstack([LEFT+x*STEP,NEAR+y*STEP,np.zeros_like(x)])
    physical=local.copy()
    if not legacy:
        physical[:,:,:2]=camera_from_ground('front',local[:,:,:2])
    uv,z=project(model,physical)
    uv=uv.astype('f');u,v=uv.transpose(2,0,1)
    visible=(z>1.2)&(u>12)&(u<627)&(v>248)&(v<400)&(np.linalg.norm(local[:,:,:2],axis=2)<35)
    folder.mkdir(exist_ok=True)
    frames=[];page=[]
    reader=Reader('front',indices()['front'])
    try:
        for k,seq in enumerate(seqs):
            native=reader.read_native(seq)
            pixels=(uv+.5)*np.array([native.shape[1]/640,native.shape[0]/416],'f')-.5
            rgb=cv2.remap(native,pixels,None,cv2.INTER_LINEAR)
            source=np.zeros((416,640),'u1')
            # The road playback is 30 Hz; recorded object masks are 18 Hz.
            # For the single intervening native exposure expand the most recent
            # exclusion. Never reuse older road pixels or a future detection.
            mask_seq=seq if str(seq) in masks else seq-1
            if str(mask_seq) in masks:
                source.fill(255)
                for obj in masks[str(mask_seq)]:cv2.fillPoly(source,[np.array(obj['poly'],'i4')],0)
            margin=9 if mask_seq==seq else 19
            source=cv2.erode(source,np.ones((margin,margin),'u1'))
            valid=visible&(cv2.remap(source,uv,None,cv2.INTER_NEAREST)==255)
            alpha=stripe_alpha(rgb,valid)
            x0,y0,w,h=cv2.boundingRect(alpha)
            rect=None
            if w and h:
                rect=[LEFT+(x0-.5)*STEP,NEAR+(y0-.5)*STEP,w*STEP,h*STEP,w,h]
                region=np.s_[y0:y0+h,x0:x0+w]
                patch=np.dstack([rgb[region],alpha[region]])
                patch[patch[:,:,3]==0]=0
            else:patch=np.zeros((1,1,4),'u1')
            frames.append(rect)
            page.append(patch)
            if len(page)==PAGE_FRAMES or k+1==len(seqs):
                width=max(p.shape[1] for p in page)+2;height=max(p.shape[0] for p in page)+2
                sheet=np.zeros((height*2,width*5,4),'u1')
                for i,p in enumerate(page):
                    sy=height*(i//5)+1;sx=width*(i%5)+1
                    sheet[sy:sy+p.shape[0],sx:sx+p.shape[1]]=p
                    entry=frames[len(frames)-len(page)+i]
                    if entry:entry.extend([sx,sy])
                ok,png=cv2.imencode('.png',sheet);assert ok
                j=k//PAGE_FRAMES
                (folder/f'{j}.js').write_text(f'{prefix}Pages[{j}]="'+base64.b64encode(png).decode()+'";')
                page=[]
    finally:reader.cap.release()
    (folder/'index.js').write_text(prefix+'Road='+json.dumps(dict(pageFrames=PAGE_FRAMES,frames=frames,**metadata),separators=(',',':'))+';'+prefix+'Pages={};')
    print('supported frames',sum(bool(f) for f in frames),'of',len(frames),'opening',sum(bool(f) for f in frames[:120]))


if __name__=='__main__':
    cv2.setNumThreads(2)
    bake()
