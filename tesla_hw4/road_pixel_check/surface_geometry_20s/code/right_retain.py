"""Retain mutually supported dash edges from the existing registered photo pass."""
from right_road import *
from clip import POSE,ROT
from right_warp import corrections
from lane_lock import ramp


def blend(old,new,power):
    # Preserve the earlier real image where valid. Do not brighten pixels or
    # draw connecting strokes. The extra observation controls the release clock.
    return np.rint(old*power[:,None]+new*(1.-power[:,None])).astype('u1')


def retain(name='right_near',strength=.92):
    old=dict(np.load(STUDY/'levelled.npz'))
    source=dict(np.load(RDIR/'near_registered.npz'))
    idx=np.searchsorted(old['ix'],source['ix']).clip(0,len(old['ix'])-1)
    found=(old['ix'][idx]==source['ix'])&(old['cam'][idx]==3)&(old['count'][idx]>=2)
    step=float(source['step']);h,w=source['shape']
    j=source['time'].astype(int)-1
    row,col=np.divmod(source['ix'],w)
    point=(np.stack((col,row),1)*step+source['origin'])@source['axes']
    with source_clock(True):
        local=((point-POSE[j,:2])*ROT[j,:,0]).sum(1)
        edge=corrections()[j,0]
    gate=ramp(edge-local,1.1,1.94)
    stamp=old['time'][idx].astype('i')
    fresh=source['time'].astype('i')
    quality=old['opacity'][idx].astype('f')/255.
    keep=found&(stamp<=fresh+2)&(stamp>=fresh-8)&(gate>0.)
    rgb=old['rgb'][idx]
    value=rgb.mean(1)
    new=source['rgb'].mean(1)
    conf=ramp(quality,.39,.80)
    # Restore an older paint edge only if the fresh camera sample also
    # sees a white stroke nearby. Keep genuinely dark asphalt untouched.
    lo,hi=int(col.min()),int(col.max()+1)
    tmp=np.zeros((h,hi-lo),'u1')
    present=np.zeros((h,hi-lo),'u2')
    valid=(new>152.)&(source['opacity']>=110)&(np.ptp(source['rgb'],axis=1)<38)
    at=row[valid],col[valid]-lo
    tmp[at]=1
    present[at]=fresh[valid]
    kernel=np.ones((13,9),'u1')
    pos=row,col-lo
    seen=cv2.dilate(tmp,kernel)[pos]>0
    timestamp=cv2.dilate(present,kernel)[pos]
    keep&=seen&(timestamp<=fresh+1)
    stamp=np.maximum(stamp,timestamp)
    conf*=ramp(value,142.,164.)*(1.-ramp(new,159.,184.))*ramp(new,99.,125.)
    gain=np.clip(strength*gate*conf*keep,0.,1.)
    update=gain>.01
    source['rgb'][update]=blend(rgb[update],source['rgb'][update],gain[update])
    source['time'][update]=np.maximum(stamp,fresh)[update]
    assert not np.any((source['time'].astype('i')-1)%3==1)
    np.savez(RDIR/(name+'.npz'),**source)
    print('Existing photo',name,int(update.sum()),flush=True)


if __name__=='__main__':
    retain()
