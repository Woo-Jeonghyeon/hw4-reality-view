"""Locate the two edges of the right sidewalk in original calibrated frames."""
import json
import sys
import numpy as np
import cv2
from clip import (CACHE, DISPLAY_POSE, FIXED, MODELS, SEQ, frame, labels, project,
                  source_clock, to_ego)
from lane_sources import STUDY, elevation
from pack_lane_lock import encode


WORK = CACHE / 'right_sidewalk'
WORK.mkdir(exist_ok=True)
DEST = FIXED / 'joint_fit'
AXES = np.load(STUDY / 'levelled.npz')['axes']
STEP = .10
STATION = .25
trajectory = DISPLAY_POSE[:, :2] @ AXES.T
X = np.arange(np.floor(trajectory[:, 0].min()) + 5,
              np.ceil(trajectory[:, 0].max()) + 27, STEP)
Y = np.arange(np.floor(trajectory[:, 1].min()) - 10,
              np.ceil(trajectory[:, 1].max()) + 52, STATION)
CAMERAS = ('front', 'right_pillar')
FRONT, PILLAR = 0, 1


def surface_stamp(z, first):
    """Browser RGB: millimetres + 128, then first usable tick (1-based).
    A zero clock means unsupported, independent of the signed elevation.
    """
    first=np.atleast_2d(np.asarray(first,dtype=int))
    z=np.atleast_2d(z)
    if z.shape!=first.shape:raise ValueError('Height and clock grids must match')
    mm=np.where(first>0,np.rint(z*1000),0)
    if not np.all(np.isfinite(mm)&(mm>=-128)&(mm<=127)&(first>=0)&(first<=len(SEQ))):
        raise ValueError('Invalid sidewalk height or release time')
    return np.stack((mm+128,first//256,first%256),axis=-1).astype('u1')


def candidates(rgb, lab):
    """Score a bright strip with a rising and falling edge and a grassy flank."""
    gray = rgb.mean(axis=2).astype('f')
    smooth = cv2.GaussianBlur(gray, (5, 5), .9, sigmaY=1.1)
    slope = np.roll(smooth, -2, axis=1) - np.roll(smooth, 2, axis=1)
    brightness = np.full(gray.shape, -1., 'f')
    best_width = np.zeros(gray.shape, 'i2')
    for width in range(5, 26):
        far = np.roll(slope, -width, axis=1)
        mid = np.arange(len(X)) + width // 2
        mid = np.minimum(mid, len(X)-1)
        inner=np.stack([np.roll(smooth,-max(1,round(width*f)),axis=1) for f in (.25,.5,.75)])
        inside=np.median(inner,axis=0)
        path = ((lab[:, mid] == 11).astype(int) +
                (np.roll(lab, -max(1,width//4),axis=1)==11) +
                (np.roll(lab, -(3*width//4),axis=1)==11))
        left = np.roll(lab, 3, axis=1)
        right = np.roll(lab, -width-4, axis=1)
        outer_grass = ((right == 9) | (np.roll(right, -4, axis=1)==9))
        flank = np.maximum(np.roll(smooth, 3, axis=1),np.roll(smooth,-width-3,axis=1))
        score = np.minimum(slope, -far) + .55*np.maximum(inside-flank, 0)
        valid = (slope>4)&(far<-5)&(inside-flank>5)&(path>=1)&outer_grass
        valid &= (lab[:,mid]!=6)&np.isin(left,[6,9,11,13])&(lab!=255)
        valid[:,:8] = False
        valid[:,-width-9:] = False
        # A shadow across one scan can split a footpath in two. Prefer the
        # edge pair that also has colour/label support along the sidewalk.
        support=cv2.GaussianBlur(valid.astype('f'),(5,9),1.,sigmaY=2.)
        neighbours=cv2.GaussianBlur(np.where(valid,score,0.),(5,9),1.,sigmaY=2.)
        score=.35*score+.65*neighbours+4*path
        good = valid & (support>.30) & (score>brightness)
        brightness[good]=score[good]
        best_width[good]=width
    chosen = np.argmax(brightness,axis=1)
    rows=np.arange(len(rgb))
    strength=brightness[rows,chosen]
    width=best_width[rows,chosen]
    # Discard isolated stripes at driveway entrances, cars, and segmentation edges.
    support=np.zeros(len(rows),int)
    for dy in (-3,-2,-1,1,2,3):
        neighbours=rows+dy
        valid=(neighbours>=0)&(neighbours<len(rows))
        kk=np.clip(neighbours,0,len(rows)-1)
        support+=valid&(strength[kk]>7)&(abs(chosen-chosen[kk])<=4)&(abs(width-width[kk])<=5)
    return chosen,width,strength,(strength>=9)&(support>=2)


def sample(k,cam):
    ego=DISPLAY_POSE[k,:2] @ AXES.T
    lo,hi = (10,48) if cam==FRONT else (-4,13)
    station_ids=np.flatnonzero((Y>=ego[1]+lo)&(Y<=ego[1]+hi))
    gx,gy=np.meshgrid(X,Y[station_ids])
    xy=np.column_stack((gx.ravel(),gy.ravel())) @ AXES
    z=elevation(k,xy)
    world=np.column_stack((xy,z))
    key=CAMERAS[cam]
    model=MODELS[key]
    local=to_ego(k,world)
    # Use the fitted physical lenses. The screen-space correction for lane
    # paint on asphalt is not a sidewalk calibration.
    uv,axial=project(model,local)
    uv=uv.astype('f')
    valid=(axial>1)&(uv[:,0]>3)&(uv[:,0]<636)&(uv[:,1]>3)&(uv[:,1]<412)&(local[:,0]>6)
    uv[~valid]=-100
    grid=uv.reshape(*gx.shape,2)
    rgb=cv2.remap(frame(k,key),grid,None,cv2.INTER_LINEAR)
    lab=cv2.remap(labels(k,key),grid,None,cv2.INTER_NEAREST,borderValue=255)
    near,width,quality,ok=candidates(rgb,lab)
    ii=np.flatnonzero(ok)
    features=np.column_stack((np.full(len(ii),k),np.full(len(ii),cam),station_ids[ii],
                              near[ii],width[ii],quality[ii],z.reshape(gx.shape)[ii,near[ii]]))
    return features,rgb[ii],lab[ii]


def collect():
    observations=[];photos=[];classes=[]
    with source_clock(True):
        for k in range(len(SEQ)):
            for cam in (FRONT,PILLAR):
                record,photo,lab=sample(k,cam)
                if len(record):
                    observations.append(record);photos.append(photo);classes.append(lab)
            if k%100==0:print('source frames',k,flush=True)
    np.savez_compressed(WORK/'physical_observations.npz',records=np.vstack(observations),
                        photos=np.vstack(photos),labels=np.vstack(classes))

def observed_grass(records,photos,classes,front,side,station,offsets):
    """Estimate the grass colour at fixed world points outside a verified edge.

    The front camera can lose sight of the outer verge at its image boundary.
    Such missing pixels carry no vote. Both cameras must have multiple actual
    observations. The closer pillar supplies colour and must see a continuous
    lawn. Reject repeated road detections in either camera.
    """
    result=np.zeros((len(X),4),'u1')
    votes=[]
    for camera,indices in enumerate((front,side)):
        # Prefer the exact station; the nearest adjacent 25 cm scan can
        # support the same lawn in a distant front exposure. Count it once.
        distance=abs(records[indices,2]-station)
        close=indices[np.argsort(distance,kind='stable')]
        close=close[abs(records[close,2]-station)<=1]
        _,first=np.unique(records[close,0],return_index=True)
        ids=close[first]
        if len(ids)<2:
            return result
        masks=classes[ids]
        grass=masks==9
        counts=grass.sum(axis=0)
        visible=(masks!=255).sum(axis=0)
        roads=(masks==6).sum(axis=0)
        valid=(counts>=2)&(roads<2)
        if camera==PILLAR:
            valid &= (counts*3>=visible*2)&(roads==0)
        valid &= np.any(grass[records[ids,2]==station],axis=0)
        mean=(photos[ids]*grass[:,:,None]).sum(axis=0)/np.maximum(1,counts[:,None])
        votes.append((valid,mean))
    (front_ok,front_rgb),(side_ok,side_rgb)=votes
    agree=front_ok&side_ok&(np.mean(abs(front_rgb-side_rgb),axis=1)<22)&(offsets<=35)
    # A separate patch of lawn behind a driveway cannot extend this one.
    # The semantic mask can straddle a thin strip of sidewalk near the
    # measured edge. Start the run at the first confirmed grass sample.
    start=np.flatnonzero(agree&(offsets>=4)&(offsets<=13))
    if not len(start):
        return result
    outside=np.arange(start[0],len(X))
    missing=~agree[outside]
    # Only supported cells are used, including across short gaps from shade.
    gaps=np.flatnonzero(np.convolve(missing,np.ones(5),mode='valid')==5)
    if len(gaps):
        agree[outside[gaps[0]:]]=False
    # Keep the measured transition and its immediate shoulders intact.
    ramp=np.clip((offsets-8)/4,0,1)
    result[:,:3]=np.rint(side_rgb).astype('u1')
    result[:,3]=np.rint(255*ramp*agree).astype('u1')
    return result


def grass_border(records,photos,classes):
    """Allow a narrow strip at the grass edge when the same outer edge is
    reproducible from both cameras but the width of the pale sidewalk is ambiguous."""
    times=records[:,0].astype(int)
    edge=records[:,3]+records[:,4]
    train=times%3!=1
    starts=np.full(len(Y),np.nan)
    ready=np.zeros(len(Y),'u2')
    height=np.zeros(len(Y),'f')
    data=np.zeros((len(Y),len(X),4),'u1')
    overlap=np.zeros_like(data)
    pixels=np.arange(len(X))
    tone=photos.mean(2,dtype=np.float32)
    drop=(np.roll(tone,3,axis=1)+np.roll(tone,2,axis=1)
          -np.roll(tone,-2,axis=1)-np.roll(tone,-3,axis=1))*.5
    for station in range(len(Y)):
        side=np.flatnonzero(train&(records[:,2]==station)&(records[:,1]==PILLAR))
        neighbours=np.flatnonzero(train&(abs(records[:,2]-station)<=2)&(records[:,1]==PILLAR))
        front=np.flatnonzero(train&(np.abs(records[:,2]-station)<=2)&(records[:,1]==FRONT))
        for j in neighbours:
            current=times[j]
            nearby=neighbours[(times[neighbours]<=current)&(times[neighbours]>=current-15)&(abs(edge[neighbours]-edge[j])<=3)]
            exposures=np.unique(times[nearby])
            if len(exposures)<3 or np.ptp(exposures)<3:continue
            reference=round(float(np.median(edge[nearby])))
            recent=side[(times[side]<=current)&(times[side]>=current-15)]
            if len(recent)<2 or not np.any(abs(edge[recent]-reference)<=3):continue
            # Confirm the proposal on the original scan at this exact station,
            # including frames where an inner curb won the two-edge detector.
            choices=reference+np.arange(-2,3)
            positions=choices[np.argmax(drop[recent[:,None],choices],axis=1)]
            clear=(drop[recent,positions]>=10)&np.isin(classes[recent,positions+3],[9,11])
            recent=recent[clear];positions=positions[clear]
            if len(recent)<2 or np.ptp(times[recent])<2:continue
            estimate=np.median(positions)
            past=front[(times[front]<current)&(times[front]>=current-140)]
            previous=past[abs(edge[past]-estimate)<=5]
            if len(previous)<3:continue
            # One vote per exposure; duplicate scans from a single distant
            # frame do not independently locate the boundary.
            agreed=[]
            for t in np.unique(times[previous]):
                observations=previous[times[previous]==t]
                agreed.append(observations[np.argmin(abs(edge[observations]-estimate))])
            agreed=np.asarray(agreed)
            if len(agreed)<3 or np.ptp(times[agreed])<3:continue
            anchor=.78*estimate+.22*np.median(edge[agreed])
            offsets=pixels-anchor
            samples=[];weights=[];side_grass=[]
            for obs,position in zip(recent,positions):
                u=np.clip(position+offsets,0,len(X)-1)
                lo=np.floor(u).astype(int);hi=np.minimum(lo+1,len(X)-1)
                f=(u-lo)[:,None]
                samples.append(photos[obs,lo]*(1-f)+photos[obs,hi]*f)
                weights.append(np.isin(classes[obs,lo],[9,11])&np.isin(classes[obs,hi],[9,11]))
                side_grass.append((classes[obs,lo]==9)&(classes[obs,hi]==9))
            weights=np.array(weights)
            count=weights.sum(0)
            rgb=np.sum(np.array(samples)*weights[:,:,None],axis=0)/np.maximum(count[:,None],1)
            # Only a short margin inside the sidewalk is justified by this edge.
            alpha=np.clip(np.minimum((offsets+5)/3,(13-offsets)/6),0,1)*(count>=2)
            # Extend onto actual grass while it is continuously observed from
            # both sides of the pass. Stop at occlusions and parking entrances.
            source_x=np.clip(np.rint(edge[agreed,None]+offsets).astype(int),0,len(X)-1)
            front_grass=classes[agreed[:,None],source_x]==9
            front_rgb=np.median(photos[agreed[:,None],source_x],axis=0)
            compatible=(np.mean(side_grass,axis=0)>=.66)&(front_grass.mean(0)>=.66)&(count>=2)
            compatible &= np.mean(abs(front_rgb-rgb),axis=1)<=26
            outside=np.flatnonzero(offsets>=6)
            if len(outside):
                missing=~compatible[outside]
                breaks=np.flatnonzero(missing[:-1]&missing[1:])
                stop=len(outside) if not len(breaks) else breaks[0]
                supported=outside[:stop]
                if len(supported):
                    fade=np.clip((supported[-1]+1-supported)/3.,0,1)
                    alpha[supported]=np.maximum(alpha[supported],fade*compatible[supported])
            data[station,:,:3]=np.rint(rgb).astype('u1')
            data[station,:,3]=np.rint(alpha*238).astype('u1')
            overlap[station]=observed_grass(records,photos,classes,past,recent,station,offsets)
            starts[station]=anchor
            height[station]=np.median(records[recent,6])
            ready[station]=current+1
            break
    return data,ready,height,abs(np.diff(starts))<=4,overlap


def confirmed_texture(data,ready,continuity,rows,mix):
    valid=continuity
    confirmed_at=np.full(len(valid),65535,'u2')
    for i in np.flatnonzero(valid):
        if valid[i:i+4].sum()==4:
            confirmed_at[i:i+4]=np.minimum(confirmed_at[i:i+4],max(ready[i:i+5]))
    valid=confirmed_at<65535
    active=valid[rows]
    rgba=np.rint(data[rows]*(1-mix)+data[rows+1]*mix).astype('u1')
    rgba[:,:,3]=np.minimum(rgba[:,:,3],np.minimum(data[rows,:,3],data[rows+1,:,3]))
    rgba[~active,:,3]=0
    padded=np.r_[False,active,False].astype(int)
    for start,end in zip(np.flatnonzero(np.diff(padded)==1),np.flatnonzero(np.diff(padded)==-1)):
        left=np.arange(1,end-start+1)
        feather=np.minimum(np.minimum(left,left[::-1])/5.,1.)
        rgba[start:end,:,3]=np.rint(rgba[start:end,:,3]*feather[:,None])
    clock=np.broadcast_to(confirmed_at[rows,None],rgba.shape[:2]).copy()
    clock[rgba[:,:,3]==0]=0
    return rgba,clock,valid


def build():
    with np.load(WORK/'physical_observations.npz') as obs:
        records, photos, classes = (obs[name] for name in ('records','photos','labels'))
    centres=records[:,3]+records[:,4]/2
    widths=records[:,4]
    times=records[:,0].astype(int)
    data=np.zeros((len(Y),len(X),4),'u1')
    ready=np.zeros(len(Y),'u2')
    height=np.zeros(len(Y),'f')
    fits=[]
    for station in range(len(Y)):
        used=(records[:,2]==station)&(times%3!=1)
        # At long range one original front pixel spans several 25 cm stations.
        # Pool the adjoining metre, but count each exposure only once.
        fronts=np.flatnonzero((np.abs(records[:,2]-station)<=2)&(times%3!=1)&(records[:,1]==FRONT))
        side=np.flatnonzero(used&(records[:,1]==PILLAR))
        if len(fronts)<3 or len(side)<2:continue
        for i in side[1:]:
            current=times[i]
            a=side[(times[side]<=current)&(times[side]>=current-15)
                   &(abs(centres[side]-centres[i])<=4)&(abs(widths[side]-widths[i])<=4)]
            if len(a)<2 or np.ptp(times[a])<2:continue
            centre,width=np.median(centres[a]),np.median(widths[a])
            past=fronts[(times[fronts]<current)&(times[fronts]>=current-140)]
            # Both boundaries must fit the same strip. Broad, distant strips
            # with only one matching edge also occur in parking lots.
            near,far=centre-width/2,centre+width/2
            # Discretising each edge to the nearest 10 cm introduces up to
            # one cell of uncertainty in its measured width.
            compatible=(abs(centres[past]-centre)<=11)&(abs(widths[past]-width)<=6)
            past=past[compatible]
            if len(past)<3:continue
            # Require a group of front observations close in both time and shape.
            sink=None
            for p in past[::-1]:
                cluster=past[(times[past]<=times[p])&(times[past]>=times[p]-15)
                    &(abs(centres[past]-centres[p])<=4)&(abs(widths[past]-widths[p])<=4)]
                frames,first=np.unique(times[cluster],return_index=True)
                if len(frames)>=2 and np.ptp(frames)>=2 and len(cluster)>=3:
                    sink=cluster[first];break
            if sink is None:continue
            # Pillar measurements are nearer. Give the more distant front
            # measurements a smaller vote and use one persistent world position.
            start=.78*near+.22*np.median(records[sink,3])
            end=.78*far+.22*np.median(records[sink,3]+widths[sink])
            pixels=np.arange(len(X)); fraction=(pixels-start)/(end-start)
            mix=[];weights=[]
            for j in a[-7:]:
                source=records[j,3]+fraction*widths[j]
                source=np.clip(source,0,len(X)-1)
                low=np.floor(source).astype(int);hi=np.minimum(low+1,len(X)-1)
                alpha=(source-low)[:,None]
                mix.append(photos[j,low]*(1-alpha)+photos[j,hi]*alpha)
                weights.append(np.isin(classes[j,low],[9,11])&np.isin(classes[j,hi],[9,11]))
            weights=np.asarray(weights)
            count=weights.sum(0)
            pixel_rgb=np.sum(np.stack(mix)*weights[:,:,None],axis=0)/np.maximum(1,count[:,None])
            # Do not replace asphalt or invent grass beyond what the camera saw.
            margin=np.minimum(pixels-(start-7),(end+12)-pixels)
            opacity=np.clip(margin/5,0,1)*np.where(count>=2,1.,0.)
            data[station,:,:3]=np.rint(pixel_rgb).astype('u1')
            data[station,:,3]=np.rint(238*opacity).astype('u1')
            ready[station]=current+1
            height[station]=np.median(records[a,6])
            fits.append([station,current,start,end,*np.median(records[sink,3:5],axis=0),
                         near,width,len(a),len(sink)])
            break
    if not fits:raise RuntimeError('No cross-camera sidewalk agreement')
    fits=np.array(fits)
    # Do not bridge an unobserved driveway or a lateral discontinuity.
    near=np.full(len(Y),np.nan);far=near.copy()
    near[fits[:,0].astype(int)]=fits[:,2];far[fits[:,0].astype(int)]=fits[:,3]
    scale_y=np.arange(0,len(Y)-1,STEP/STATION)
    rows=scale_y.astype(int);mix=(scale_y-rows)[:,None,None]
    both=(abs(np.diff(near))<4)&(abs(np.diff(far))<4)
    rgba,times_map,valid=confirmed_texture(data,ready,both,rows,mix)
    outer,outer_ready,outer_height,agreement,overlap=grass_border(records,photos,classes)
    grass,grass_clock,outer_valid=confirmed_texture(outer,outer_ready,agreement,rows,mix)
    support,support_clock,_=confirmed_texture(overlap,outer_ready,agreement,rows,mix)
    # Reuse the first verified surface for each texel. Later observations
    # cannot replace a supported photograph with a different strip.
    take=(grass_clock>0)&((times_map==0)|(grass_clock<times_map))
    rgba[take]=grass[take]
    times_map[take]=grass_clock[take]
    if not times_map.any():raise RuntimeError('No continuous verified sidewalk')
    height=np.where(ready>0,height,outer_height)
    z=np.interp(scale_y,np.arange(len(Y)),height)
    stamp=np.stack((rgba[:,:,3],times_map//256,times_map%256),2).astype('u1')
    evidence=np.stack((support[:,:,3],support_clock//256,support_clock%256),2).astype('u1')
    pages=(len(rows)+3999)//4000
    page_rows=(len(rows)+pages-1)//pages
    def pack(im):
        padding=np.zeros((pages*page_rows-len(im),len(X),3),'u1')
        return encode(np.vstack((im,padding)).reshape(pages,page_rows,len(X),3)
                      .transpose(1,0,2,3).reshape(page_rows,-1,3))
    info=dict(shape=[len(X),len(rows),page_rows,pages],axes=AXES.ravel().tolist(),
              origin=[float(X[0]),float(Y[0])],step=STEP,frames=len(SEQ),
              first=int(SEQ[0]),last=int(SEQ[-1]),image=pack(rgba[:,:,:3]),clock=pack(stamp),
              grassImage=pack(support[:,:,:3]),grassClock=pack(evidence),
              height_mm=np.rint(1000*z).astype(int).tolist())
    dest=DEST/'right_sidewalk.js'
    tmp=dest.with_suffix('.part')
    tmp.write_text('window.rightSidewalk='+json.dumps(info,separators=(',',':'))+';',encoding='ascii')
    tmp.replace(dest)
    np.savez_compressed(WORK/'fit.npz',fits=fits,valid=valid,outer_valid=outer_valid,ready=ready)
    print('matched, continuous stations',len(fits),int(valid.sum()),'of',len(Y),'texels',np.count_nonzero(times_map))
    print('around 5.77',[(round(Y[i],2),int(ready[i])) for i in np.flatnonzero(valid) if 72<Y[i]<80][::3])


if __name__=='__main__':
    if '--build' not in sys.argv:collect()
    build()
