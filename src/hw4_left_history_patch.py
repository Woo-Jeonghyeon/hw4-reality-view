"""Choose a historical exposure for each part of the left camera gap."""
import warnings

import cv2
import numpy as np

from refine_hw4_history_seams import CAMERAS, extra_objects, balance_patch, join_edges, register_patch
from render_hw4_registered_history import ROOT, FIRST, road, read_inputs

REGION = np.s_[0:235, 55:318]


def treeline(im):
    gray = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype("f"), (5,5), 0)
    sky = np.median(gray[20:43],axis=0)
    dark = ((gray[47:127] < sky-26) & (gray[47:127] < 140)).astype("uint8")
    dark = cv2.erode(dark,np.ones((5,1),np.uint8))
    return np.argmax(dark,axis=0)+47, dark.any(axis=0)


def skyline(shots, masks, keys, live, visible, seq, reference):
    # A single exposure carries the tree silhouettes across the upper gap.
    # Estimate its vertical parallax at the observed banks before resampling.
    h,w = visible.shape
    y,x = np.indices((h,w),dtype="f")
    cols = np.arange(w)
    line,seen = treeline(live)
    observed = seen & visible[line,cols] & visible[32,cols]
    guide, reliable = treeline(reference)
    guide[observed] = line[observed]
    reliable |= observed
    best = np.inf
    result = None
    for im,valid,key in zip(shots,masks,keys):
        curve,detected = treeline(im)
        anchors = observed & detected & valid[curve,cols] & valid[32,cols]
        target = (~visible[65]) & detected
        if anchors.sum() < 12 or target.sum()<12:
            continue
        delta = curve-line
        anchors &= abs(delta) < 28
        if anchors.sum()<12:
            continue
        a = cols[anchors]
        # The preceding composite supplies a coarse silhouette inside the gap.
        # Register the historical photograph to it while retaining the detail
        # of a single exposure. Only the skyline uses this vertical offset.
        inside = ~visible[65] & reliable & detected & valid[curve,cols] & (abs(curve-guide)<20)
        delta[inside] = (curve-guide)[inside]
        a = np.union1d(a,cols[inside])
        shifts = [np.median(delta[a[abs(a-u)<=9]]) for u in a]
        fit = np.polyfit(a,shifts,1)
        slope = np.clip(fit[0],-.1,.1)
        shift = (np.median(np.asarray(shifts)-slope*a)+slope*cols).astype("f")
        expected = ~visible[:112]
        coverage = (valid[:112] & expected).sum()/max(expected.sum(),1)
        cost = 55*(1-coverage)+.075*(seq-key)+np.median(abs(delta[a]-shift[a]))
        if cost>=best:
            continue
        best=cost
        my=y+shift[None,:]
        warped=cv2.remap(im,x,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        mask=cv2.remap(valid.astype("uint8"),x,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)>0
        # A tree and its immediate background share the same exposure.
        mask &= y < (curve-shift+26)[None,:]
        result=warped,mask
    return result


def native_pillar_frames(last):
    _, entries = read_inputs()
    frames = {i:s for c,i,s in entries if c=="left_pillar" and FIRST<=s<=last and s%12==0}
    cap = cv2.VideoCapture(str(ROOT/"videos/clip_00/left_pillar.mp4"))
    result = {}
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,min(frames))
        for i in range(min(frames),max(frames)+1):
            if not cap.grab():
                raise EOFError(i)
            if i in frames:
                ok,image=cap.retrieve()
                if not ok:
                    raise EOFError(i)
                result["left_pillar",frames[i]]=image
    finally:
        cap.release()
    return result


def left_patch(seq, points, live, visible, poses, sources, reference):
    p, r = poses[seq]
    world = points[:, :, :2] @ r.T + p
    shots = []
    masks = []
    keys = []
    for cam, model in CAMERAS:
        for key in range(192, seq, 12):
            po, ro = poses[key]
            uv, z = road.project(model, np.dstack(((world-po) @ ro, points[:,:,2])))
            u,v = uv.transpose(2,0,1).astype("f")
            mask = (z > .5) & (u > 3) & (u < 636) & (v > 3) & (v < 412) & ~extra_objects(cam,key,u,v)
            if (mask & ~visible).sum() < 150:
                continue
            source = sources[cam,key]
            scale_x,scale_y = source.shape[1]/640,source.shape[0]/416
            shot = cv2.remap(source, (u+.5)*scale_x-.5,(v+.5)*scale_y-.5,cv2.INTER_LINEAR)
            shots.append(shot)
            masks.append(mask)
            keys.append(key)

    valid = np.stack(masks)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nan_to_num(np.nanmedian(np.where(valid[:,:,:,None],np.stack(shots),np.nan),axis=0)).astype("f")
    best = np.full(visible.shape, np.inf)
    image = np.zeros_like(live)
    for shot,mask,key in zip(shots,masks,keys):
        difference = np.mean(abs(shot.astype("f")-median),axis=2)
        mass = cv2.boxFilter(mask.astype("f"),-1,(19,13))
        diff = cv2.boxFilter(difference.clip(0,70)*mask,-1,(19,13)) / np.maximum(.001,mass)
        # Compare adjacent recorded content as well as agreement between
        # exposures. Spurious traffic streaks should not win an entire strip.
        common = (mask & visible).astype("f")
        mismatch = np.mean(abs(shot.astype("f")-live),axis=2).clip(0,50)
        weight = cv2.GaussianBlur(common,(0,0),12)
        boundary = cv2.GaussianBlur(mismatch*common,(0,0),12) / np.maximum(.02,weight)
        cost = diff + .12*difference + .5*boundary + .08*(seq-key) + 12*(1-mass)
        use = mask & (cost < best)
        image[use] = shot[use]
        best[use] = cost[use]
    support = valid.any(axis=0)
    image,support = register_patch(image,support,live,visible)
    sky = skyline(shots,masks,keys,live,visible,seq,reference)
    if sky is not None:
        far, sel = sky
        image[sel] = far[sel]
        support |= sel
    image = balance_patch(image,support,live,visible)
    image = join_edges(image,live,support & ~visible)
    # Refine the prior seam only when a textured neighbourhood can be
    # matched to it. This prevents a sharper but unrelated parked car or
    # tree from being inserted into the middle of a road marking.
    target = cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
    moving = image.copy()
    moving[visible] = live[visible]
    source = cv2.cvtColor(moving,cv2.COLOR_BGR2GRAY)
    corr = cv2.calcOpticalFlowFarneback(target,source,None,.5,3,17,4,5,1.2,0)
    yy,xx = np.indices(target.shape,dtype="f")
    mx=xx+corr[:,:,0]; my=yy+corr[:,:,1]
    actual = cv2.remap(moving,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype("f")
    ref = reference.astype("f")
    # Local normalized cross correlation tests scene structure while
    # allowing the two cameras to use different exposures.
    gray = cv2.cvtColor(actual,cv2.COLOR_BGR2GRAY)
    targ = target.astype("f")
    smooth = lambda v:cv2.GaussianBlur(v,(0,0),2.4)
    a = gray-smooth(gray); b = targ-smooth(targ)
    cov = smooth(a*b)
    sig_a = smooth(a*a); sig_b = smooth(b*b)
    confidence = np.clip((cov/np.sqrt((sig_a+1)*(sig_b+1))-.40)/.42,0,1)
    confidence *= cv2.remap(support.astype("f"),mx,my,cv2.INTER_LINEAR)>.999
    # High frequencies from the sharper observation, only when it has
    # measurable additional texture and compatible edges.
    quality = np.clip((sig_a/(sig_b+1)-.85)/.45,0,1)
    gain = smooth(confidence*quality)[:,:,None]
    detail = (actual-smooth(actual))-(ref-smooth(ref))
    image = np.uint8(np.clip(ref+gain*np.clip(detail,-30,30),0,255))
    return image,support
