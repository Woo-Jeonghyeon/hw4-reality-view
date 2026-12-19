"""Resolve ambiguous lower contours using only the current monochrome image.

A mask may cover part of a second vehicle. Require both local tyre/road
contrast and a plausible axle pair. Low-contrast or cropped samples cannot
supply independent image evidence. All image coordinates use the 640 x 416
detector input, never pixels of the elevated viewer.
"""
from itertools import combinations

import cv2
import numpy as np


def arc_centers(peaks, polygon, box):
    """Estimate each contact from several cuts through the lower arc."""
    l, t, r, b = map(int, box)
    h, w = b-t, r-l
    mask = np.zeros((h,w), np.uint8)
    cv2.fillPoly(mask, [(np.asarray(polygon)-[l,t]).astype(np.int32)], 1)
    bottom = h-1-np.argmax(mask[::-1], axis=0)
    bottom[~mask.any(axis=0)] = 0
    centers = np.array(peaks, float)
    for j,(x,y) in enumerate(peaks):
        q = round(x-l)
        if not 0 <= q < w:
            continue
        mids = []
        for fraction in (.025,.045,.075,.11,.145):
            good = bottom >= y-t-max(1.,fraction*h)
            if not good[q]:
                continue
            lo = hi = q
            while lo and good[lo-1]:
                lo -= 1
            while hi+1 < w and good[hi+1]:
                hi += 1
            if lo and hi < w-1 and .12*h < hi-lo < .68*h:
                mids.append(l+.5*(lo+hi))
        if len(mids) >= 2:
            centers[j,0] = np.median(mids)
    return centers


def response(gray, x, y, radius):
    """Score a dark contact, road below, sidewalls, and brighter hub.

    Compare two radius hypotheses. Limit the search to one wheel around the
    contour candidate and exclude any test with truncated support.
    """
    u, v = round(x), round(y)
    left, top = max(0,u-3*radius), max(0,v-3*radius)
    right, base = min(gray.shape[1],u+3*radius+1), min(gray.shape[0],v+radius+1)
    crop = gray[top:base,left:right].astype(np.float32)
    if min(crop.shape) < radius:
        return x,y,0.
    patch = cv2.GaussianBlur(crop, (3,3), .9)
    xx, yy = np.arange(left,right)[None,:], np.arange(top,base)[:,None]
    prior = ((xx-x)/radius)**2+3.*((yy-y)/radius)**2
    best = (0., x, y)
    for factor in (.85,1.12):
        d = round(radius*factor)
        def mean(dx,dy,w,h):
            size = max(1,round(w*d)),max(1,round(h*d))
            plane = cv2.boxFilter(patch, -1, size)
            return np.roll(plane, (-round(dy*d),-round(dx*d)), axis=(0,1))
        contact = mean(0,-.29,1.,.45)
        road = mean(0,.27,1.05,.43)
        inner = mean(-.78,-.89,.3,.7)
        outer = mean(.78,-.89,.3,.7)
        hub = mean(0,-1.,.75,.7)
        top_arc = mean(0,-1.7,.85,.35)
        flank = np.minimum(mean(-1.36,-.48,.65,.48), mean(1.36,-.48,.65,.48))
        shade = .45*(road-contact)+.25*(flank-contact)
        ring = .45*(hub-(inner+outer+contact+top_arc)*.25)-.12*abs(inner-outer)
        score = shade+ring-8.*prior
        # None of the shifted box samples may wrap around the patch.
        valid = ((abs(xx-x) <= 1.3*radius) & (abs(yy-y) < .6*radius)
                 & (yy > top+2*d) & (yy < base-.5*d)
                 & (xx >= left+1.75*d) & (xx < right-1.75*d))
        score[~valid] = -1.
        i,j = np.unravel_index(score.argmax(),score.shape)
        best = max(best, (float(score[i,j]), left+j, top+i))
    value,u,v = best
    return u,v,value


def resolve(gray, peaks, polygon, box, predicted):
    """Return an optional midpoint, score and paired evidence strength."""
    if gray is None or len(peaks) < 3:
        return None
    l,t,r,b = box
    w,h = r-l,b-t
    radius = round(np.clip(.195*h,6,30))
    starts = arc_centers(peaks,polygon,box)
    candidates = np.array([response(gray,x,y,radius) for x,y in starts])
    strength = np.clip((candidates[:,2]-18.)/15.,0.,1.)
    corrected = peaks+.95*strength[:,None]*(candidates[:,:2]-peaks)*[1.,.4]
    expected = abs(predicted[0,0]-predicted[1,0])
    center = predicted[:,0].mean()
    best, selected = .33, None
    for i,j in combinations(range(len(peaks)),2):
        a,d = corrected[i], corrected[j]
        span = (d[0]-a[0])/w
        if not (.32 < span < .83 and abs(d[1]-a[1]) < .2*h and min(a[1],d[1]) > b-.2*h):
            continue
        pair = min(strength[i],strength[j])
        if pair < .55:
            continue
        middle = .5*(a+d)
        start = .5*(peaks[i,0]+peaks[j,0])
        cost = .8*abs(start-center)/w+.22*abs(span-.60)+1.1*max(0,b-middle[1])/h
        cost += .12*(1.-pair)+.22*abs(span-expected/w)
        if cost < best:
            best, selected = cost, (cost,middle,pair)
    return selected
