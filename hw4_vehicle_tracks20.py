"""Track the marked pickup and Budget truck in the synchronized original exposures."""
import json

import cv2
import duckdb
import numpy as np
from hw4_frame_tracking import box_points
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from extend_hw4_straight_chase import SEQUENCES
from pickup_track import BOXES, CAMERAS, MARKS, OUT, pose, project, source_mask
from pickup_contacts import fit_contacts, local_params
from render_hw4_road_pass import AX, FRONT
from validate_hw4_next20_yellow import ROOT, Reader, read_metadata


SIDE = ('left_pillar', 'left_repeater')
POSES = read_metadata()[0]
PICKUP = np.array(json.loads((OUT/'track.json').read_text())['parameters'])
# The short wheel track was fitted with these two constant camera corrections.
# They belong to the object fit, and never modify the six-view background.
OBJECT_CAM = {'front': FRONT}
for j, cam in enumerate(SIDE):
    model = CAMERAS[cam].copy()
    model[1:3] += PICKUP[8+2*j:10+2*j]
    OBJECT_CAM[cam] = model

CONTACT_DELTA = fit_contacts(PICKUP,OBJECT_CAM)

# Rear door centre and apparent width, used only to locate its distinctive blue panel.
# Coordinates are from the 640 x 416 front recording. The last door is partly offscreen.
DOOR_SEARCH = np.array([
    (372,70,200,85),(408,174,205,76),(444,320,204,57),(480,339,212,49),
    (516,336,210,44),(552,337,211,42),(588,335,210,41),(624,332,210,40),
    (660,332,207,40),(696,331,207,41),(732,330,206,45),(768,329,205,46),
    (804,308,203,50),(840,273,202,54),(876,239,198,60),(912,213,195,68),
    (948,201,192,78),(984,182,190,89),(1020,156,186,102),(1056,116,180,124),
    (1090,35,168,176)])
# Independent visual checks of the lowest visible rear tires (not used by the fit).
TIRE_ROWS = {372:269,408:258,444:248,480:247,516:243,552:242,588:241,
             624:241,660:239,696:238,732:241,768:241,804:244,840:246,
             876:246,912:251,948:257,984:263,1020:272,1056:281,1090:303}


def readers():
    path = str(ROOT/'data/camera_frames.parquet')
    rows = duckdb.connect().execute("select camera,frame_seq_no,frame_index from read_parquet(?) "
        "where clip_id='clip_00' and frame_seq_no between 372 and 1090", [path]).fetchall()
    return {cam: Reader(cam,{s:i for c,s,i in rows if c==cam}) for cam in ('front',*SIDE)}


def door_observation(im, seq):
    cx,cy,w = [np.interp(seq, DOOR_SEARCH[:,0], col) for col in DOOR_SEARCH[:,1:].T]
    # The annotated search window is wider than the displacement through the turn.
    x0,x1 = max(0,int(cx-w)),min(640,int(cx+w))
    y0,y1 = max(0,int(cy-w*.8)),min(416,int(cy+w*.8))
    b,g,r = im[y0:y1,x0:x1].astype('int16').transpose(2,0,1)
    blue = np.uint8((b>g+4)&(b>r+12)&(b<165))
    merged = cv2.morphologyEx(blue,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,labels,stats,_ = cv2.connectedComponentsWithStats(merged)
    if n==1: raise ValueError(f'No rear door at {seq}')
    label = 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    ys,xs = np.where((labels==label)&(blue>0))
    if len(xs)<.12*w*w: raise ValueError(f'Weak door observation at {seq}')
    xs,ys = xs+x0,ys+y0
    left,right = np.percentile(xs,[1,99])
    edges=[]
    for x in range(int(left+3),int(right-2)):
        column = ys[xs==x]
        if len(column)>5: edges.append((x,column.min(),column.max()))
    x,top,bottom=np.array(edges).T
    def line_fit(y):
        a,b=np.polyfit(x,y,1)
        good=np.abs(y-(a*x+b))<max(2.5,.06*w)
        return np.polyfit(x[good],y[good],1) if good.sum()>4 else (a,b)
    top,bottom=line_fit(top),line_fit(bottom)
    corners=np.array([[x,np.polyval(line,x)] for line in (bottom,top) for x in (left,right)])
    valid=np.array([xs.min()>1,True,xs.min()>1,True])
    return corners,valid


def axes(forward):
    return np.array([[forward[1],-forward[0]],forward])


def truck_tracks(observations):
    # Rear door prior in metres. Absolute scale depends on the assumed door width.
    door_width, door_top, length = 2.30,3.14,7.4
    anchors=list(TIRE_ROWS)[::2]
    forward=np.tile(AX[0],(len(SEQUENCES),1))
    rear_world=[]
    for iteration in range(3):
        rear_world=[]
        for i,(seq,(obs,valid)) in enumerate(zip(SEQUENCES,observations)):
            pos,rot=POSES[seq]
            orient=axes(forward[i]@rot)
            xy=np.array([[-door_width/2,0],[door_width/2,0]])@orient
            tire_y=np.interp(seq,anchors,[TIRE_ROWS[s] for s in anchors])
            def residual(rear):
                fitted=project(FRONT,np.column_stack((xy+rear,[door_top]*2)))[0]
                tire=project(FRONT,np.r_[rear+.65*orient[1],0])[0]
                return np.r_[(fitted[valid[2:]]-obs[2:][valid[2:]]).ravel(),
                             1.65*(tire[1]-tire_y)]
            rear=least_squares(residual,[0,25],loss='soft_l1',f_scale=1.6).x
            rear_world.append(rear@rot.T+pos)
        padded=np.pad(rear_world,((10,10),(0,0)),mode='reflect',reflect_type='odd')
        rear_world=gaussian_filter1d(padded,2.4,axis=0)[10:-10]
        velocity=gaussian_filter1d(np.gradient(rear_world,axis=0),8,axis=0)
        forward=velocity/np.maximum(.001,np.linalg.norm(velocity,axis=1,keepdims=True))
    tracks=[]
    for i,seq in enumerate(SEQUENCES):
        pos,rot=POSES[seq]
        orient=axes(forward[i]@rot)
        rear=(rear_world[i]-pos)@rot
        center=rear+.5*length*orient[1]
        pts=box_points(center,orient,2.48,length,3.20)
        tracks.append((center,orient,pts))
    return tracks


def pickup_track(seq):
    if seq>max(row[0] for row in MARKS['left_repeater']): return None
    center,orient=pose(local_params(PICKUP,CONTACT_DELTA,seq),seq)
    return center,orient,box_points(center,orient,2.04,PICKUP[6]+2.06,1.99)


def truck_mask(im, points, obs):
    uv=project(FRONT,points)[0]
    hull=cv2.convexHull(np.rint(np.vstack((uv,obs))).astype('int32'))
    seed=np.zeros(im.shape[:2],np.uint8)
    cv2.fillConvexPoly(seed,hull,1)
    roi=cv2.boundingRect(cv2.findNonZero(cv2.dilate(seed,np.ones((21,21),np.uint8))))
    x,y,w,h=roi
    labels=np.where(seed[y:y+h,x:x+w],cv2.GC_PR_FGD,cv2.GC_BGD).astype('uint8')
    door=np.rint(obs[[0,1,3,2]]-[x,y]).astype('int32')
    cv2.fillConvexPoly(labels,door,cv2.GC_FGD)
    cv2.grabCut(im[y:y+h,x:x+w],labels,None,np.zeros((1,65)),np.zeros((1,65)),2,cv2.GC_INIT_WITH_MASK)
    mask=np.zeros_like(seed)
    mask[y:y+h,x:x+w]=labels%2
    return cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
