"""Render the two observed tracks on the fixed 20-second HW4 chase view."""
import csv
import json
import subprocess
from collections import deque
from contextlib import ExitStack

import cv2
import numpy as np

import check_hw4_road_pixels as road
from pickup_contacts import FRAMES, contact_centers, contact_checks, draw_contacts, local_params
from hw4_vehicle_tracks20 import (
    BOXES, CAMERAS, CONTACT_DELTA, FRONT, MARKS, OBJECT_CAM, PICKUP, POSES, ROOT, SEQUENCES, SIDE,
    TIRE_ROWS, box_points, door_observation, pickup_track, project, readers, source_mask,
    truck_mask, truck_tracks,
)
from pickup_mesh import PickupRenderer
from refit_hw4_public import rays
from render_hw4_left_coverage import rear_projection
from render_hw4_chase_ego_left42 import FFMPEG
from render_hw4_surface_locked import EYE, VIEW, screen, screen_surface


AMBER=(48,184,255)
CYAN=(222,213,58)
EDGES=[(j+k,(j+1)%4+k) for k in (0,4) for j in range(4)]+[(j,j+4) for j in range(4)]
DEST=ROOT/'vehicle_tracks20_contact'


def writer(path,size):
    return subprocess.Popen([FFMPEG,'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24',
        '-s',size,'-r','18','-i','-','-an','-c:v','libx264','-profile:v','baseline',
        '-threads','3','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags',
        '+faststart','-metadata','comment=Footage: cfahlgren1/tesla-fsd-drive-5min (CC BY 4.0). '
        'Car Concept: Eric Chadwick and Darmstadt Graphics Group GmbH (CC BY 4.0). '
        'Vehicle poses and chase render estimated.',str(path)],stdin=subprocess.PIPE)


def wire(im, points, projector, color):
    uv,z=projector(points)
    for a,b in EDGES:
        if min(z[a],z[b])<.35: continue
        start,end=np.rint(uv[[a,b]].clip(-10000,10000)).astype(int)
        cv2.line(im,start,end,color,1,cv2.LINE_AA)


def chase_projection(pts):
    return screen(pts),((pts-EYE)@VIEW.T)[:,2]


def path_on_screen(im, previous, seq, color):
    pos,rot=POSES[seq]
    xy=(np.asarray(previous)-pos)@rot
    uv,z=chase_projection(np.column_stack((xy,np.full(len(xy),.04))))
    for i in range(1,len(uv)):
        if min(z[i-1:i+1])>.6:
            p=np.rint(uv[i-1:i+1].clip(-10000,10000)).astype(int)
            cv2.line(im,*p,color,2,cv2.LINE_AA)


def display_source(img,mask,track,cam,color):
    img=img.copy()
    selected=mask.astype(bool)
    img[selected]=np.rint(.68*img[selected]+.32*np.array(color))
    if track is not None:
        wire(img,track[2],lambda xyz:project(OBJECT_CAM[cam],xyz),color)
    return img


def door_texture(front,obs):
    unit=np.float32([[0,0],[95,0],[95,95],[0,95]])
    matrix=cv2.getPerspectiveTransform(obs[[2,3,1,0]].astype('f'),unit)
    return cv2.warpPerspective(front,matrix,(96,96))


def truck_model(im,track,texture):
    center,orient,_=track
    scale=np.array([im.shape[1]/640,im.shape[0]/360])
    def output_pixels(uv):
        return (uv+.5)*scale-.5
    # A cargo body and a separate cab. The observed rear door supplies its texture.
    parts=[(center+2.65*orient[1],2.28,1.98,.40,2.66,(129,132,129)),
           (center-.85*orient[1],2.48,5.7,.68,3.2,(173,174,167)),
           (center,1.95,6.9,.31,.69,(63,66,65))]
    faces=[]
    for center1,width,length,bottom,top,color in parts:
        pts=box_points(center1,orient,width,length,top-bottom)
        pts[:,2]+=bottom
        uv,z=chase_projection(pts)
        for idx,shade in [([0,1,5,4],.75),([1,2,6,5],.82),([2,3,7,6],.78),
                          ([3,0,4,7],.90),([4,5,6,7],1.06)]:
            faces.append((np.mean(z[idx]),uv[idx],np.clip(np.array(color)*shade,0,255)))
    # Wheel sidewalls and rims share the box pose and touch the estimated road plane.
    angles=np.linspace(0,2*np.pi,25)
    for lateral in [-1.12,1.12]:
        for axle in [-2.42,2.60]:
            for radius,offset,shade in [(.43,0,(39,42,41)),(.22,.012,(115,119,117))]:
                local=np.column_stack((np.full(len(angles),lateral+np.sign(lateral)*offset),
                                       axle+radius*np.cos(angles)))
                pts=np.column_stack((center+local@orient,.43+radius*np.sin(angles)))
                uv,z=chase_projection(pts)
                faces.append((z.mean()-.015*offset,uv,np.array(shade)))
    for _,uv,col in sorted(faces,key=lambda face:-face[0]):
        cv2.fillConvexPoly(im,np.rint(output_pixels(uv)*16).astype('int32'),col.tolist(),cv2.LINE_AA,shift=4)
    rear=center-3.7*orient[1]
    xy=np.array([[-1.15,0],[1.15,0],[1.15,0],[-1.15,0]])@orient+rear
    dest=output_pixels(screen(np.column_stack((xy,[3.14,3.14,.91,.91])))).astype('f')
    matrix=cv2.getPerspectiveTransform(np.float32([[0,0],[95,0],[95,95],[0,95]]),dest)
    warped=cv2.warpPerspective(texture,matrix,(im.shape[1],im.shape[0]),borderMode=cv2.BORDER_REPLICATE)
    mask=np.zeros(im.shape[:2],'uint8')
    cv2.fillConvexPoly(mask,np.rint(dest).astype('int32'),255)
    im[mask>0]=warped[mask>0]


def tint_label(im,title,x,y,color=(225,231,230),scale=.55):
    cv2.putText(im,title,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def handoff(seq):
    if seq in FRAMES:
        return contact_centers(seq,local_params(PICKUP,CONTACT_DELTA,seq),OBJECT_CAM)
    # Independently back-project the observed near-side wheel hubs in each camera.
    track=pickup_track(seq)
    if track is None: return {}
    out={}
    for cam in SIDE:
        records=np.array(MARKS[cam])
        centers=[]
        for axle,col in ((1,1),(-1,3)):
            mark=records[records[:,col]>0]
            if not mark[0,0]<=seq<=mark[-1,0]: continue
            uv=(np.array([np.interp(seq,mark[:,0],mark[:,k]) for k in (col,col+1)])+.5)/.5625-.5
            model=OBJECT_CAM[cam]
            ray=rays(model,uv)
            if ray[2]>=-.001: continue
            xyz=model[6:8]+ray[:2]*(PICKUP[7]-model[4])/ray[2]
            centers.append(xyz-np.array([-PICKUP[5]/2,axle*PICKUP[6]/2])@track[1])
        if centers: out[cam]=np.mean(centers,axis=0)
    return out


class RoadPlate:
    """Replace only affected pixels using unmasked current or earlier observations."""
    def __init__(self):
        self.points,self.ground=screen_surface()
        self.models={'front':FRONT,'left_pillar':np.array(json.loads(
            (ROOT/'road_pass/side_road_projection.json').read_text())['left_pillar']['model']),
            'left_repeater':CAMERAS['left_repeater']}
        self.maps={}
        self.cover=np.zeros(self.ground.shape,bool)
        yf,rf=[json.loads((road.DST/name).read_text()) for name in
               ('left_yellow_alignment.json','right_repeater_alignment.json')]
        for cam in ('front',*SIDE,'right_pillar','right_repeater','back'):
            if cam in ('left_repeater','right_repeater','back'):
                uv,z=rear_projection(cam,self.points,462 if cam=='right_repeater' else 550,yf,rf)
            else:
                uv,z=project(self.models[cam] if cam in self.models else road.RIGHT_PRIOR,self.points)
            u,v=uv.transpose(2,0,1)
            valid=(z>.1)&(u>=0)&(u<=639)&(v>=0)&(v<=415)
            self.cover|=valid
            if cam in self.models: self.maps[cam]=(uv.astype('f'),valid)
        self.keys=deque()
        # Preserve the rendered ego vehicle when recovering background pixels.
        hull=screen(box_points(np.array([-.42,0]),np.eye(2),2.02,4.8,1.62))
        self.ego=np.zeros(self.ground.shape,np.uint8)
        cv2.fillConvexPoly(self.ego,cv2.convexHull(hull.astype('int32')),1)

    def recover(self,frame,seq,images,masks):
        pos,rot=POSES[seq]
        affected=np.zeros(self.ground.shape,bool)
        for cam,mask in masks.items():
            uv,valid=self.maps[cam]
            affected|=valid&(cv2.remap(mask,uv,None,cv2.INTER_NEAREST)>0)
        affected=cv2.dilate(affected.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
        # Test the same world points in recent masked exposures in camera gaps.
        yy,xx=np.where(~self.cover & (self.ego==0))
        if len(xx):
            world=self.points[yy,xx,:2]@rot.T+pos
            for key,_,_,projected in self.keys:
                p,r=POSES[key]
                uv=screen(np.column_stack(((world-p)@r,self.points[yy,xx,2])))
                px=np.rint(uv).astype(int)
                ok=(px[:,0]>=0)&(px[:,0]<640)&(px[:,1]>=0)&(px[:,1]<360)
                affected[yy[ok],xx[ok]]|=projected[px[ok,1],px[ok,0]]
        current=np.zeros_like(affected)
        for cam,mask in masks.items():
            uv,valid=self.maps[cam]
            current|=valid&(cv2.remap(mask,uv,None,cv2.INTER_NEAREST)>0)
        yy,xx=np.where(affected & (self.ego==0))
        world=self.points[yy,xx,:2]@rot.T+pos
        z=self.points[yy,xx,2]
        remain=np.ones(len(xx),bool)
        for key,photos,matte,_ in [(seq,images,masks,None),*reversed(self.keys)]:
            ids=np.flatnonzero(remain)
            if not len(ids): break
            p,r=POSES[key]
            local=np.column_stack(((world[ids]-p)@r,z[ids]))
            for cam,photo in photos.items():
                if key==seq:
                    grid,valid=self.maps[cam]
                    uv=grid[yy[ids],xx[ids]]
                    ok=valid[yy[ids],xx[ids]].copy()
                else:
                    uv,depth=project(self.models[cam],local)
                    ok=depth>1
                px=np.rint(uv).astype(int)
                u,v=np.clip(px[:,0],0,639),np.clip(px[:,1],0,415)
                ok&=(px[:,0]>3)&(px[:,0]<636)&(px[:,1]>4)&(px[:,1]<400)
                ok&=(matte[cam][v,u]==0)&remain[ids]
                if cam=='left_repeater': ok&=(u>50)&(u<620)
                take=ids[ok]
                frame[yy[take],xx[take]]=photo[v[ok],u[ok]]
                remain[take]=False
        frame[yy[remain],xx[remain]]=(67,71,72)
        if (seq-372)%12==0:
            self.keys.append((seq,images.copy(),masks.copy(),current))
            if len(self.keys)>16: self.keys.popleft()
        return len(xx),int(remain.sum())


def review_frame(chase,front,sides,seq,truck,pick,distances,observed,gap):
    panel=np.full((592,1280,3),(28,31,33),np.uint8)
    tint_label(panel,'FRONT   /   BUDGET',12,24,AMBER)
    panel[34:346,:480]=cv2.resize(front,(480,312),interpolation=cv2.INTER_AREA)
    for i,(cam,im) in enumerate(zip(SIDE,sides)):
        tint_label(panel,cam.upper().replace('_',' '),i*240+10,371,CYAN,.50)
        panel[382:538,i*240:(i+1)*240]=cv2.resize(im,(240,156),interpolation=cv2.INTER_AREA)
    tint_label(panel,'CHASE   /   OBJECT POSES',494,24)
    panel[34:484,480:]=cv2.resize(chase,(800,450))
    elapsed=(seq-372)/36
    tint_label(panel,f'{elapsed:05.2f} s   |   HW4  {seq}   |   18 fps',12,568)
    tint_label(panel,'Rear gap (m)',498,511,AMBER,.5)
    vals=np.asarray(distances)
    plot=np.column_stack((np.linspace(510,510+(len(vals)-1)*1.38,len(vals)),578-vals*1.20))
    if len(vals)>1: cv2.polylines(panel,[plot.astype('int32')],False,AMBER,2,cv2.LINE_AA)
    for t in [0,5,10,15,20]:
        x=int(510+t*18*1.38)
        cv2.line(panel,(x,580),(x,583),(150,150,150))
    tint_label(panel,f'{distances[-1]:.1f} m',1025,519,AMBER,.75)
    if gap is not None: label=f'Pickup split: {gap:.2f} m'
    elif pick is not None: label='Pickup: wheel track'
    elif observed: label='Pickup: 2D only'
    else: label='Pickup: track ended'
    tint_label(panel,label,1025,555,CYAN,.50)
    return panel


def metric_inset(panel,seq,tracks,paths,centers):
    """Keep the pickup visible on the metric plot even behind the chase camera."""
    inset=panel[42:245,1137:1272]
    inset[:]=np.rint(inset*.15+[22,25,26])
    anchor=np.array([67.,151.])
    def pixel(local):
        return np.rint(anchor+np.asarray(local)*[3.1,-2.43]).astype('int32')
    for y in range(-10,51,10):
        v=pixel([0,y])[1]
        cv2.line(inset,(18,v),(130,v),(64,70,70))
        tint_label(inset,str(y),2,v+3,(160,167,166),.28)
    tint_label(inset,'EGO FRAME  /  m',8,15,(212,216,214),.36)
    pos,rot=POSES[seq]
    def body(center,orient,width,length,color):
        polygon=box_points(center,orient,width,length,0)[:4,:2]
        cv2.fillConvexPoly(inset,pixel(polygon),color,cv2.LINE_AA)
        cv2.line(inset,pixel(center),pixel(center+orient[1]*length*.5),(244,247,244),1,cv2.LINE_AA)
    body(np.array([-.42,0]),np.eye(2),1.92,4.7,(169,174,174))
    for name,(center,orient),color in tracks:
        paths[name].append(center@rot.T+pos)
        local=(np.asarray(paths[name])-pos)@rot
        if len(local)>1: cv2.polylines(inset,[pixel(local)],False,color,1,cv2.LINE_AA)
        w,l=(2.48,7.4) if name=='budget' else (2.04,PICKUP[6]+2.06)
        body(center,orient,w,l,color)
    for cam,xy in centers.items():
        cv2.drawMarker(inset,pixel(xy),(255,255,255),cv2.MARKER_CROSS if cam==SIDE[0]
                       else cv2.MARKER_TILTED_CROSS,5,1)


def run():
    cv2.setNumThreads(2)
    cv2.setRNGSeed(17)
    DEST.mkdir(exist_ok=True)
    streams=readers()
    try:
        observations=[door_observation(streams['front'].read(seq),seq) for seq in SEQUENCES]
        tracks=truck_tracks(observations)
        mesh=PickupRenderer(PICKUP)
        plate=RoadPlate()
        base=cv2.VideoCapture(str(ROOT/'hw4_chase_ego_wheel_fixed_20s.mp4'))
        trail={'budget':deque(maxlen=36),'pickup':deque(maxlen=36)}
        plan_trail={name:deque(maxlen=24) for name in trail}
        distances=[]; rows=[]; gaps=[]; tire_error=[]
        outputs=[DEST/'hw4_chase_vehicles_20s.mp4',DEST/'hw4_vehicle_review_20s.mp4']
        temp=[p.with_suffix('.partial.mp4') for p in outputs]
        with ExitStack() as stack:
            stack.callback(base.release)
            encoders=[stack.enter_context(writer(p,size)) for p,size in zip(temp,['640x360','1280x592'])]
            for enc in encoders: stack.callback(enc.stdin.close)
            for j,(seq,truck,(obs,valid)) in enumerate(zip(SEQUENCES,tracks,observations)):
                ok,chase=base.read()
                if not ok: raise EOFError(seq)
                images={c:r.read(seq) for c,r in streams.items()}
                if j==0: texture=door_texture(images['front'],obs)
                masks={'front':truck_mask(images['front'],truck[2],obs)}
                for cam in SIDE:
                    masks[cam]=(source_mask(cam,int(seq)) if seq<=BOXES[cam][-1][0]
                                else np.zeros((416,640),np.uint8))
                exclusion={c:cv2.dilate(m,np.ones((9,9),np.uint8)) for c,m in masks.items()}
                replaced,unknown=plate.recover(chase,seq,images,exclusion)
                pick=pickup_track(seq)
                truck_model(chase,truck,texture)
                if pick is not None:
                    rgba=mesh.draw(np.r_[pick[0],0],pick[1],EYE,VIEW,int(seq))
                    rgba=cv2.resize(rgba,(640,360),interpolation=cv2.INTER_AREA)
                    chase=np.clip(chase*(1-rgba[:,:,3:]/255.)+rgba[:,:,2::-1],0,255).astype('uint8')
                encoders[0].stdin.write(chase.tobytes())
                heights=handoff(seq)
                gap=np.linalg.norm(heights[SIDE[0]]-heights[SIDE[1]]) if len(heights)==2 else None
                if gap is not None: gaps.append(float(gap))
                pos,rot=POSES[seq]
                for name,track,color in [('budget',truck,AMBER),('pickup',pick,CYAN)]:
                    if track is None: continue
                    center,orient,pts=track
                    trail[name].append(center@rot.T+pos)
                    path_on_screen(chase,trail[name],seq,color)
                    wire(chase,pts,chase_projection,color)
                    yaw=np.rad2deg(np.arctan2(*orient[1]))
                    rows.append([int(seq),round((seq-372)/36,4),name,*center.round(4),round(yaw,3),
                                 round(gap,4) if name=='pickup' and gap is not None else '',
                                 replaced,unknown])
                # Signed longitudinal gap from the ego nose to the rear-face centre.
                rear=truck[0]-3.7*truck[1][1]
                distances.append(float(rear[1]-2.35))
                if seq in list(TIRE_ROWS)[1::2]:
                    tire=project(FRONT,np.r_[rear+.65*truck[1][1],0])[0]
                    tire_error.append(float(abs(tire[1]-TIRE_ROWS[seq])))
                front=display_source(images['front'],masks['front'],truck,'front',AMBER)
                sides=[]
                for cam in SIDE:
                    track=pick if masks[cam].any() else None
                    img=display_source(images[cam],masks[cam],track,cam,CYAN)
                    if seq in FRAMES:
                        draw_contacts(img,cam,seq,local_params(PICKUP,CONTACT_DELTA,seq),OBJECT_CAM[cam])
                        sides.append(img)
                        continue
                    for row in MARKS[cam]:
                        if row[0]==seq:
                            for x,y in (row[1:3],row[3:]):
                                if x: cv2.drawMarker(img,(round(x/.5625),round(y/.5625)),
                                    (255,255,255),cv2.MARKER_CROSS,11,1)
                    sides.append(img)
                panel=review_frame(chase,front,sides,seq,truck,pick,distances,
                                   any(masks[c].any() for c in SIDE),gap)
                diagram=[(name,track[:2],col) for name,track,col in
                         [('budget',truck,AMBER),('pickup',pick,CYAN)] if track is not None]
                metric_inset(panel,seq,diagram,plan_trail,heights)
                encoders[1].stdin.write(panel.tobytes())
                if seq==414: cv2.imwrite(str(DEST/'pickup_handoff.jpg'),panel)
                if j%90==0: print('render frame',j,flush=True)
            if base.grab(): raise ValueError('Unexpected extra chase frames')
        if any(enc.returncode for enc in encoders): raise RuntimeError('Encoding failed')
        for p,out in zip(temp,outputs): p.replace(out)
        with (DEST/'tracks.csv').open('w',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(['seq','time_s','vehicle','rig_right_m','rig_forward_m','yaw_right_deg',
                'independent_camera_center_gap_m','repair_pixels','unknown_pixels'])
            wr.writerows(rows)
        stats=dict(truck_frames=len(tracks),pickup_pose_frames=sum(r[2]=='pickup' for r in rows),
            wheel_overlap_frames=len(gaps),wheel_overlap_median_m=float(np.median(gaps)),
            wheel_overlap_max_m=max(gaps),held_out_tire_frames=len(tire_error),
            held_out_tire_vertical_median_px=float(np.median(tire_error)),
            held_out_tire_vertical_max_px=max(tire_error),
            truck_gap_min_m=min(distances),truck_gap_max_m=max(distances),
            truck_max_frame_gap_step_m=float(max(abs(np.diff(distances)))))
        (DEST/'checks.json').write_text(json.dumps(stats,indent=2))
        (DEST/'wheel_contacts.json').write_text(json.dumps(contact_checks(PICKUP,CONTACT_DELTA,OBJECT_CAM),indent=2))
        print(stats)
    finally:
        for r in streams.values(): r.cap.release()


if __name__=='__main__': run()
