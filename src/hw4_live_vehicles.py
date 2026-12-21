"""Local viewer backend. Pull one synchronized exposure at a time, in acquisition order."""
import argparse
import json
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".gs_directml"))
import onnxruntime as ort
from gs_drive_inputs import HW, cv2, np
from hw4_traffic_masks import VEHICLE_MODEL, camera_readers, detect
from hw4_frame_tracking import ImageTracker, fitted_center, rotations, box_points, project
from hw4_vehicle_appearance import Appearance, PRIOR, TEMPLATES, choose_truck_shape, observed_surface
from refit_hw4_public import ground
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

VIEW = HW / "gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view"
from hw4_fixed_calibration import RIG_PATH
from hw4_vehicle_motion import VehicleFilter, local_pose
from hw4_ego_dynamics import DynamicsFilter, EgoClock, relative_output
CALIBRATION = RIG_PATH
MODELS = {c:np.array(m) for c,m in json.loads(CALIBRATION.read_text())["models"].items()}
# Width, length and height priors, indexed by COCO class. Brand and specific
# vehicle appearance are unknown in this mode.
DIMS = {2:(1.85,4.6,1.55),3:(.8,2.2,1.4),5:(2.5,10.,3.2),7:(2.4,6.8,3.0)}

# Fixed lane frame from render_hw4_road_pass.setup(), in this recording's
# map coordinates. The archived OnlineVehicles uses lateral < 1 m to
# distinguish the two directions of travel at acquisition.
ROAD_FORWARD = np.array([-.96942683, .24538057])
ROAD_RIGHT = np.array([.24538057, .96942683])


class DisplayPose:
    def __init__(self, xy, seq, *, axial=False, road_pose=None):
        if road_pose is None:
            forward = ROAD_FORWARD * (-1 if xy @ ROAD_RIGHT < 1 else 1)
        else:
            # New road, no map. Use the current tangent at acquisition, never
            # a heading inferred from later frames or the previous drive. The
            # half-lane prior assumes right-hand traffic and only seeds the
            # ambiguous front/rear sign. Lamps and track motion can override it.
            origin, yaw = road_pose
            right, forward = rotations([yaw])[0].T
            if (xy - origin) @ right < -1.9:
                forward = -forward
        self.heading = np.arctan2(*forward)
        self.xy = None
        self.velocity = np.zeros(2)
        self.last = seq
        self.history = []
        self.turn_sign = 0
        self.turn_start = seq
        self.last_joint = None
        self.axial = axial

    def joint_center(self, seq, bundle, center, orient, dims, origin, rot):
        """Fit one road contact footprint to the visible edges of simultaneous boxes."""
        corners=box_points(np.zeros(2),orient,*dims)
        xy=(center-origin)@rot
        pred=(self.xy+self.velocity*((seq-self.last)/36)-origin)@rot if self.xy is not None else xy.copy()
        for _ in range(4):
            jacobians=[]
            residuals=[]
            for obs in bundle:
                model=MODELS[obs["key"][0]]
                box=np.asarray(obs["det"]["box"])
                l,t,r,b=box
                visible=np.array([l>2,t>2,r<637,b<413])
                if not visible.any():continue
                points=corners+np.r_[xy,0.]
                uv,z=project(model,points[None,:,:]+np.array([[0,0,0],[.05,0,0],[0,.05,0]])[:,None,:])
                if np.min(z)<.3:continue
                edges=np.column_stack((uv.min(axis=1),uv.max(axis=1)))[:,visible]
                err=(box[visible]-edges[0])
                # Large masks have more model-to-silhouette bias in pixels.
                sigma=(2.5+.045*np.array([r-l,b-t,r-l,b-t]))[visible]
                weight=np.sqrt(obs["weight"]/np.maximum(1.,abs(err)/sigma))/sigma
                jacobians.append((edges[1:]-edges[0]).T*weight[:,None]/.05)
                residuals.append(err*weight)
            if len(jacobians)<2:return center
            jacobians.append(np.eye(2)/.6)
            residuals.append((pred-xy)/.6)
            delta=np.linalg.lstsq(np.vstack(jacobians),np.concatenate(residuals),rcond=None)[0]
            xy+=delta/max(1.,np.linalg.norm(delta))
            if np.linalg.norm(delta)<.01:break
        return xy@rot.T+origin

    def align_tires(self, center, orient, dims, bundle):
        """Use the observed lower silhouette near the two visible-side axles."""
        width,length,_=dims
        rows=[]
        offsets=[]
        for obs in bundle:
            l,t,r,b=obs["det"]["box"]
            if r-l<50 or b-t<25 or b>=413:continue
            model=MODELS[obs["key"][0]]
            toward_camera=(model[6:8]-center)@orient.T
            if abs(toward_camera[0])<.55*abs(toward_camera[1]):continue
            side=np.sign(toward_camera[0])*.44*width
            feet=center+np.array([[side,-.31*length],[side,.31*length]])@orient
            xyz=np.column_stack((feet,[0.,0.]))
            uv,z=project(model,xyz)
            if z.min()<1:continue
            poly=np.asarray(obs["det"]["poly"])-[l,t]
            mask=np.zeros((b-t,r-l),np.uint8)
            cv2.fillPoly(mask,[poly.astype(np.int32)],1)
            bottom=(b-t-1)-np.argmax(mask[::-1],axis=0)
            bottom[~mask.any(axis=0)]=0
            # Tires form rounded downward lobes in the side silhouette. Ignore
            # lobes cut by the frame and require prominence over the rocker panel.
            peaks,_=find_peaks(bottom,prominence=max(3,.035*(b-t)),distance=max(3,int(.08*(r-l))))
            peaks=peaks[(peaks>4)&(peaks<r-l-5)&(bottom[peaks]>.56*(b-t))]
            if not len(peaks):continue
            targets=np.column_stack((peaks+l,bottom[peaks]+t))
            distance=np.linalg.norm((uv[:,None]-targets)/[max(18,.28*(r-l)),max(12,.30*(b-t))],axis=2)
            offset_uv,_=project(model,xyz[None,:,:]+np.array([[.03,0,0],[0,.03,0]])[:,None,:])
            for axle,peak in zip(*linear_sum_assignment(distance)):
                if distance[axle,peak]>1:continue
                rows.extend(((offset_uv[:,axle]-uv[axle])/.03).T)
                offsets.extend(targets[peak]-uv[axle])
        if not rows:return center
        jac=np.asarray(rows)
        step=np.linalg.solve(jac.T@jac+np.eye(2)*18**2,jac.T@offsets)
        return center+step/max(1.,np.linalg.norm(step)/1.25)

    def from_masks(self, seq, bundle, origin, rot, yaw, dims, fallback, joint=True, lenses=None):
        orient=rotations([self.heading-yaw])[0].T
        centers=[]
        weights=[]
        full_mask=False
        for obs in bundle:
            cam = obs["key"][0]
            box = np.array(obs["det"]["box"])
            center = (lenses[cam].fit(box, orient, dims) if lenses else
                      fitted_center(MODELS[cam], box, orient, dims))
            if center is not None:
                centers.append(center@rot.T+origin)
                weights.append(obs["weight"])
                full_mask |= not obs["clipped"]
        measured=np.average(centers,weights=weights,axis=0) if centers else fallback
        consistent=len(centers)<2 or np.max(np.linalg.norm(centers-measured,axis=1))<=1.25
        if joint and len(centers)>=2:
            measured=self.joint_center(seq,bundle,measured,orient,dims,origin,rot)
            self.last_joint=seq
        if joint:
            measured=self.align_tires((measured-origin)@rot,orient,dims,bundle)@rot.T+origin
        self.update(seq,measured,full_mask and consistent,joint)
        return self.xy, self.heading

    def update(self, seq, measured, reliable, use_contacts=True):
        dt = (seq - self.last) / 36
        self.last = seq
        if self.xy is None:
            self.xy = measured.copy()
        elif dt > 0:
            predicted = self.xy + dt*self.velocity
            error = measured - predicted
            # Use the historical prediction/correction rule. A full mask
            # supports faster acquisition than a clipped camera handoff.
            limit = 4.5 if reliable else 1.6
            error *= min(1., limit/max(1e-6, np.linalg.norm(error)))
            gain = 1-np.exp(-dt*(14 if reliable else 8))
            position_step=gain*error
            velocity_step=.42*gain**2*error/dt
            handoff=self.last_joint is not None and seq-self.last_joint<=18
            if handoff or (use_contacts and self.turn_sign==0):
                # A handoff often shifts the apparent box sideways. Retain
                # forward motion while lateral observations establish a turn.
                side=np.array([np.cos(self.heading),-np.sin(self.heading)])
                perpendicular=side@error
                cross_gain=1-np.exp(-dt*(6 if reliable else 3))
                position_step+=(cross_gain-gain)*perpendicular*side
                velocity_step+=.42*(cross_gain**2-gain**2)*perpendicular*side/dt
                velocity_step*=min(1.,8*dt/max(1e-6,np.linalg.norm(velocity_step)))
            self.xy=predicted+position_step
            self.velocity+=velocity_step
        self.history = [s for s in self.history if seq-s[0] <= 29]
        if reliable:
            self.history.append((seq, measured.copy()))
        if reliable and len(self.history) >= 6 and seq-self.history[0][0] >= 18:
            # Compare two short groups rather than differentiating consecutive
            # boxes. Only sustained, well-resolved lateral motion permits a turn.
            third = max(2, len(self.history)//3)
            points = np.array([p for _, p in self.history])
            travel = np.median(points[-third:],axis=0)-np.median(points[:third],axis=0)
            delta = np.arctan2(*travel)-self.heading
            delta = np.arctan2(np.sin(delta),np.cos(delta))
            if self.axial:
                # Box travel alone cannot tell the two ends apart. Never
                # turn a brief depth reversal into a physical U-turn.
                delta = .5*np.arctan2(np.sin(2*delta),np.cos(2*delta))
                if abs(delta)>.48 or np.linalg.norm(travel)<2.6:
                    self.turn_sign = 0
                    return
            if np.linalg.norm(travel)>1.25 and abs(delta)>np.deg2rad(12):
                sign = np.sign(delta)
                if sign != self.turn_sign:
                    self.turn_sign, self.turn_start = sign, seq
                elif seq-self.turn_start >= 7:
                    step=delta*(1-np.exp(-2*dt)) if use_contacts else delta
                    # A road vehicle moving quickly cannot sustain the same
                    # yaw rate as a slow turn without much higher lateral acceleration.
                    rate=min(1.4,5/max(1.,np.linalg.norm(self.velocity))) if use_contacts else 1.4
                    self.heading += np.clip(step,-rate*dt,rate*dt)
                return
        self.turn_sign = 0


def frame_detections(net,reader,seq,image=None):
    if image is None:image=reader.read(seq)
    return paint_detections(detect(net,image),image)


def paint_detections(items,image):
    """Attach the same measured BGR sample to live and cached masks."""
    for item in items:
        l,t,r,b=item["box"]
        mask=np.zeros((b-t,r-l),np.uint8)
        cv2.fillPoly(mask,[np.array(item["poly"],np.int32)-[l,t]],1)
        roi=image[t:b,l:r]
        y0,y1=int(.35*(b-t)),max(1,int(.78*(b-t)))
        pixels=roi[y0:y1:3,::3][mask[y0:y1:3,::3]>0]
        item["paint"]=np.rint(np.median(pixels,axis=0)).astype(int).tolist() if len(pixels) else None
    return items


class Replay:
    def __init__(self, net, *, stable_pose=True, joint_centers=False, motion=False, dynamics=False,
                 link_views=False, local_road_axis=False, recording=None):
        self.local_road_axis = local_road_axis
        self.net = net
        self.stable_pose = stable_pose
        self.joint_centers = joint_centers
        self.dynamics = dynamics
        self.motion = motion or dynamics
        self.clock = None
        if recording is None:
            timeline = json.loads((VIEW / "playback_30.js").read_text().split("=",1)[1].strip().rstrip(";"))
            self.frames = timeline["sourceSeq"]
            self.ego = timeline["poses"]
            self.streams = camera_readers()
        else:
            # A validation drive has its own six camera clocks. The caller
            # supplies a causal pose before stepping each exposure.
            if self.motion:
                raise ValueError('external recordings require a separate telemetry pass')
            self.frames, self.streams = recording
            self.ego = [None] * len(self.frames)
        self.links = None
        if link_views:
            from hw4_track_links import Links
            self.links = Links(MODELS)
        self.reset()

    def reset(self):
        self.ego_clock = EgoClock.recording(self.frames) if self.dynamics else None
        self.motion_filter = DynamicsFilter() if self.dynamics else VehicleFilter() if self.motion else None
        self.motion_bodies = {}
        if self.motion and self.clock is None:
            self.clock = json.loads((VIEW/"fixed_calibration/playback_30.js").read_text().split("=",1)[1].strip().rstrip(";"))
            if self.clock["sourceSeq"] != self.frames:
                raise ValueError("Motion exposures do not match the viewer")
        tracker = ImageTracker
        if self.links:
            from hw4_track_links import CameraTracks
            self.links.reset()
            tracker = CameraTracks
        self.trackers = {cam:tracker() for cam in self.streams}
        self.image_classes = {cam:{} for cam in self.streams}
        self.tracks = {}
        self.serial = 0
        self.index = -1
        self.packet = None

    def step(self, k, detections=None, *, images=None):
        if k == self.index and self.packet is not None:
            return self.packet
        if k != self.index+1 or not 0 <= k < len(self.frames):
            raise ValueError("Frames must arrive in sequence")
        start = perf_counter()
        seq = self.frames[k]
        ox,oy,yaw = self.ego[k][:3]
        origin = np.array([ox,oy])
        rot = rotations(np.array([yaw]))[0]
        groups = {}
        orphans = []
        self.tracks={i:t for i,t in self.tracks.items() if seq-t["seq"]<=9}
        predicted={i:t["xy"]+(seq-t["seq"])*t["velocity"]/36 for i,t in self.tracks.items()}
        owners={key:i for i,t in self.tracks.items() for key,last in t["seen"].items() if seq-last<=9}
        if images is None:
            images={cam:reader.read(seq) for cam,reader in self.streams.items()}
        elif set(images) != set(self.streams):
            raise ValueError('Incomplete exposure')
        if self.links:
            self.links.predict(self.tracks, seq, origin, rot, DIMS, TEMPLATES)
        image_tracks = {cam:[] for cam in self.streams}
        image_rows = {}
        masks = {}
        for cam,reader in self.streams.items():
            fit = self.links.lenses[cam].fit if self.links else None
            items = detections[cam] if detections is not None else frame_detections(self.net,reader,seq,images[cam])
            if detections is not None and any('paint' not in item for item in items):
                items=paint_detections([dict(item) for item in items],images[cam])
                detections[cam]=items
            masks[cam] = items
            identities = self.trackers[cam].step(seq,items)
            if self.links:
                self.links.observe_lights(cam,seq,identities,items,images[cam])
            classes = self.image_classes[cam]
            for expired in classes.keys() - self.trackers[cam].active.keys():
                del classes[expired]
            observations=[]
            for identity,item in zip(identities,items):
                key = (cam, identity)
                raw_label = item["cls"]
                previous = self.tracks.get(owners.get(key))
                label, candidate, count = classes.get(identity, (raw_label, raw_label, 0))
                count = count + 1 if candidate == raw_label else 1
                if count >= 3:
                    label = raw_label
                elif previous is not None:
                    label = previous["cls"]
                classes[identity] = (label, raw_label, count)
                row = dict(id=identity, cls=raw_label, box=item["box"],
                           score=item["score"], track_id=None)
                image_tracks[cam].append(row)
                image_rows[key] = row
                bb = np.array(item["box"])
                if bb[3]>=413 or bb[2]-bb[0]<12 or bb[3]-bb[1]<10:
                    continue
                poly = np.asarray(item["poly"])
                bottom = poly[:,1].max()
                contact_x = np.median(poly[poly[:,1]>=bottom-3,0])
                contact_pixels = np.array([[contact_x, bottom+d] for d in (-2, 0, 2)])
                feet = ground(MODELS[cam], contact_pixels)
                # A two-pixel contact error near the horizon can move the
                # fitted vehicle by many metres. Keep its image track there.
                if not np.isfinite(feet).all():
                    continue
                span = np.linalg.norm(feet[[0,2]] - feet[1], axis=1).max()
                if span > .18 * np.linalg.norm(feet[1] - MODELS[cam][6:8]):
                    continue
                theta=previous["yaw"]-yaw if previous else 0.
                if self.links and previous and "display" in previous:
                    theta=previous["display"].heading-yaw
                axes = rotations(np.array([theta]))[0].T
                center = fit(bb,axes,DIMS[label]) if fit else fitted_center(MODELS[cam],bb,axes,DIMS[label])
                # A noisy velocity estimate rotates the box most strongly when
                # only half its silhouette is visible. Keep a rig-axis hypothesis.
                if previous is not None:
                    anchor=(predicted[owners[key]]-origin)@rot
                    straight=(fit(bb,np.eye(2),DIMS[label]) if fit else
                              fitted_center(MODELS[cam],bb,np.eye(2),DIMS[label]))
                    if straight is not None and (center is None or
                            np.linalg.norm(straight-anchor)+.4<np.linalg.norm(center-anchor)):
                        center=straight
                if center is None:
                    # The contact is on the visible side of the vehicle, so a
                    # contact-only camera does not determine a 3D box centre.
                    continue
                clipped=bb[0]<3 or bb[2]>637
                observations.append(dict(center=center@rot.T+origin,label=label,key=key,
                    weight=item["score"]*(.55 if clipped else 1.),paint=item["paint"],clipped=clipped,det=item))
            # Independent assignments let two cameras support the same world
            # track at the same timestamp, but never two masks from one camera.
            if self.links:
                matches, used = self.links.assign(cam, self.tracks, predicted, owners, seq,
                                                  observations, identities)
                for tid, j in matches:
                    groups.setdefault(tid, []).append(observations[j])
                    used.add(j)
                orphans.extend(o for j,o in enumerate(observations) if j not in used)
                continue
            ids=list(predicted)
            cost=np.full((len(ids),len(observations)),1e4)
            for i,tid in enumerate(ids):
                tr=self.tracks[tid]
                dt=(seq-tr["seq"])/36
                for j,o in enumerate(observations):
                    linked=owners.get(o["key"])==tid
                    dist=np.linalg.norm(predicted[tid]-o["center"])
                    gate=3.+min(2.,10*dt)+1.5*o["clipped"]+2.*linked
                    if dist>gate:continue
                    color=0. if o["paint"] is None or tr["paint"] is None else np.linalg.norm(tr["paint"]-o["paint"])/60
                    if color>1.9 and not linked:continue
                    cost[i,j]=dist+min(color,1.7)+.45*(o["label"]!=tr["cls"])-3.*linked
            used=set()
            for i,j in zip(*linear_sum_assignment(cost)):
                if cost[i,j]<1e4:
                    groups.setdefault(ids[i],[]).append(observations[j])
                    used.add(j)
            orphans.extend(o for j,o in enumerate(observations) if j not in used)
        for o in sorted(orphans,key=lambda v:-v["weight"]):
            candidates=[]
            for tid,bundle in groups.items():
                if any(p["key"][0]==o["key"][0] for p in bundle):continue
                delta=np.linalg.norm(o["center"]-bundle[0]["center"])
                if delta<2.4:candidates.append((delta,tid))
            if candidates:
                tid=min(candidates)[1]
            else:
                self.serial+=1
                tid=self.serial
            groups.setdefault(tid,[]).append(o)
        objects=[]
        for tid,bundle in groups.items():
            xy=np.average([o["center"] for o in bundle],weights=[o["weight"] for o in bundle],axis=0)
            best=max(bundle,key=lambda o:o["weight"])
            if tid not in self.tracks:
                tr=self.tracks[tid]=dict(xy=xy,velocity=np.zeros(2),seq=seq,
                                          count=0,yaw=yaw,seen={},cls=best["label"],paint=None)
            else:
                tr=self.tracks[tid]
                dt=(seq-tr["seq"])/36
                pred=tr["xy"]+dt*tr["velocity"]
                err=xy-pred
                tr["xy"]=pred+.55*err
                tr["velocity"]+=.07*err/dt
                if tr["count"]>=4 and np.linalg.norm(tr["velocity"])>2:
                    new_yaw=np.arctan2(*tr["velocity"])
                    tr["yaw"]+=.28*np.arctan2(np.sin(new_yaw-tr["yaw"]),np.cos(new_yaw-tr["yaw"]))
            tr["seq"]=seq
            tr["seen"]={key:s for key,s in tr["seen"].items() if seq-s<=9}
            keys=sorted(o["key"] for o in bundle)
            for key in keys:
                old=owners.get(key)
                if old is not None and old!=tid:self.tracks[old]["seen"].pop(key,None)
                tr["seen"][key]=seq
            if best["paint"] is not None:
                paint=np.array(best["paint"])
                tr["paint"]=paint if tr["paint"] is None else .8*tr["paint"]+.2*paint
            tr["count"]+=1
            if all(o["label"] == best["label"] for o in bundle) and best["label"] != tr["cls"]:
                if all(self.image_classes[o["key"][0]][o["key"][1]][2] >= 3 for o in bundle):
                    tr["cls"] = best["label"]
                    for prop in ("body","shape","shape_support","shape_margin","shape_samples"):
                        tr.pop(prop, None)
            center,heading=tr["xy"],tr["yaw"]
            if self.stable_pose:
                if "display" not in tr:
                    initial_pose = (origin, yaw) if self.local_road_axis else None
                    tr["display"]=DisplayPose(xy, seq, axial=bool(self.links), road_pose=initial_pose)
                    if self.links:
                        tr["display"].heading=self.links.initial_heading(
                            tr["display"].heading,(xy-origin)@rot,keys,yaw)
                shape=tr.get("shape") if self.joint_centers else None
                side_view=any(o["key"][0] not in ("front","back") for o in bundle)
                dims=TEMPLATES[shape][:3] if shape and side_view else DIMS[tr["cls"]]
                center,heading=tr["display"].from_masks(
                    seq,bundle,origin,rot,yaw,dims,xy,self.joint_centers,
                    self.links.lenses if self.links else None)
            local=(center-origin)@rot
            orient=rotations(np.array([heading-yaw]))[0].T
            if "body" not in tr:
                width,length,height=DIMS[tr["cls"]]
                tr["body"]=Appearance(width=width,length=length,roof=PRIOR.copy()*height/PRIOR.max())
            body=tr["body"]
            # Keep the same source through small changes in confidence; prefer
            # a complete, resolved mask when a car changes cameras.
            def quality(o):
                l,t,r,b=o["det"]["box"]
                return o["weight"]*np.sqrt(min((r-l)*(b-t),24000))*(1.18 if o["key"][0]==tr.get("photo_cam") else 1)
            matching = [o for o in bundle if o["det"]["cls"] == tr["cls"]]
            surface=max(matching or bundle,key=quality)
            cam=surface["key"][0]
            tr["photo_cam"]=cam
            shape = tr.get("shape")
            stable_classes = all(self.image_classes[c][i][2] >= 3 for c,i in keys)
            if matching and stable_classes:
                body.observe(images[cam],surface["det"],MODELS[cam],local,orient)
                shape=choose_truck_shape(tr,surface,MODELS,local,orient)
            if self.links and self.links.low_truck(tr,bundle):
                tr["shape"]=shape="pickup"
            if tr["count"]>=2:
                for key in keys:
                    image_rows[key]["track_id"] = tid
                dims=TEMPLATES[shape][:3] if shape else body.dimensions
                objects.append(dict(id=tid,cls=tr["cls"],pose=[*local,heading-yaw],
                                    sources=keys,dims=DIMS[tr["cls"]],cams=[c for c,_ in keys],
                                    body=dict(shape=shape,size=list(dims),roof=body.roof.round(4).tolist(),
                                              paint=body.paint.round(4).tolist(),
                                              photo=observed_surface(images[cam],surface["det"],MODELS[cam],local,orient,dims))))
        self.index=k
        self.packet=dict(index=k,seq=seq,objects=objects,image_tracks=image_tracks,
                         ms=round(1000*(perf_counter()-start),1))
        if self.motion_filter is not None:
            source = self.clock["sourcePoses"][k]
            pose = self.clock["poses"][k]
            if self.dynamics:
                ego=self.ego_clock.advance(seq)
                states=self.motion_filter.step(self.packet,ego,MODELS,masks)
            else:
                states=self.motion_filter.step(self.packet,source,MODELS,masks)
            bodies = self.motion_bodies
            bodies.update({o["id"]:o for o in objects})
            self.motion_bodies = {i:bodies[i] for i in states}
            dt = max(0., k/self.clock["fps"]-(seq-self.frames[0])/self.motion_filter.rate)
            shown=[]
            for i,s in states.items():
                if not s.show:
                    continue
                extra={}
                if self.dynamics:
                    display,capture,relative=relative_output(s,ego,dt)
                    extra=dict(relativeVelocity=relative,
                               segment=self.motion_filter.segments.get(i,0))
                else:
                    display=local_pose(*s.at_time(dt),pose)
                    capture=local_pose(*s.at_time(),source)
                shown.append({**bodies[i],**extra,"pose":display,"capturePose":capture,
                              "predicted":s.coast,"velocity":s.x[2:].tolist(),
                              "observedSeq":s.observed_seq,
                              "sources":[] if s.coast else bodies[i]["sources"],
                              "cams":[] if s.coast else bodies[i]["cams"]})
            self.packet["objects"]=shown
            self.packet["ms"] = round(1000*(perf_counter()-start),1)
        return self.packet


class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(VIEW),**kwargs)

    def do_POST(self):
        if self.path!="/step" or self.headers.get("Content-Type")!="application/json":
            return self.send_error(400)
        try:
            size=int(self.headers.get("Content-Length",0))
            if not 0<size<512: raise ValueError("Invalid request length")
            request=json.loads(self.rfile.read(size))
            with self.server.lock:
                index=int(request["index"])
                if request.get("start") and index==0:
                    estimator=request.get("estimator",self.server.default_estimator)
                    if estimator not in ("joint","weighted","motion","dynamics"):
                        raise ValueError("Unknown vehicle estimator")
                    self.server.replay.joint_centers=estimator!="weighted"
                    self.server.replay.motion=estimator in ("motion","dynamics")
                    self.server.replay.dynamics=estimator=="dynamics"
                    self.server.session=uuid4().hex
                    self.server.replay.reset()
                elif self.server.session is None or request.get("session")!=self.server.session:
                    return self.send_error(409,"Start a new replay")
                packet=self.server.replay.step(index)
                mode="dynamics" if self.server.replay.dynamics else "motion" if self.server.replay.motion else ("joint" if self.server.replay.joint_centers else "weighted")
                result=json.dumps(dict(**packet,session=self.server.session,estimator=mode),allow_nan=False).encode()
        except (KeyError, ValueError) as e:
            return self.send_error(400,str(e))
        except Exception as e:
            return self.send_error(500,str(e))
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(result)))
        self.end_headers()
        self.wfile.write(result)

    def log_request(self,code="-",size="-"):
        if int(code)>=400: super().log_request(code,size)


def vehicle_session(device_id=1):
    options=ort.SessionOptions()
    options.enable_mem_pattern=False
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads=3
    net=ort.InferenceSession(str(VEHICLE_MODEL),options,
        providers=[("DmlExecutionProvider",{"device_id":device_id}),"CPUExecutionProvider"])
    if net.get_providers()[0]!="DmlExecutionProvider":raise RuntimeError("DirectML unavailable")
    net.disable_fallback()
    return net


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8773)
    parser.add_argument("--no-browser",action="store_true")
    parser.add_argument("--device",type=int,default=1)
    parser.add_argument("--dynamics",action="store_true",help="Use the causal telemetry-based vehicle estimator")
    parser.add_argument("--motion",action="store_true",help="Use the causal motion filter over joint camera measurements")
    parser.add_argument("--joint-centers",action=argparse.BooleanOptionalAction,default=True,help="Use joint multi-camera center fitting in the viewer (default)")
    args=parser.parse_args()
    args.motion=args.motion or args.dynamics
    net=vehicle_session(args.device)
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        server.replay=Replay(net,joint_centers=args.joint_centers or args.motion,motion=args.motion,dynamics=args.dynamics)
        server.default_estimator="dynamics" if args.dynamics else "motion" if args.motion else ("joint" if args.joint_centers else "weighted")
        server.lock=threading.Lock()
        server.session=None
        url=f"http://127.0.0.1:{server.server_port}/joint_fit.html?vehicles=live&layer=smooth"
        if args.motion:url+="&estimator="+server.default_estimator
        elif not args.joint_centers:url+="&estimator=weighted"
        print(url,flush=True)
        if not args.no_browser:webbrowser.open(url)
        try:server.serve_forever()
        finally:
            for r in server.replay.streams.values():r.cap.release()

if __name__=="__main__":
    main()
