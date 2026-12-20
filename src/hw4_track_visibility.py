"""Short, causal vehicle visibility between measured 3D states.

An unassigned image detection may confirm presence but cannot change size,
velocity or range. No prediction refreshes the last measured timestamp.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import hw4_hold
from hw4_frame_tracking import box_points, project
from hw4_vehicle_continuity import overlap
from hw4_vehicle_motion import local_pose, rot, world_pose


@dataclass
class View:
    camera: str
    identifier: int
    box: np.ndarray
    interior: np.ndarray
    whole: bool
    score: float = .5


@dataclass
class Memory:
    row: list
    center: np.ndarray
    yaw: float
    speed: np.ndarray
    size: np.ndarray
    count: int
    views: list
    live: bool = True
    belief: hw4_hold.Belief = None


@dataclass
class Evidence:
    conflict: bool = False
    mask: tuple = None
    quality: float = 0.
    same: bool = False
    appearance: float = 0.
    in_frame: bool = False
    full: bool = False


def snapshot(camera, obs, gray):
    x, y, r, b = map(int, obs['box'])
    w, h = r-x, b-y
    u, v = int(w*.14), int(h*.14)
    sample = gray[y+v:b-v, x+u:r-u]
    whole = min(x, y, gray.shape[1]-r, gray.shape[0]-b) >= 3
    patch = sample.copy() if min(w,h) >= 9 and sample.size and sample.std() >= 5. else None
    return View(camera, obs['id'], np.array([x,y,r,b],float), patch, whole, obs.get('score',.5))


def iou(a,b):
    x,y,r,t = a
    u,v,s,z = b
    common = max(0,min(r,s)-max(x,u))*max(0,min(t,z)-max(y,v))
    return common/max(1.,(r-x)*(t-y)+(s-u)*(z-v)-common)


def correlate(frame, view, target):
    """Measure appearance only inside a small window around the predicted ray."""
    if view.interior is None:
        return 0.
    u, v, s, t = target
    x, y, r, b = view.box
    ph, pw = view.interior.shape
    dw = max(1,round(pw*(s-u)/(r-x)))
    dh = max(1,round(ph*(t-v)/(b-y)))
    if dw < 6 or dh < 6 or dw > 640 or dh > 416:
        return 0.
    a, d = round((u+s-dw)*.5), round((v+t-dh)*.5)
    mx, my = min(21,3+dw//5), min(13,2+dh//4)
    if a+dw <= 0 or d+dh <= 0 or a >= frame.shape[1] or d >= frame.shape[0]:
        return 0.
    roi = frame[max(0,d-my):d+dh+my, max(0,a-mx):a+dw+mx]
    if roi.shape[0] < dh or roi.shape[1] < dw:
        return 0.
    patch = view.interior if (pw,ph)==(dw,dh) else cv2.resize(view.interior,(dw,dh))
    if patch.std() < 4.:
        return 0.
    return float(cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED).max())


def observe(track, pose, models, images, grey, visible):
    evidence = Evidence()
    for view in track.views:
        c = view.camera
        items = images[c]
        if any(o['id']==view.identifier and o['track_id'] in visible for o in items):
            evidence.conflict = True
            return evidence
        # Apply the change in projection to the actual mask. A persisting
        # body-model bias should not be mistaken for motion of the image.
        points = np.array([[*p[:2], .5*track.size[2]] for p in (track.row[5:8],pose)])
        uv, depth = project(models[c],points)
        if min(depth) <= .3:
            continue
        scale = np.clip(depth[0]/depth[1],.72,1.4)
        target = (view.box.reshape(2,2)-uv[0])*scale + uv[1]
        target = target.ravel()
        clipped = np.clip(target,[0.,0.,0.,0.],[640.,416.,640.,416.])
        if min(clipped[2:]-clipped[:2]) < 5:
            continue
        evidence.in_frame = True
        evidence.full |= view.whole
        for obj in items:
            same = obj['id']==view.identifier
            score = iou(clipped,obj['box'])
            if obj['track_id'] in visible:
                if score > .55:
                    evidence.conflict = True
                    return evidence
                continue
            if score >= (.20 if same else .51) and score+.25*same > evidence.quality:
                evidence.quality = score+.25*same
                evidence.mask = c,obj['id']
                evidence.same = same
        support = correlate(grey[c],view,target)
        if abs(scale-1.) > .04:
            shifted = view.box+np.tile(uv[1]-uv[0],2)
            support = max(support,correlate(grey[c],view,shifted))
        evidence.appearance = max(evidence.appearance,support)
    return evidence


def qualify(track, elapsed, proof):
    """Require positive support beyond two ticks, except at a verified seam."""
    if proof.conflict or elapsed > 6:
        return None
    trusted = track.count >= 3
    if proof.mask is not None:
        cap = 6 if trusted else 4 if track.count > 1 else 2
        if elapsed <= cap and (proof.same or proof.appearance >= .74):
            return 'mask'
    if not trusted and track.count == 1 and not proof.full:
        return None
    if proof.appearance >= (.78 if elapsed <= 4 else .86) and elapsed <= (6 if trusted else 3):
        return 'patch'
    if elapsed <= (2 if trusted else 1) and track.count >= 2:
        return 'motion'
    return None


class Visibility:
    def __init__(self, models, *, adaptive=False):
        self.models = models
        self.tracks = {}
        self.stamp = None
        self.rejoin = Rejoin()
        self.adaptive = adaptive
        self.decisions = []

    def step(self, ego, delay, measured, bodies, images, grey, covariances=None):
        if self.stamp is not None and self.stamp >= ego.seq:
            raise ValueError('visibility clock must advance')
        if self.adaptive and (covariances is None or set(covariances) != {tuple(r[:2]) for r in measured}):
            raise ValueError('one filter covariance per measured ID and segment is required')
        self.decisions = []
        reasons = {}
        self.stamp = ego.seq
        visible = {r[0] for r in measured}
        if len(visible) != len(measured):
            raise ValueError('duplicate measured ID')
        snapshots = {}
        for c, items in images.items():
            for obs in items:
                if obs['track_id'] in visible:
                    snapshots.setdefault(obs['track_id'], []).append(snapshot(c,obs,grey[c]))
        occupied = []
        for r in measured:
            i, segment = r[:2]
            if r[12] or r[15] != ego.seq:
                raise ValueError('expected current 3D measurements only')
            prior = self.tracks.get(i)
            count = 1
            if prior and prior.row[1] == segment and (ego.seq-prior.row[15] <= 9 or
                                                      self.adaptive and prior.live):
                count += prior.count
            else:
                prior = None
            size = np.array(bodies[f'{i}/{segment}']['size'])
            center,yaw = world_pose(r[5:8],ego.pose())
            speed = np.zeros(2) if r[13]=='stopped' else np.array(r[8:10])
            self.tracks[i] = Memory(r,center,yaw,speed,size,count,snapshots.get(i,[]))
            if self.adaptive:
                hw4_hold.measure(self.tracks[i], prior, ego, delay, covariances[i,segment])
                reasons[i] = 'observed'
            occupied.append((r[5:8],size))
        choices = []
        for i, track in list(self.tracks.items()):
            gap = ego.seq-track.row[15]
            if gap > 8 and not (self.adaptive and track.live):
                del self.tracks[i]
                continue
            if not track.live or i in visible:
                continue
            xy = track.center+track.speed*(gap/36.)
            pose = local_pose(xy,track.yaw,ego.pose())
            proof = observe(track,pose,self.models,images,grey,visible)
            if self.adaptive:
                seam = not proof.conflict and transition(track,pose,self.models)
                label, reasons[i] = hw4_hold.predict(track, ego, delay, proof, seam)
            else:
                label = qualify(track,gap,proof)
                if not label and gap <= 6 and not proof.conflict and transition(track,pose,self.models):
                    label = 'seam'
            if not label:
                track.live = False
                continue
            rank = (label=='mask',proof.quality,proof.appearance,track.count,-gap)
            choices.append((rank,i,pose,xy,proof,label))
        used = set()
        output = [list(row)+['observed'] for row in measured]
        for rank,i,pose,xy,proof,label in sorted(choices,reverse=True):
            track = self.tracks[i]
            if (proof.mask in used or any(overlap(pose,track.size,p,size)
                    for p,size in occupied if np.hypot(pose[0]-p[0],pose[1]-p[1]) <
                    .5*(np.hypot(*track.size[:2])+np.hypot(*size[:2])))):
                track.live = False
                reasons[i] = 'occupied'
                continue
            if proof.mask is not None:
                used.add(proof.mask)
            occupied.append((pose,track.size))
            shown = local_pose(xy+delay*track.speed,track.yaw,ego.pose(delay))
            relative = ego.relative(xy,track.speed)[2:]
            r = track.row
            output.append([*r[:2],*shown,*pose,*track.speed,*relative,1,
                           r[13],'predict',r[15],0.,label])
        adjusted = self.rejoin.step(ego,delay,output)
        # The exposure and the 30 Hz presentation instant may differ by
        # nearly one input tick. Easing a re-observation can also move a body
        # into a previously valid prediction. Measurements always win.
        final = []
        for row in adjusted:
            if row[12]:
                track = self.tracks[row[0]]
                if any(collides(row,track.size,b,self.tracks[b[0]].size) for b in final):
                    track.live = False
                    reasons[row[0]] = 'occupied'
                    self.rejoin.last.pop(tuple(row[:2]),None)
                    continue
            final.append(row)
        if self.adaptive:
            self.decisions = [self.tracks[i].belief.record(self.tracks[i], reason)
                              for i, reason in reasons.items()]
        return final


def collides(a, sa, b, sb):
    """Check both the virtual camera pose and the source image pose."""
    from math import hypot
    radius = .5*(hypot(*sa[:2])+hypot(*sb[:2]))
    for start in (2,5):
        d = hypot(a[start]-b[start],a[start+1]-b[start+1])
        if d < radius and overlap(a[start:start+3],sa,b[start:start+3],sb):
            return True
    return False


def transition(track, pose, models):
    """A disappearing edge sliver may not have reached the next sensor yet.

    Require the entire projected prism to be either outside the rig or too
    narrow to support a reliable detection in every camera. This is a short
    hold on an established ID, not a new observation.
    """
    if track.count < 5 or not track.views or any(v.whole for v in track.views):
        return False
    if not any(v.box[0] < 3 or v.box[2] > 637 for v in track.views):
        return False
    corners = box_points(np.asarray(pose[:2]), rot(pose[2]).T, *track.size)
    incoming = False
    for c, m in models.items():
        uv, z = project(m,corners)
        if z.max() <= 0.:
            continue
        l,t = uv.min(axis=0)
        r,b = uv.max(axis=0)
        if min(b,416.)-max(0.,t) < 6.:
            continue
        extent = min(r,640.)-max(l,0.)
        if extent > max(13.,.24*(r-l)):
            return False
        if extent > -max(16., .25*(r-l)):
            incoming = True
    return incoming


class Rejoin:
    """Dissipate a position innovation after a short hold, in world space.

    The camera fit, body dimensions, timestamps and physical filter velocity
    remain untouched. Apply the same offset to both poses in the viewer packet.
    """

    def __init__(self):
        self.last = {}

    def step(self, ego, delay, rows):
        previous = self.last
        self.last = {}
        out = []
        for row in rows:
            key = tuple(row[:2])
            prior = previous.get(key)
            xy,yaw = world_pose(row[5:8],ego.pose())
            offset = np.zeros(2)
            v = np.asarray(row[8:10])
            if prior is not None:
                stamp, center, speed, adj, held = prior
                dt = (ego.seq-stamp)/36.
                if row[12]:
                    offset = adj
                elif held:
                    predicted = center+dt*speed
                    offset = predicted-xy
                    # Do not drag a confirmed near-side contact to an old
                    # hypothesis when a different motion is now evident.
                    distance = np.linalg.norm(row[5:7])
                    offset *= min(1., (.04*distance+.12)/max(1e-7,np.linalg.norm(offset)))
                else:
                    offset = adj
                if not row[12]:
                    offset = offset*np.exp(-dt/.075)
                    if np.linalg.norm(offset) < .01:
                        offset[:] = 0.
            center = xy+offset
            self.last[key] = ego.seq, center, v, offset, row[12]
            corrected = list(row)
            if np.any(offset):
                corrected[2:4] = np.asarray(row[2:4]) + offset @ rot(ego.pose(delay)[2])
                corrected[5:8] = local_pose(center,yaw,ego.pose())
                corrected[10:12] = ego.relative(center,v)[2:]
            out.append(corrected)
        return out
