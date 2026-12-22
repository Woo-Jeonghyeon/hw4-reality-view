"""One causal motion review for each aligned six-camera exposure.

Use the existing WorldMotionBank outputs as priors. Each estimate keeps the
same association, mesh, capture timestamp and validity as its reference.
"""
from dataclasses import dataclass, field
from math import exp, hypot, isfinite, sin

import numpy as np

from hw4_body_projection import Rig
from hw4_vehicle_imm import Interaction
from hw4_park_anchor import Anchor
from hw4_parking_axis import ParkingAxis, transverse
from hw4_vehicle_motion import angle, local_pose, rot, world_pose
from hw4_world_motion import admit, limit, resolve


@dataclass
class Track:
    birth: float
    anchor: Anchor
    probability: np.ndarray = field(default_factory=lambda: np.array([0., 1., 0.]))
    slot: float | None = None
    course: float | None = None
    uncertainty: float = 0.
    rate: float = 0.
    held: bool = False
    position: np.ndarray | None = None
    motion: np.ndarray = field(default_factory=lambda: np.zeros(2))
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    prior: np.ndarray | None = None
    recovery: float = 0.
    status: str = ''
    cameras: frozenset = frozenset()
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def coast_or_update(self, dt, now, prior, xy, eye, estimate, correction, valid, views):
        """Use the body velocity and account for parallax separately.

        The component normal to a viewing ray is measured much more reliably
        than depth. A short causal response along this normal avoids delaying
        a visible pass while attenuating noisy lateral range changes.
        """
        velocity = estimate[2:4].copy()
        if self.position is not None and (not valid or prior[12]):
            self.motion += (1.-exp(-dt/.15))*(velocity-self.motion)
            self.prior = None
            self.recovery = 0.
            expected = self.position+dt*self.motion
            step = np.zeros(2)
            if views:
                normals = [v for v in views if not v.partial] or views
                for v in normals:
                    j = v.jac[0]
                    error = v.error[0] + j @ (v.point-expected)
                    step += error*j/(j@j+(v.sigma[0]/.38)**2)
                step = limit((1.-exp(-dt/.2))*step/len(normals), 1.4*dt)
            return expected+step, self.motion.copy(), self.motion+step/dt

        moving = prior[13] == 'moving'
        raw = np.array(prior[8:10])
        velocity = .73*raw + .27*velocity
        importance = min(1., hypot(*correction)/(.04+.004*hypot(*(xy-eye[:2]))))
        off = .15*(estimate[:2]-xy) + (.32+.46*importance)*correction
        if self.position is None:
            self.motion = velocity.copy()
            self.offset = off
            self.prior = xy
            self.recovery = 1.
            return xy+off, velocity, velocity

        if self.held:
            self.motion = velocity.copy() if moving else np.zeros(2)
            self.prior = None
        self.recovery += (1.-exp(-dt/.10))*(1.-self.recovery)
        self.offset += (1.-exp(-dt/(.11-.070*importance)))*(off-self.offset)
        feed = velocity
        if self.prior is not None:
            feed = velocity + .18*limit((xy-self.prior)/dt-velocity, 8.)
        self.prior = xy
        self.motion += (1.-exp(-dt/.065))*(feed-self.motion)
        target = xy+self.offset
        expected = self.position + dt*self.motion
        along = rot(eye[2])[:, 1]
        innovation = target-expected
        early = exp(-(now-self.birth)/.095)
        lateral = 1.-(1.-early)*exp(-dt/.79)
        longitudinal = 1.-(1.-early)*exp(-dt/.175)
        step = lateral*innovation + (longitudinal-lateral)*(innovation @ along)*along

        # Decompose the image residual in metric coordinates. Range errors
        # should not steer a car across a lane. Prefer a longitudinal range
        # adjustment where it can explain the same transverse innovation.
        line = xy-eye[:2]
        normal = np.array([line[1], -line[0]])/max(1., hypot(*line))
        n = normal @ along
        axis = (normal+17.*n*along)/(1.+17.*n*n)
        strength = (1.-exp(-dt/.112))*(1. if moving else .80)
        if not views:
            strength = 0.
        elif all(v.partial for v in views):
            strength *= .35
        delta = normal @ (innovation-step)
        tolerance = .065+.0045*hypot(*line)
        strength *= .4+.6*min(1., abs(delta)/tolerance)
        step += strength*delta*axis
        step *= .30+.70*self.recovery
        speed = velocity+.4*(self.motion-velocity)
        return expected+step, speed, self.motion+step/dt

    def update(self, now, prior, pose, eye, views, delay, estimate, covariance, probability, correction, valid):
        xy, yaw = pose
        self.probability = probability
        self.uncertainty = float(np.sqrt(covariance[0, 0]+covariance[1, 1]))
        self.rate = float(estimate[4])
        anchor = self.anchor
        dt = min(.5, now-anchor.last)
        if self.slot is not None:
            if prior[13] == 'moving':
                # Never flip a stationary shell when its label changes.
                self.slot = angle(self.slot + np.clip(angle(yaw-self.slot), -dt, dt))
                if abs(angle(self.slot-yaw)) < .015:
                    self.slot = None
            yaw = self.slot if self.slot is not None else yaw

        stopped = prior[13] == 'stopped'
        if stopped:
            if not self.held:
                if self.position is not None:
                    anchor.xy = self.position.copy()
            xy = anchor.step(now, xy, views, not prior[12], eye[:2], clock=now+delay,
                             stationary=float(probability[0]))
            velocity = display_velocity = np.zeros(2)
            self.motion.fill(0.)
            self.prior = None
        else:
            if prior[13] == 'moving' or self.held:
                self.anchor = Anchor(xy.copy())
            self.anchor.observe(now, views)
            xy, velocity, display_velocity = self.coast_or_update(
                dt, now, prior, xy, eye, estimate, correction, valid, views)
            if self.held or self.course is None:
                self.course = yaw
            predicted = self.course + dt*self.rate
            factor = 0. if prior[12] else 1.-exp(-dt/.11)
            self.course = angle(predicted + factor*angle(yaw-predicted))
            yaw = self.course
        self.held = stopped
        heading = yaw if stopped else angle(yaw+delay*self.rate)
        self.position = xy
        return xy, yaw, velocity, xy+delay*display_velocity, heading


def observation(row, point, eye, views):
    """Condition a world measurement with an image-space contact.

    A clipped edge can confirm an angle. It does not provide independent
    range or velocity. During a 3-D dropout with a visible silhouette use
    only the measured direction. The two positions are never counted as
    independent observations in the motion filter.
    """
    direction = point-eye[:2]
    distance = max(1., hypot(*direction))
    direction /= distance
    ray = np.outer(direction, direction)
    sigma = .09+.003*distance
    along = .28+.012*distance
    r = np.zeros((4, 4))
    r[:2, :2] = np.eye(2)*sigma**2+(along**2-sigma**2)*ray
    r[2:, 2:] = np.eye(2)*1.25**2 + ray*.8
    out = np.r_[point, row[8:10]]
    whole = [v for v in views if not v.partial]
    active = whole or views
    if active:
        fisher = np.eye(2)/.42**2
        rhs = np.zeros(2)
        for v in active:
            j = v.jac[0]
            e, std = v.error[0], v.sigma[0]
            w = 1./(std**2+(.17*e)**2)
            fisher += w*np.outer(j, j)
            rhs += w*j*e
        out[:2] += limit(np.linalg.solve(fisher, rhs), 1.1)
    if row[12]:
        r[2:, 2:] = 1.e8*np.eye(2)
        if active:
            unit = active[0].jac[0]
            unit = unit/hypot(*unit)
            r[:2, :2] = np.eye(2)*.40**2+1.e8*(np.eye(2)-np.outer(unit, unit))
    if not whole:
        r[:2, :2] *= 2.
    return out, r, bool(active) or not row[12]


class MotionReviewBank:
    """Advance once per exposure, with one state per canonical ID and segment."""

    def __init__(self, models):
        self.rig = Rig(models)
        self.interaction = Interaction()
        self.parking = ParkingAxis()
        self.tracks = {}
        self.visible = set()
        self.clock = -float("inf")
        self.adjusted = 0

    @staticmethod
    def metadata(track):
        return [*[round(float(x), 5) for x in track.probability],
                round(track.uncertainty, 4), round(track.rate, 5),
                int(track.held), int(track.held and track.anchor.open),
                int(track.slot is not None)]

    def observe(self, now, eye, rows, poses, sizes, assigned, boxes):
        p = [[*xy, yaw] for xy, yaw in poses]
        rays = self.rig.views(eye, p, sizes, assigned, boxes, partial=True)
        self.parking.expire(now)
        candidates, changed = [], {}
        for i, (row, size) in enumerate(zip(rows, sizes, strict=True)):
            key = tuple(row[:2])
            if key in self.tracks and self.tracks[key].slot is not None:
                changed[i] = self.tracks[key].slot
            if row[13] == 'moving' or hypot(*row[8:10]) > 3.:
                self.parking.points.pop(key, None)
            elif (abs(row[5]) >= 9. and size[1] <= 6. and abs(sin(row[7])) < .5
                  and (key not in self.tracks or row[13] == 'stopped')):
                candidates.append(i)
        alternates = []
        if candidates:
            q = [[*poses[i][0], transverse(eye, *poses[i])] for i in candidates]
            alternates = self.rig.views(eye, q, [sizes[i] for i in candidates],
                                        [assigned[i] for i in candidates], boxes, partial=True)

        # Complete this exposure's evidence before deciding *new* headings.
        # Use only the unmodified silhouettes as evidence, not our own choices.
        for i, cross in zip(candidates, alternates, strict=True):
            row = rows[i]
            self.parking.remember(tuple(row[:2]), now, row[13], poses[i][0], rays[i], cross)
        for i, cross in zip(candidates, alternates, strict=True):
            row = rows[i]
            if tuple(row[:2]) in self.tracks or row[12]:
                continue
            proposal = self.parking.propose(now, eye, *poses[i], hypot(*row[8:10]),
                                            sizes[i][1], rays[i], cross)
            if proposal is not None:
                changed[i] = proposal
                rays[i] = cross
        repeat = [i for i in changed if tuple(rows[i][:2]) in self.tracks]
        if repeat:
            adjusted = self.rig.views(eye, [[*poses[i][0], changed[i]] for i in repeat],
                                      [sizes[i] for i in repeat], [assigned[i] for i in repeat],
                                      boxes, partial=True)
            for i, group in zip(repeat, adjusted, strict=True):
                rays[i] = group
        return rays, changed

    def step(self, now, ego, delay, rows, assigned, boxes, sizes):
        if not isfinite(now) or now <= self.clock or not 0. <= delay <= .5:
            raise ValueError("invalid exposure or display timing")
        if not len(rows) == len(assigned) == len(sizes):
            raise ValueError("unaligned body arrays")
        if (len({r[0] for r in rows}) != len(rows)
                or (rows and not np.isfinite([r[2:12] for r in rows]).all())):
            raise ValueError("duplicate or non-finite body")
        previous = self.visible
        self.visible = {tuple(r[:2]) for r in rows}
        self.clock = now
        self.tracks = {k: b for k, b in self.tracks.items() if now-b.anchor.last <= .5}
        eye, display = ego.pose(), ego.pose(delay)
        poses = [world_pose(row[5:8], eye) for row in rows]
        rays, changed = self.observe(now, eye, rows, poses, sizes, assigned, boxes)
        z = np.empty((len(rows), 4))
        noise = np.empty((len(rows), 4, 4))
        valid = np.zeros(len(rows), bool)
        for i, (xy, _) in enumerate(poses):
            z[i], noise[i], valid[i] = observation(rows[i], xy, eye, rays[i])
        mean, covariance, prob = self.interaction.step(
            now, [tuple(r[:2]) for r in rows], z, noise, [r[13] for r in rows], valid)
        candidates, arrivals, weights = [], [], []
        self.adjusted = 0
        for i, row in enumerate(rows):
            key = tuple(row[:2])
            fresh = key not in self.tracks
            if fresh:
                self.tracks[key] = Track(now, Anchor(poses[i][0].copy()), slot=changed.get(i))
            b = self.tracks[key]
            # Identity persists through gaps. Occupying screen space
            # again is an arrival even when we remember this track.
            arriving = key not in previous
            arrivals.append(arriving)
            locked = b.held and row[13] == 'stopped' and row[12] and not rays[i]
            old = b.position
            dt = now-b.anchor.last
            cameras = frozenset(c for c, _ in assigned[i])
            changed_lens = bool(cameras and b.cameras and cameras.isdisjoint(b.cameras))
            switching = changed_lens or row[13] != b.status
            x, yaw, v, present, heading = b.update(
                now, row, poses[i], eye, rays[i], delay, mean[i], covariance[i], prob[i],
                z[i, :2]-poses[i][0], valid[i])
            # Bound the first correction, not the distance travelled. A
            # different lens or a new motion label is not independent
            # evidence of a range jump. Keep both clocks consistent.
            if old is not None and switching and not b.held and valid[i]:
                predicted = old + b.velocity*dt
                bound = .035 + 1.25*dt + 4.*dt*dt
                safe = predicted + limit(x-predicted, bound)
                present = safe + delay*(b.velocity+.25*(v-b.velocity))
                b.position = x = safe
                b.recovery = 0.
            # A new track can be displaced when making room for a
            # neighbour. Returning it to the image estimate in one tick
            # creates a fictitious lane change. Bound only the lateral
            # innovation relative to its previous velocity.
            if old is not None and not b.held and valid[i]:
                predicted = old + b.velocity*dt
                direction = rot(eye[2])[:, 0]
                dx = direction @ (x-predicted)
                speed = direction @ (v-b.velocity)
                budget = .025 + dt*(.85 + .5*abs(speed))
                gain = 1./hypot(1., dx/budget)
                dp = direction @ (present-x-delay*v)
                x = x - (1.-gain)*dx*direction
                present = present - (1.-gain)*(dx+dp)*direction
                b.position = x
            b.status = row[13]
            b.velocity = v.copy()
            if cameras:
                b.cameras = cameras
            obs = local_pose(x, yaw, eye)
            shown = local_pose(present, heading, display)
            out = list(row)
            out[2:10] = [round(float(q), 6) for q in (*shown, *obs, *v)]
            candidates.append(out)
            w = (.14 if b.held else 1.) + 15.*(1. if arriving else exp(-(now-b.birth)/.045))
            weights.append(0. if locked else w)

        # Both clocks must remain feasible, even across a camera hand-off.
        trial = admit(rows, candidates, sizes, arrivals)
        checked = resolve(rows, trial, sizes, weights)
        result = []
        for raw, item in zip(candidates, checked, strict=True):
            b = self.tracks[tuple(item[:2])]
            pos = world_pose(item[5:8], eye)[0]
            if raw != item:
                self.adjusted += 1
                b.position = pos
                if b.held:
                    b.anchor.xy = pos
            out = list(item)
            out[10:12] = [round(float(x), 6) for x in ego.relative(pos, out[8:10])[2:]]
            result.append(out)
        return result
