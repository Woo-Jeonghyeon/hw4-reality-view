"""Causal ego motion from synchronized HW4 telemetry.

The rig uses x right, y forward, yaw clockwise from +y. The vehicle supplies
a *steering wheel* angle, not the road wheel angle. Use an effective curvature
gain from an earlier turn, never a fit on the test segment or a model-specific
steering ratio. XY acceleration signs below refer to this recording.
"""
from dataclasses import dataclass, replace
from math import cos, sin, exp, radians, isfinite, sqrt
from pathlib import Path

import numpy as np

from hw4_vehicle_motion import VehicleFilter, angle, bundle_images, local_pose, measure, predict, rot

DATA = Path(__file__).resolve().parent / 'tesla_hw4/data/telemetry.parquet'


@dataclass(frozen=True)
class Packet:
    seq: int
    speed: float
    steer: float           # steering wheel radians
    heading: float         # radians, unwrapped by observer
    lateral: float         # right positive
    acceleration: float    # forward positive


def telemetry(start, stop, path=DATA, clip='clip_00'):
    """Read [start, stop] in the shared camera clock. No shifting to MP4 indices."""
    import duckdb
    with duckdb.connect() as conn:
        rows = conn.execute("""
            SELECT frame_seq_no, vehicle_speed_mps, steering_wheel_angle_deg,
                   heading_change_deg, linear_acceleration_mps2_x,
                   linear_acceleration_mps2_y
            FROM read_parquet(?) WHERE clip_id = ?
              AND frame_seq_no BETWEEN ? AND ? ORDER BY frame_seq_no
        """, [str(path), clip, int(start), int(stop)]).fetchall()
    def optional(x, scale):
        return float('nan') if x is None else x*scale
    return [Packet(int(t), float(v), optional(u,radians(1)), radians(h),
                   optional(a,1.), optional(b,-1.)) for t,v,u,h,a,b in rows]


def curvature_gain(history, start, rate=36., default=0.027):
    """Least squares on steering integral vs observed change of heading.

    Fixed at acquisition. The slope is 1/(effective wheelbase * steering
    ratio) in 1/m. A weak or insufficient turn keeps a nominal prior.
    """
    n = max(2,round(rate*.22))
    pairs = []
    for a in range(len(history)-n):
        window = history[a:a+n+1]
        first,last=window[0],window[-1]
        if last.seq >= start or last.seq-first.seq != n:
            continue
        if not all(3. < s.speed < 35. and isfinite(s.steer) for s in window):
            continue
        u = [s.steer*s.speed for s in window]
        integral = (sum(u)-.5*(u[0]+u[-1]))/rate
        turn = angle(last.heading-first.heading)
        if abs(integral) > .18 and .012 < turn/integral < .05:
            pairs.append((integral,turn))
    if len(pairs)<2*n:
        return default
    a,b=np.asarray(pairs).T
    gain = (a@b)/(a@a)
    for _ in range(3):
        w=1./np.maximum(1.,np.abs(b-gain*a)/radians(.20))
        gain=((w*a)@b)/((w*a)@a)
    return float(gain)


def clip(x, limit):
    return min(limit,max(-limit,x))


@dataclass(frozen=True)
class Ego:
    seq: int
    x: float
    y: float
    yaw: float
    speed: float
    rate: float        # yaw rate, rad/s
    accel: float
    curvature: float
    rate_dot: float
    steer: float
    lateral: float

    def pose(self, dt=0.):
        """Midpoint propagation for short camera and display intervals.

        Model a bounded trend in yaw rate while unwinding the steering.
        No external measurement at the target time is read.
        """
        if dt < 0. or dt > .5:
            raise ValueError("expected a short forward interval")
        travel = dt*max(0.,self.speed+.5*self.accel*dt)
        middle = self.yaw+.5*self.rate*dt+self.rate_dot*dt*dt/6.
        return np.array([self.x+sin(middle)*travel,self.y+cos(middle)*travel,
                         self.yaw+self.rate*dt+.5*self.rate_dot*dt*dt])

    def relative(self, xy, velocity):
        """Return vehicle position and its derivative in the rotating ego frame."""
        r=rot(self.yaw)
        dx,dy=(np.asarray(xy)-[self.x,self.y])@r
        vx,vy=np.asarray(velocity)@r
        return np.array([dx,dy,vx-self.rate*dy,vy-self.speed+self.rate*dx])


class Observer:
    """One step per telemetry tick, including ticks skipped for display."""
    def __init__(self,gain,rate=36.,steering=True,acceleration=True):
        self.gain=gain
        self.hz=rate
        self.use_steer=steering
        self.use_acc=acceleration
        self.last=None
        self.headings=[]
        self.last_steer=None
        self.a_long=0.
        self.a_side=0.
        self.turn_trend=0.

    def step(self, m):
        if not isfinite(m.heading) or not isfinite(m.speed):
            raise ValueError("missing speed or heading")
        prev=self.last
        if prev and m.seq!=prev.seq+1:
            raise ValueError("missing or unordered ego tick")
        dt=1/self.hz
        v=max(0.,m.speed)
        long_ok=self.use_acc and isfinite(m.acceleration) and abs(m.acceleration)<12.
        side_ok=self.use_acc and isfinite(m.lateral) and abs(m.lateral)<12.
        steer_ok=self.use_steer and isfinite(m.steer) and abs(m.steer)<radians(720)
        w=1.-exp(-dt/.065) if prev else 1.
        self.a_long += w*((m.acceleration if long_ok else 0.)-self.a_long)
        self.a_side += w*((m.lateral if side_ok else 0.)-self.a_side)
        if prev and long_ok:
            # Predict with measured acceleration. Speed bounds integration drift.
            v_prior=prev.speed+dt*self.a_long
            v=max(0.,v+.60*clip(v_prior-v,.20))
        self.headings.append(m.heading)
        self.headings=self.headings[-5:]
        h=self.headings
        r_obs=angle(h[-1]-h[0])/((len(h)-1)*dt) if len(h)>1 else 0.
        rate=clip(r_obs,1.25)
        curvature=self.gain*m.steer if steer_ok else 0.
        # Lateral acceleration includes road banking and a sensor offset.
        # Bound the innovations. Do not divide by a small speed.
        # Straight travel can have an off-centre steering wheel and road
        # bank. Only rely on those cues as a turn becomes distinguishable
        # from a small static bias in one channel.
        side_turn=max(0.,abs(self.a_side)-.35)/max(3.,v) if side_ok else 0.
        strength=max(abs(rate),abs(v*curvature),side_turn)
        attention=min(1.,max(0.,(strength-radians(.5))/radians(3.5)))
        attention=attention*attention*(3.-2.*attention)
        if v>1.5:
            ws=.50*attention if steer_ok else 0.
            wa=.20*attention if side_ok and v>3. else 0.
            if len(h)==1 and ws+wa>0:
                rate=(ws*curvature*v+wa*self.a_side/v)/(ws+wa)
            else:
                rate+=ws*clip(curvature*v-rate,.065)+wa*clip(self.a_side/v-rate,.065)
        if v<.25:
            rate=0.
        if prev and steer_ok and self.last_steer is not None:
            trend=v*self.gain*(m.steer-self.last_steer)/dt
            self.turn_trend+=(1.-exp(-dt/.1))*(clip(trend,.8)-self.turn_trend)
        else:
            self.turn_trend=0.
        self.last_steer=m.steer if steer_ok else None
        dr=attention*clip(self.turn_trend+curvature*self.a_long,.75)
        if prev:
            predicted=prev.yaw+.5*(prev.rate+rate)*dt
            yaw=predicted+.40*angle(m.heading-predicted)
            distance=.5*(prev.speed+v)*dt
            mid=.5*(prev.yaw+yaw)
            x=prev.x+distance*sin(mid)
            y=prev.y+distance*cos(mid)
        else:
            yaw=m.heading
            x=y=0.
        self.last=Ego(m.seq,x,y,yaw,v,rate,self.a_long,curvature,dr,m.steer,m.lateral)
        return self.last

class EgoClock:
    """Consume packets once through the requested exposure, no lookahead."""
    def __init__(self, packets, start, **options):
        self.start=int(start)
        self.packets=iter(packets)
        past=[]
        for m in self.packets:
            if m.seq>=start:
                if m.seq!=start:
                    raise ValueError("first exposure missing")
                self.first=m
                break
            past.append(m)
        else:
            raise ValueError("no telemetry for first exposure")
        self.gain=curvature_gain(past,start,options.get("rate",36.))
        self.observer=Observer(self.gain,**options)
        self.current=None
        self.used=len(past)
        for m in past[-12:]:
            if self.observer.last and self.observer.last.seq+1!=m.seq:
                self.observer=Observer(self.gain,**options)
            if past[-1].seq==start-1:
                self.observer.step(m)

    def advance(self, seq):
        if self.current is None:
            if seq!=self.start:
                raise ValueError("first exposure mismatch")
            self.current=self.observer.step(self.first)
        if seq<self.current.seq:
            raise ValueError("backwards telemetry clock")
        while self.current.seq<seq:
            m=next(self.packets,None)
            if m is None:
                raise ValueError("telemetry ended before requested exposure")
            self.current=self.observer.step(m)
        return self.current

    @classmethod
    def recording(cls, sequences, path=DATA, *, clip='clip_00', **options):
        start=int(sequences[0])
        return cls(telemetry(start-360,int(sequences[-1]),path,clip=clip),start,**options)


def paint_groups(packet, masks):
    """Match paint to the exact detection; not a new identity source."""
    groups={}
    if masks is None:
        return groups
    for c,items in packet["image_tracks"].items():
        if len(items)!=len(masks[c]):
            raise ValueError("paint and detection count mismatch")
        for item,d in zip(items,masks[c]):
            tid=item.get("track_id")
            if tid is None or d.get("paint") is None:
                continue
            rgb=np.asarray(d["paint"],dtype=float)
            if rgb.shape==(3,) and np.isfinite(rgb).all():
                groups.setdefault(tid,[]).append(rgb)
    return groups



class DynamicsFilter(VehicleFilter):
    """Same 3D observations as the forward tracker, in a sensor-derived frame.

    New history segments preserve the raw association for honest replay.
    They do not inherit velocity from the rejected predecessor.
    """
    def __init__(self, *, robust=True, stabilize=True, **kwargs):
        super().__init__(**kwargs)
        self.robust=robust
        self.stabilize=stabilize
        self.published={}
        self.colours={}
        self.segments={}
        self.breaks=[]

    def step(self, packet, ego, models, detections=None):
        seq=packet["seq"]
        if seq!=ego.seq or (self.last is not None and seq<=self.last):
            raise ValueError("ego and image exposure clocks do not agree")
        groups=bundle_images(packet["image_tracks"],detections)
        pose=ego.pose()
        obs={obj['id']:measure(seq,obj,groups[obj['id']],models,pose)
             for obj in self.sizes.align(packet['objects'])}
        return self.correct(seq,obs,paint_groups(packet,detections))

    def correct(self,seq,observations,paints):
        if not self.robust:
            return super().update(seq,observations)
        if self.last is not None and seq<=self.last:
            raise ValueError("non-increasing exposure time")
        if any(o.tid!=tid or o.seq!=seq for tid,o in observations.items()):
            raise ValueError("inconsistent observation")
        accepted={}
        for i,z in observations.items():
            prev=self.active.get(i)
            fresh=paints.get(i,[])
            history=self.colours.get(i,[])
            if prev and (seq-prev.observed_seq)/self.rate<=self.max_gap:
                old=prev.observation
                switch=not set(old.cameras).intersection(z.cameras)
                if switch and len(history)>=3 and len(fresh):
                    prior,cov,_=predict(prev,(seq-prev.seq)/self.rate,self.noise)
                    e=prior[:2]-z.xy
                    d2=float(e@np.linalg.solve(cov[:2,:2]+z.cov,e))
                    colour=float(np.linalg.norm(np.median(history,axis=0)-np.median(fresh,axis=0)))
                    # Reject only when position AND appearance are inconsistent.
                    if d2>16. and colour>75.:
                        # The previous emitted frame may be held by the caller.
                        self.active = dict(self.active)
                        del self.active[i]
                        self.segments[i]=self.segments.get(i,0)+1
                        self.breaks.append(dict(seq=int(seq),id=int(i),sigma=sqrt(d2),
                                                colour=colour,gap=float(np.linalg.norm(e))))
                        history=[]
                        prev=None
                if prev and (switch or old.contact!=z.contact):
                    z=replace(z,cov=z.cov*3.)
            else:
                history=[]
            self.colours[i]=(history+list(fresh))[-10:]
            accepted[i]=z
        states=super().update(seq,accepted)
        self.colours={i:h for i,h in self.colours.items() if i in states}
        self.segments={i:j for i,j in self.segments.items() if i in states}
        for t in states.values():
            if t.coast or t.count<4 or t.observation.contact:
                continue
            speed=np.linalg.norm(t.x[2:])
            if speed<=3.:
                continue
            # Soft, speed-scaled nonholonomic constraint on the velocity.
            # Do not drag already measured ground contacts sideways.
            r=rot(t.yaw)[:,0]
            sigma=2.*(1.+speed/10.)
            q=t.p[:,2:]@r
            innovation=r@q[2:]+sigma**2
            gain=q/innovation
            gain[:2]=0.
            t.x=t.x-gain*(t.x[2:]@r)
            t.p=t.p-np.outer(q,gain)-np.outer(gain,q)+np.outer(gain,gain)*innovation
        if not self.stabilize:
            return states
        return self._publish(states)

    def _publish(self, states):
        """Limit one-frame snaps without delaying the velocity estimate.

        Propagate the previous published position with the trapezoidal
        integral of velocity. Leave small innovations intact. Only part of
        a larger disagreement is carried forward, at most 15 cm. An axle
        observation gets twice the immediate correction range. The hidden
        filter always keeps its full measurement, covariance and velocity.
        """
        out={}
        for i,current in states.items():
            previous=self.published.get(i)
            if previous is None or current.count<=1:
                out[i]=current
                continue
            dt=(current.seq-previous.seq)/self.rate
            integrated=previous.x[:2]+.5*dt*(previous.x[2:]+current.x[2:])
            residual=integrated-current.x[:2]
            distance=float(np.linalg.norm(residual))
            free=.10 if current.observation.contact else .05
            if distance<=free:
                out[i]=current
                continue
            retained=min(.15, exp(-dt/.05)*(distance-free))
            x=current.x.copy()
            x[:2]+=residual*(retained/distance)
            out[i]=replace(current,x=x)
        self.published=out
        return out


def relative_output(state,ego,delay):
    """Use the exposure pose in source views and predict both cars to display time."""
    xy,yaw=state.at_time()
    shown,heading=state.at_time(delay)
    return (local_pose(shown,heading,ego.pose(delay)),local_pose(xy,yaw,ego.pose()),
            ego.relative(xy,state.x[2:])[2:].tolist())
