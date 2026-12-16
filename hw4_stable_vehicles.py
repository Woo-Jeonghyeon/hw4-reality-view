"""Causal body selection, stationary evidence and transition-aware position estimates.

A measurement is a view at one exposure. An identity belongs to a physical
track segment, not to a detection box. No camera IDs or times are special cases.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from math import sqrt, exp, pi, atan2
import numpy as np
from hw4_vehicle_motion import angle, rot, predict, bundle_images, measure
from hw4_ego_dynamics import DynamicsFilter, paint_groups, relative_output
from hw4_vehicle_appearance import PRIOR, TEMPLATES

PRIORS={2:(1.85,4.6,1.55),3:(.8,2.2,1.4),5:(2.5,10.,3.2),7:(2.4,6.8,3.0)}

class BodyLedger:
    """Use 2D history before the first 3D observation. Lock once per confirmed ID."""
    def __init__(self):
        self.image_votes={}
        self.pending={}
        self.locked={}
        self.last={}
        self.delay={}

    def update_images(self,packet):
        seq=packet['seq']
        for cam,rows in packet['image_tracks'].items():
            for row in rows:
                key=(cam,row['id'])
                votes=self.image_votes.setdefault(key,deque(maxlen=6))
                if votes and seq-votes[-1][0]>9:votes.clear()
                l,t,r,b=row['box']
                # A sliver entering at an image edge has little class evidence.
                weight=row['score']*min(1.,sqrt((r-l)*(b-t)/3600.))
                if min(l,640-r,t,416-b)<3:weight*=.28
                votes.append((seq,row['cls'],weight))
        self.image_votes={k:v for k,v in self.image_votes.items() if seq-v[-1][0]<=9}

    def choose(self,key,seq,obj,views,paints):
        self.last[key]=seq
        if key in self.locked:return self.locked[key]
        q=self.pending.setdefault(key,[])
        b=obj['body']
        votes=Counter()
        times=set()
        for cam,d,_ in views:
            for ts,kind,weight in self.image_votes.get((cam,d['id']),()):
                times.add(ts)
                votes[kind]+=weight
        votes[obj['cls']]+=.12
        shape=b.get('shape')
        whole=any(l>=3 and r<638 and t>=3 and bot<413 for _,det,_ in views
                  for l,t,r,bot in [det['box']])
        q.append((seq,votes.most_common(1)[0][0],shape,b['paint'],paints,whole))
        # Each vote already aggregates recent 2D detections. Do not double
        # count the first frame by averaging overlapping windows again.
        kind=q[-1][1]
        # The upstream profile classifier requires three consistent side masks.
        # Give it a short window before falling back to a generic truck.
        if len(times)<2 and len(q)<2:return None
        if kind==7 and shape not in ('pickup','cargo'):
            if sum(row[-1] for row in q)<5 and seq-q[0][0]<.30*36:return None
        if kind==7 and shape in ('pickup','cargo'):
            size=TEMPLATES[shape][:3]
        else:
            shape='round' if kind==2 else None
            size=PRIORS[kind]
        # Prefer object colour measured above the tyres. Fall back to the mask median.
        samples=[rgb for _,_,_,rgb,_,_ in q if not np.allclose(rgb,.4)]
        if not samples:
            samples=[np.clip(np.asarray(rgb)[::-1]*1.15/255,.04,.97) for *_,px,_ in q for rgb in px]
        paint=np.median(samples,axis=0) if samples else np.full(3,.4)
        roof=np.asarray(PRIOR)*size[2]/max(PRIOR)
        info=dict(cls=kind,shape=shape,size=list(size),roof=roof.round(5).tolist(),
                  paint=np.asarray(paint).round(4).tolist(),lock=int(seq))
        self.locked[key]=info
        self.delay[key]=seq-q[0][0]
        del self.pending[key]
        return info

    def expire(self,seq):
        for key,ts in list(self.last.items()):
            if seq-ts>36:
                self.last.pop(key)
                self.pending.pop(key,None)
                self.locked.pop(key,None)
                self.delay.pop(key,None)

class MotionEvidence:
    """Classify only measured, ego-compensated track points. Coasting adds no evidence."""
    def __init__(self):
        self.history=deque(maxlen=28)
        self.label='unknown'
        self.stationary_votes=0
        self.moving_votes=0
        self.anchor=None
        self.last_decision=None

    def observe(self,z,velocity,rate=36.):
        sigma=sqrt(max(1.e-8,np.trace(z.cov)))
        while self.history and z.seq-self.history[0][0]>.82*rate:self.history.popleft()
        self.history.append((z.seq,z.xy.copy(),sigma,not z.clipped or z.contact))
        if len(self.history)<5:return
        a=self.history
        m=max(2,len(a)//4)
        first=list(a)[:m]
        last=list(a)[-m:]
        span=(np.mean([x[0] for x in last])-np.mean([x[0] for x in first]))/rate
        if span<.10:return
        head=np.median([x[1] for x in first],axis=0)
        tail=np.median([x[1] for x in last],axis=0)
        delta=tail-head
        displacement=np.linalg.norm(delta)
        speed=np.linalg.norm(velocity)
        uncertainty=np.median([x[2] for x in a])
        # Vehicle velocity starts at zero, so speed alone cannot establish rest.
        fast=(displacement>max(.56,1.65*span,.85*uncertainty)
              and speed>1.7 and delta@velocity>.52*displacement*speed)
        slow=(span>=.34 and len(a)>=10 and uncertainty<1.40
              and sum(x[3] for x in a)>=.5*len(a)
              and displacement<.17+.33*span and speed<1.25)
        self.moving_votes=self.moving_votes+1 if fast else 0
        self.stationary_votes=self.stationary_votes+1 if slow else 0
        if self.moving_votes>=2:
            self.label='moving'
            self.anchor=None
            self.last_decision=z.seq
        elif self.stationary_votes>=3:
            self.label='stopped'
            self.last_decision=z.seq
        elif self.label=='stopped' and (fast or speed>2.1 or (self.anchor is not None
                and np.linalg.norm(tail-self.anchor)>max(.55,1.3*uncertainty))):
            self.anchor=None
            self.label='unknown'
        elif self.last_decision is not None and z.seq-self.last_decision>.38*rate:
            self.label='unknown'
            self.anchor=None


@dataclass
class Display:
    state: object
    segment: int
    body: dict
    status: str
    event: str
    gain: float


class Stabilizer:
    """Causal corrections on top of the ego-aware multi-view tracker.

    Hidden state still consumes observations during a hold. A held world
    position cannot feed back and convince this classifier the car is stopped.
    """
    def __init__(self, *, strength=1., hold=True, bridge=True):
        self.tracker=DynamicsFilter()
        self.strength=strength
        self.hold=hold
        self.bridge=bridge
        self.motion={}
        self.appearance={}
        self.segment={}
        self.display={}
        self.age={}
        self.last_seen={}
        self.stats=Counter()

    def forget(self,i):
        for store in (self.tracker.active,self.tracker.published,self.tracker.colours,
                      self.tracker.segments,self.motion,self.appearance,self.segment,
                      self.display,self.age,self.last_seen):
            store.pop(i,None)

    def step(self,ego,measurements):
        seq=ego.seq
        t=self.tracker
        if t.last is not None and seq<=t.last:raise ValueError('time must increase')
        observations={}
        events={}
        for i,m in measurements.items():
            seg=m['segment']
            z=m['obs']
            if z.tid!=i or z.seq!=seq:raise ValueError('wrong measurement key')
            if i in self.segment and self.segment[i]!=seg:
                self.forget(i)
                self.stats['split']+=1
            incoming=m['body']
            if incoming is None:
                # The tentative size can move the fitted centre by metres.
                # Never turn a change of template into a velocity measurement.
                self.stats['waiting']+=1
                continue
            prev=t.active.get(i)
            old=self.appearance.setdefault(i,incoming)
            if old!=incoming:raise ValueError('body changed while ID active')
            self.segment[i]=seg
            if prev:
                z0=prev.observation
                switch=not set(z0.cameras).intersection(z.cameras)
                gap=prev.coast
                if switch or gap:
                    events[i]='handoff' if switch else 'return'
                    self.stats[events[i]]+=1
                    if self.bridge:
                        # A clipped or very uncertain first observation in a new
                        # camera should shift the prediction only gradually.
                        prior,cov,_=predict(prev,(seq-prev.seq)/t.rate,t.noise)
                        error=z.xy-prior[:2]
                        mahal=float(error@np.linalg.solve(cov[:2,:2]+z.cov,error))
                        factor=1.+min(1.,mahal/16.)+.5*float(z.clipped)
                        z=replace(z,cov=z.cov*factor)
                        self.age[i]=0
            self.last_seen[i]=seq
            self.age[i]=self.age.get(i,8)+1
            observations[i]=z
        # Split events are supplied by the colour and position check upstream.
        # Do not perform another, potentially contradictory reassignment here.
        states=t.correct(seq,observations,{})
        output={}
        active={}
        for i,est in states.items():
            z=est.observation
            prev=self.display.get(i)
            evidence=self.motion.setdefault(i,MotionEvidence())
            if not est.coast:evidence.observe(z,est.x[2:],t.rate)
            if i not in self.appearance:
                self.stats['waiting']+=int(not est.coast)
                continue
            event=events.get(i,'predict' if est.coast else 'observe')
            if prev is None or est.count==1:
                new=est
                gain=1.
            else:
                new,gain=self._advance(ego,est,prev,evidence,self.age.get(i,9))
            active[i]=new
            if not new.show:continue
            output[i]=Display(new,self.segment[i],self.appearance[i],evidence.label,event,gain)
            self.stats[event+'_shown']+=1
        self.display=active
        for i in list(self.last_seen):
            if i not in states and seq-self.last_seen[i]>t.max_gap*t.rate:self.forget(i)
        return output

    def _advance(self,ego,est,prev,evidence,age):
        dt=(est.seq-prev.seq)/self.tracker.rate
        z=est.observation
        x=est.x.copy()
        yaw=est.yaw
        old=prev.x
        if est.coast:
            x[:2]=old[:2]+old[2:]*dt
            x[2:]=old[2:]
            yaw=prev.yaw
            alpha=0.
        else:
            expected=old[:2]+.5*dt*(old[2:]+x[2:])
            delta=x[:2]-expected
            axis=z.xy-np.array((ego.x,ego.y))
            axis=axis/max(.1,np.linalg.norm(axis))
            radial=axis*float(delta@axis)
            lateral=delta-radial
            distance_factor=np.clip((z.radius-12.)/33.,0.,1.)
            # Both estimated depth sensitivity and the range matter.
            uncertainty=sqrt(max(0.,axis@z.cov@axis))
            noise_scale=distance_factor*min(1.,uncertainty/1.2)
            scale=self.strength*(.10+1.45*noise_scale)*(.85+.5*(1.-z.quality))
            if z.contact:scale*=.20
            if self.bridge and age<=3:scale+=.52*(4-age)/3.
            alpha=1./(1.+scale)
            beta=1./(1.+.18*scale)
            step=radial*alpha+lateral*beta
            # Cap only the correction, not travel during the exposure interval.
            limit=(.116+.078*(est.count<=3))*(dt*36.)**.5
            magnitude=np.linalg.norm(step)
            if magnitude>limit and self.strength>0.:
                step*=limit/magnitude
            x[:2]=expected+step
            # Residuals are never held indefinitely when a real car accelerates.
            bound=.16+.009*min(z.radius,50.)
            residual=est.x[:2]-x[:2]
            size=np.linalg.norm(residual)
            if size>bound:
                # Permit a larger correction on real turns, but do not snap to a
                # stale offset after a long occlusion or standstill.
                x[:2]+=residual/size*min(size-bound,.075*(dt*36.)**.5+.48*max(0.,size-.65))
            yaw=angle(prev.yaw+angle(est.yaw-prev.yaw)*beta)
            # Vehicle motion should be approximately along its body axis.
            # Use a soft lateral limit for short forecasts, not for measurements.
            right=rot(yaw)[:,0]
            slip=float(x[2:]@right)
            limit=1.5+.15*abs(float(x[2:]@rot(yaw)[:,1]))
            if abs(slip)>limit:
                x[2:]-=.75*(slip-np.clip(slip,-limit,limit))*right
        if self.hold and evidence.label=='stopped':
            if evidence.anchor is None:evidence.anchor=x[:2].copy()
            x[:2]=evidence.anchor
            x[2:]=0.
            yaw=prev.yaw
            alpha=0.
        return replace(est,x=x,yaw=yaw),alpha
