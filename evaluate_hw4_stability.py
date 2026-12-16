"""Run a forward-only vehicle experiment on saved synchronized detections.

The optional local cache contains only per-exposure observations. It is intended
for comparing estimators with identical measurements, not for production use.
"""
from collections import defaultdict, Counter
from pathlib import Path
import argparse
import gzip
import json
import csv
import numpy as np
from hw4_stable_vehicles import BodyLedger
from hw4_vehicle_motion import measure, bundle_images, angle, rot, world_pose
from hw4_ego_dynamics import DynamicsFilter, EgoClock, paint_groups, relative_output
from hw4_hybrid_observations import S, CALIBRATION, recording_key, SHA, CAMS, timeline, hashlib
from export_hw4_motion import load_replay, VIEW, js, TARGET

def read_input():
    with gzip.open(S/'tracks.gz','rt') as fp:db=json.load(fp)
    orig,tl,models=load_replay(VIEW)
    assert db['seq']==orig['seq']==timeline()
    assert db['rig_sha256']==orig['rig_sha256']
    assert db['track_key']==recording_key(db['frames'])
    return db,orig,tl,models

def gather(db,models):
    from time import perf_counter
    seqs=db['seq']
    clock=EgoClock.recording(seqs)
    ref=DynamicsFilter()
    bodies=BodyLedger()
    results=[]
    start=perf_counter()
    with gzip.open(S/'hybrid.gz','rt') as fp:
        assert json.loads(next(fp))['weights']=={c:SHA['m' if c=='back' else 'n'] for c in CAMS}
        for k,seq in enumerate(seqs):
            stamp,masks=json.loads(next(fp))
            assert stamp==seq
            packet=dict(seq=seq,objects=db['frames'][k],image_tracks=db['image_tracks'][k])
            ego=clock.advance(seq)
            refs=ref.step(packet,ego,models,masks)
            reference={i:(v,ref.segments.get(i,0)) for i,v in refs.items() if v.show}
            groups=bundle_images(packet['image_tracks'],masks)
            paints=paint_groups(packet,masks)
            bodies.update_images(packet)
            measurements={}
            for obj in packet['objects']:
                i=obj['id']
                seg=ref.segments.get(i,0)
                item=bodies.choose((i,seg),seq,obj,groups[i],paints.get(i,[]))
                body=item or obj['body']
                z=measure(seq,{**obj,'body':body},groups[i],models,ego.pose())
                measurements[i]=dict(obs=z,body=item,segment=seg,delay=bodies.delay.get((i,seg)),
                                     paints=paints.get(i,[]),views=[(c,d['box'],d['score']) for c,d,_ in groups[i]])
            bodies.expire(seq)
            results.append((ego,measurements,reference))
            if k%100==0:print('prepare',k,round(perf_counter()-start,1),flush=True)
    print('Breaks',ref.breaks,'frames',len(results),'seconds',round(perf_counter()-start,2))
    return results

def setup(rebuild=False):
    import pickle
    db,orig,tl,models=read_input()
    cached=S/'measures.bin'
    with (S/'hybrid.gz').open('rb') as fp:
        signature=(db['track_key'],db['rig_sha256'],hashlib.sha256(fp.read()).hexdigest(),tuple(db['seq']))
    if rebuild or not cached.exists():
        data=gather(db,models)
        with cached.with_suffix('.part').open('wb') as f:pickle.dump((signature,data),f,protocol=5)
        cached.with_suffix('.part').replace(cached)
    else:
        with cached.open('rb') as f:key,data=pickle.load(f)
        if key!=signature:raise RuntimeError('Rebuild cached observations')
    return db,orig,tl,models,data

def run(data,**options):
    from hw4_stable_vehicles import Stabilizer
    tracker=Stabilizer(**options)
    rows=[]
    for ego,ms,_ in data:rows.append(tracker.step(ego,ms))
    return rows,tracker.stats

def summary(v):
    return [len(v),int(sum(x>.25 for x in v)),*np.round(np.percentile(v,[50,95])*100,3).tolist()] if v else [0,0,None,None]

def bins(pairs):
    return {name:[summary([r[j] for r in sub]) for j in (1,2)]
            for name,sub in [('all',pairs),('near',[r for r in pairs if r[0]<=20]),
                             ('mid',[r for r in pairs if 20<r[0]<=40]),('far',[r for r in pairs if r[0]>40])]}

def band_compare(data,results):
    all_rows=[]
    gaps=[]
    triple=[]
    for k,((ego,ms,baseline),updated) in enumerate(zip(data,results)):
        frame={}
        for i,rec in updated.items():
            if i not in baseline:continue
            ref,segment=baseline[i]
            if segment!=rec.segment:continue
            dt=max(0.,k/30-(ego.seq-data[0][0].seq)/36)
            frame[(i,segment)]=(ref.observation.radius,ref.at_time(dt)[0],rec.state.at_time(dt)[0],rec.event,k)
        all_rows.append(frame)
        if k<2:continue
        a,b,c=all_rows[-3:]
        for key in a.keys()&b.keys()&c.keys():
            row=(b[key][0],*[float(np.linalg.norm(c[key][j]-2*b[key][j]+a[key][j])) for j in (1,2)],k-1,*key)
            triple.append(row)
            if any(x[key][3] in ('handoff','return','predict') for x in (a,b,c)):gaps.append(row)
    return dict(common=bins(triple),handoff=bins(gaps)),triple

def projected(state,ego,dt,model):
    from hw4_vehicle_motion import local_pose
    from hw4_frame_tracking import box_points,project
    view=local_pose(*state.at_time(dt),ego.pose(dt))
    pts=box_points(view[:2],rot(view[2]).T,*state.observation.size)
    uv,z=project(model,pts)
    if z.min()<=.3:return None
    return np.array([(uv[:,0].min()+uv[:,0].max())*.5,uv[:,1].max()])

def forecast(data,results,models,horizon):
    pairs=[]
    for k in range(horizon,len(data)):
        ego,_,old=data[k-horizon]
        now,ms,_=data[k]
        dt=(now.seq-ego.seq)/36.
        for i,rec in results[k-horizon].items():
            if i not in old or i not in ms or rec.segment!=ms[i]['segment']:continue
            for cam,box,score in ms[i]['views']:
                l,t,r,b=box
                if l<3 or t<3 or r>637 or b>413:continue
                a=projected(old[i][0],ego,dt,models[cam])
                b2=projected(rec.state,ego,dt,models[cam])
                if a is None or b2 is None:continue
                obs=np.array([.5*(l+r),b])
                pairs.append((ms[i]['obs'].radius,float(np.linalg.norm(a-obs)),float(np.linalg.norm(b2-obs)),k,i,cam,rec.status))
    def pix(values):
        if not values:return [0]
        x=np.asarray([v[1:3] for v in values])
        return [len(values),*np.round(np.percentile(x,[50,95],axis=0).ravel(),3).tolist()]
    return {name:pix(vals) for name,vals in [('all',pairs),('near',[r for r in pairs if r[0]<=20]),
                                           ('mid',[r for r in pairs if 20<r[0]<=40]),('far',[r for r in pairs if r[0]>40]),
                                           ('stopped',[r for r in pairs if r[-1]=='stopped'])]},pairs

def summarize(data,outputs,models,options=None):
    status=Counter()
    shell=defaultdict(set)
    named=defaultdict(Counter)
    coast=Counter()
    counts=Counter()
    for (ego,ms,ref),frame in zip(data,outputs):
        for i,d in frame.items():
            assert d.body['lock']<=ego.seq
            counts['seen' if not d.state.coast else 'predict']+=1
            status[d.status]+=1
            named[i][d.status]+=1
            shell[(i,d.segment)].add(json.dumps(d.body,sort_keys=True))
            if d.state.coast:coast[i]+=1
    assert all(len(v)==1 for v in shell.values())
    report,triple=band_compare(data,outputs)
    report.update(status=status,segments=len(shell),counts=counts,body_changes=0,coast=coast,by_id=named)
    print('Summary',len(shell),dict(counts),dict(status),flush=True)
    print('Common',report['common'],flush=True)
    print('Transfer',report['handoff']['all'],flush=True)
    details={}
    for h in [0,6]:
        scores,details[h]=forecast(data,outputs,models,h)
        print('Projection',h,scores,flush=True)
        report['projection'+str(h)]=scores
    return report,triple,details

def pack_surfaces(rows,objects,original,bodies,models):
    """One contemporaneous projection per observed vehicle, aligned with rows.

    Raw 26n and mixed-model runs have different IDs. Share only pixel-identical
    patches from this exposure, never the old vehicle's geometry or track ID.
    """
    from hw4_vehicle_appearance import surface_projection
    measured={o['id']:o['body'].get('photo') for o in objects}
    pixels={(tuple(f['size']),f['rgba']):o['id'] for o in original
            if (f:=o['body'].get('photo'))}
    by_lens={(float(m[0]),float(m[5])):m for m in models.values()}
    if len(by_lens)!=len(models):
        raise ValueError('Lens parameters do not uniquely identify this rig')
    patches=[]
    for row in rows:
        tid,segment=row[:2]
        photo=None if row[12] else measured.get(tid)
        if not photo:
            patches.append(None)
            continue
        model=by_lens[tuple(photo['lens'])]
        x,y,theta=row[5:8]
        l,t,w,h=photo['rect']
        size=bodies[f'{tid}/{segment}']['size']
        proj=surface_projection(np.array([l,t,l+w,t+h]),model,np.array([x,y]),rot(theta).T,size)
        if proj is not None:
            proj['size']=photo['size']
            old_id=pixels.get((tuple(photo['size']),photo['rgba']))
            if old_id is None:
                proj['rgba']=photo['rgba']
            else:
                proj['ref']=old_id
        patches.append(proj)
    return patches


def attach_surfaces(doc,db,orig,models):
    if (doc['seq']!=db['seq'] or doc['seq']!=orig['seq']
            or doc['source']!=orig['track_key'] or doc['hybrid']!=db['track_key']
            or doc['rig']!=db['rig_sha256'] or doc['rig']!=orig['rig_sha256']):
        raise ValueError('Vehicle frames, calibration, or exposure times differ')
    doc['surfaces']=[pack_surfaces(rows,db['frames'][k],orig['frames'][k],doc['bodies'],models)
                     for k,rows in enumerate(doc['frames'])]
    doc['schema']=2


def export(tb,db,orig,data,outputs,report,tag,models):
    bodies={}
    packed=[]
    for k,((ego,ms,baseline),updates) in enumerate(zip(data,outputs)):
        dt=max(0.,k/tb['fps']-(ego.seq-db['seq'][0])/36.)
        out=[]
        for i,obj in updates.items():
            key=str(i)+'/'+str(obj.segment)
            if key not in bodies:bodies[key]=obj.body
            assert bodies[key]==obj.body
            st=obj.state
            disp,cap,relative=relative_output(st,ego,dt)
            out.append([i,obj.segment,*[round(float(x),6) for x in (*disp,*cap,*st.x[2:],*relative)],
                        int(st.coast),obj.status,obj.event,st.observed_seq,round(obj.gain,4)])
        packed.append(out)
    doc=dict(schema=1,source=orig['track_key'],hybrid=db['track_key'],rig=db['rig_sha256'],fps=tb['fps'],
             seq=db['seq'],bodies=bodies,frames=packed,detectors={c:('m' if c=='back' else 'n') for c in CAMS})
    attach_surfaces(doc,db,orig,models)
    text=json.dumps(doc,separators=(',',':'),allow_nan=False)
    out=S/(tag+'.js')
    out.write_text('window.hw4StableVehicles='+text+';',encoding='ascii')
    (S/(tag+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
    return out

def write_csv(file,header,rows):
    with file.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(header.split());w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rebuild',action='store_true')
    p.add_argument('--tag',default='trial')
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--no-hold',action='store_true')
    p.add_argument('--no-bridge',action='store_true')
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    db,orig,tl,models,data=setup(args.rebuild)
    results,stats=run(data,strength=args.strength,hold=not args.no_hold,bridge=not args.no_bridge)
    report,triple,pairs=summarize(data,results,models)
    report['stats']=stats
    report['settings']=vars(args)
    print('Events',stats,flush=True)
    tag=args.tag
    out=export(tl,db,orig,data,results,report,tag,models)
    write_csv(S/(tag+'_triples.csv'),'distance_m previous_error_m new_error_m frame id segment',triple)
    for h,v in pairs.items():
        write_csv(S/(tag+'_projection'+str(h)+'.csv'),'distance_m previous_px new_px frame id camera state',v)
    if args.publish:
        import shutil
        target=TARGET.with_name('stable_vehicle_data.js')
        tmp=target.with_suffix('.part')
        shutil.copyfile(out,tmp)
        tmp.replace(target)
if __name__=='__main__':main()
