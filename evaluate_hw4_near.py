"""Replay near-car observations against the exact last stable 20 s baseline."""
import argparse
import gzip
import json
from collections import defaultdict

import cv2
import numpy as np
from evaluate_hw4_stability import S, CAMS, setup, run, summarize, export, write_csv, VIEW
from hw4_vehicle_motion import bundle_images,local_pose,rot
from hw4_frame_tracking import project
from hw4_near_vehicles import NearTracker,features,full_box

def red_end(im,box,poly):
    """Side-view tail-lamp cue. Negative means red on left, positive on right."""
    l,t,r,b=map(int,box)
    w,h=r-l,b-t
    if w<60 or h<24 or w<1.25*h or poly is None:return 0
    import cv2
    tile=im[t:b,l:r]
    mask=np.zeros((h,w),np.uint8)
    cv2.fillPoly(mask,[(np.asarray(poly)-[l,t]).astype(np.int32)],1)
    blue,green,red=cv2.split(tile.astype(np.int16))
    bright=(red>65)&(red>green*1.24)&(red>green+18)&(red>blue*1.06)&(mask>0)
    ix=np.where(bright[int(.15*h):int(.7*h)])[1]
    if len(ix)>w*h*.08 or len(ix)<max(5,.001*w*h):return 0
    a=np.sum(ix<.22*w)
    b=np.sum(ix>.78*w)
    if max(a,b)<.68*len(ix):return 0
    return float(np.clip((b-a)/(.008*w*h),-1.,1.))

def direction_consensus(data,outputs,votes,models):
    """Optional *offline* end assignment. Never used for the causal poses.

    Require persistent isolated red near a physical end across separate
    exposures. A red area alone is not a reliable front/back label.
    """
    from collections import defaultdict
    valid=defaultdict(dict)
    for i,entries in votes.items():
        for k,c,v,box in entries:
            if abs(v)<.15 or i not in outputs[k] or not full_box(box):continue
            d=outputs[k][i];st=d.state
            if st.coast or d.body.get('shape') not in ('round','pickup'):continue
            w,l,h=st.observation.size
            p=local_pose(st.x[:2],st.yaw,data[k][0].pose())
            if np.linalg.norm(p[:2])>22:continue
            direction=rot(p[2])[:,1]
            centres=np.array(p[:2])+np.array([[-.46*l],[.46*l]])*direction
            uv,_=project(models[c],np.column_stack((centres,np.full(2,h*.57))))
            span=uv[0,0]-uv[1,0]
            if abs(span)<.48*(box[2]-box[0]):continue
            key=i,d.segment
            score=float(np.sign(span)*v)
            if abs(valid[key].get(k,0))<abs(score):valid[key][k]=score
    return {key:list(ticks.values())for key,ticks in valid.items()}

def reverse_keys(cues):
    return {key for key,seq in cues.items() if len(seq)>=4 and sum(seq)<-1.
            and sum(v<0 for v in seq)>=.9*len(seq)}


def replay(data,baseline,db,models):
    """One pass. Only the separate heading review pools observations later."""
    handle=cv2.VideoCapture(str(VIEW/'fixed_calibration/joint_fit/detector_inputs.mp4'))
    tracker=NearTracker()
    rows=[]
    votes=defaultdict(list)
    try:
        with gzip.open(S/'hybrid.gz','rt') as fp:
            next(fp)
            for k,((ego,ms,_),frame) in enumerate(zip(data,baseline)):
                stamp,masks=json.loads(next(fp))
                ok,im=handle.read()
                if stamp!=ego.seq or not ok or im.shape!=(832,1920,3):
                    raise ValueError('Missing or misaligned exposure')
                groups=bundle_images(db['image_tracks'][k],masks)
                obs={i:features(ego,m,groups[i],models)for i,m in ms.items()
                     if m['body'] and m['obs'].radius<=28.}
                rows.append(tracker.step(ego,ms,frame,obs))
                for i in obs:
                    for c,o,poly in groups[i]:
                        j=CAMS.index(c)
                        y,x=j//3*416,j%3*640
                        v=red_end(im[y:y+416,x:x+640],o['box'],poly)
                        if v:votes[i].append((k,c,v,o['box']))
                if k%100==0:print('Exposure',k,flush=True)
    finally:
        handle.release()
    return rows,votes


def pair(data,baseline):
    return [(e,m,{i:(d.state,d.segment)for i,d in frame.items()})
            for (e,m,_),frame in zip(data,baseline)]


def save(db,orig,tl,models,data,baseline,rows,votes,tag):
    assert len(data)==len(baseline)==len(rows)==len(db['seq'])
    for old,new in zip(baseline,rows):
        assert old.keys()==new.keys()
        assert all(a.body==new[i].body and a.segment==new[i].segment and
                   a.state.coast==new[i].state.coast for i,a in old.items())
    ref=pair(data,baseline)
    report,triple,details=summarize(ref,rows,models)
    votes=direction_consensus(ref,rows,votes,models)
    flips=sorted('/'.join(map(str,key))for key in reverse_keys(votes))
    report['offline_reverse']=flips
    report['offline_votes']={'/'.join(map(str,k)):v for k,v in votes.items()}
    for h,records in details.items():
        write_csv(S/f'{tag}_projection{h}.csv','distance_m previous_px new_px frame id camera state',records)
    write_csv(S/f'{tag}_triples.csv','distance_m previous_m new_m frame id segment',triple)
    out=export(tl,db,orig,data,rows,report,tag,models)
    doc=json.loads(out.read_text('ascii').split('=',1)[1][:-1])
    # Front/back is an explicitly offline optional review. The causal track
    # and its source-oriented texture parameters always remain unchanged.
    doc['reverseOffline']=flips
    out.write_text('window.hw4NearVehicles='+json.dumps(doc,separators=(',',':'),allow_nan=False)+';',encoding='ascii')
    print('Saved',out,'offline headings',flips,flush=True)
    return report



def publish(out,folder):
    """Fail closed if a cached result belongs to a different baseline."""
    def decode(path):
        return json.loads(path.read_text('ascii').split('=',1)[1][:-1])
    old=decode(folder/'stable_vehicle_data.js')
    new=decode(out)
    if any(old[k]!=new[k]for k in ('fps','rig','hybrid','source','seq','bodies')):
        raise ValueError('Rebuild the matching body-locked baseline first')
    def ids(d):
        return [[r[:2]+[r[12]]for r in frame]for frame in d['frames']]
    if ids(old)!=ids(new):
        raise ValueError('Mismatched identities or prediction policy')
    target=folder/'near_vehicle_data.js'
    tmp=target.with_suffix('.part')
    tmp.write_bytes(out.read_bytes())
    tmp.replace(target)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='near')
    p.add_argument('--rebuild',action='store_true')
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    if not args.tag.startswith('near') or not args.tag.replace('_','').isalnum():
        p.error('Select a near... tag, using letters, digits and underscores')
    db,orig,tl,models,data=setup(args.rebuild)
    base,_=run(data)
    rows,votes=replay(data,base,db,models)
    save(db,orig,tl,models,data,base,rows,votes,args.tag)
    if args.publish:
        publish(S/(args.tag+'.js'),VIEW/'fixed_calibration/joint_fit')
