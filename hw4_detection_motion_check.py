"""Inspect existing replay associations and the stability of displayed car positions."""
from hw4_detection_audit import CAMS, D, timeline, detections, np, json
from hw4_detection_score import size, csv_out, match
from hw4_vehicle_motion import world_pose
from hw4_ego_dynamics import EgoClock
from export_hw4_motion import js, TARGET, load_replay, VIEW
from collections import Counter, defaultdict

def level(distance):
    return '0-20' if distance<=20 else '20-40' if distance<=40 else '40+'

def steps(rows):
    out=[]
    for j in range(1,len(rows)-1):
        left,mid,right=rows[j-1:j+2]
        for key in left.keys() & mid.keys() & right.keys():
            a,b,c=[r[key] for r in [left,mid,right]]
            d=b['radius']
            delta=c['world']-2*b['world']+a['world']
            out.append(dict(frame=j,id=key[0],segment=key[1],radius=round(d,4),band=level(d),
                            observed=int(all(o['seen'] for o in (a,b,c))),
                            step_error_m=round(float(np.linalg.norm(delta)),6),
                            speed=round(b['speed'],4),dx_world=round(float(delta[0]),4),
                            dy_world=round(float(delta[1]),4)))
    return sorted(out,key=lambda r:(r['frame'],r['id']))

def summarize(rows):
    v=[r['step_error_m'] for r in rows]
    return dict(n=len(v),ids=len({r['id'] for r in rows}),jumps25=sum(x>.25 for x in v),
                median_p95_cm=np.round(np.percentile(v,[50,95])*100,2).tolist() if v else [])

def motion_diagnostic():
    db,_,_=load_replay(VIEW)
    stored=js(TARGET)
    frames=stored['dynamics']
    seq=timeline()
    assert stored['seq']==db['seq']==seq and stored['rig']==db['rig_sha256'] and stored['source']==db['track_key']
    dom=EgoClock.recording(seq)
    rows=[]
    dimensions=defaultdict(set)
    assignments=[]
    nn=detections('n')
    compared=0
    for k,frame in enumerate(frames):
        states={}
        t=seq[k]
        body=dom.advance(t)
        dt=max(0.,k/30-(t-seq[0])/36.)
        pose=body.pose(dt)
        for item in frame:
            i,ref=item[:2]
            key=(i,item[-1])
            model=next(z['body'] for z in db['frames'][ref] if z['id']==i)
            dimensions[key].add((model['shape'],*model['size']))
            assert key not in states
            states[key]=dict(world=world_pose(item[2:5],pose)[0],radius=float(np.linalg.norm(item[2:4])),
                             seen=ref==k,speed=float(np.linalg.norm(item[7:9])))
        rows.append(states)
        for camera in CAMS:
            detections_2d=db['image_tracks'][k][camera]
            assert sorted([a['box'] for a in nn[k][camera]])==sorted([b['box'] for b in detections_2d])
            compared+=1
            for a in detections_2d:
                assignments.append(dict(frame=k,camera=camera,tracked=int(a['track_id'] is not None),
                                        large=int(size(a['box'],48,24)),standard=int(size(a['box']))))
    checks=steps(rows)
    result=dict(camera_frames=compared,id_segments=len(dimensions),raw_body_variations_before_viewer=sum(len(v)>1 for v in dimensions.values()),
                seen=sum(x['seen'] for row in rows for x in row.values()),coasting=sum(not x['seen'] for row in rows for x in row.values()))
    for band in ['0-20','20-40','40+','all']:
        sample=[q for q in checks if band in (q['band'],'all')]
        result[band]=summarize(sample)
        result[band]['observed']=summarize([q for q in sample if q['observed']])
    for name,subset in [('every_box',assignments),('large_box',[r for r in assignments if r['large']]),
                        ('tiny_box',[r for r in assignments if not r['standard']])]:
        result[name]=[sum(q['tracked'] for q in subset),len(subset)]
    print(json.dumps(result))
    csv_out(D/'motion_stability.csv',checks)
    (D/'motion_stability.json').write_text(json.dumps(result,indent=2))

def confidence_probe():
    data=detections('n_10')
    labels=json.loads((D/'sample_boxes.json').read_text('utf8'))
    score={}
    for threshold in [.1,.15,.20]:
        # Stored scores have been rounded to 3 decimals. 10% uses the full rerun.
        hits=0
        for f,images in labels.items():
            for camera,rects in zip(CAMS,images):
                boxes=[p['box'] for p in data[int(f)][camera] if p['score']>=threshold]
                hits+=len(match([b for b in rects if size(b)],boxes)[1])
        score[str(threshold)]=[hits,sum(p['score']>=threshold for a in data for c in CAMS for p in a[c])]
    print(score)
    (D/'lower_threshold.json').write_text(json.dumps(score))
if __name__=='__main__':
    motion_diagnostic()
    confidence_probe()
