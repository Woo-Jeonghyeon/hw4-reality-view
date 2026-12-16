"""Cross-replay comparison linked only by identical raw 2D observations."""
from evaluate_hw4_stability import *
def compare():
    cur,prior,tl,_=read_input()
    stable=js(TARGET.with_name('stable_vehicle_data.js'))
    old=js(TARGET)['dynamics']
    assert stable['hybrid']==cur['track_key'] and stable['source']==prior['track_key']
    print('rear',[(sum(len(k['back'])for k in t['image_tracks']),sum(o['track_id'] is not None for k in t['image_tracks']for o in k['back'])) for t in (prior,cur)])
    clock=EgoClock.recording(stable['seq'])
    def ids(frame):
        matches=defaultdict(set)
        for c,items in frame.items():
            if c=='back':continue
            for obj in items:
                if obj['track_id'] is not None:matches[(c,*obj['box'])].add(obj['track_id'])
        return {k:next(iter(v)) for k,v in matches.items() if len(v)==1}
    rows=[]
    triples=[]
    associations=Counter()
    for k,stamp in enumerate(stable['seq']):
        ego=clock.advance(stamp)
        pose=ego.pose(max(0.,k/30-(stamp-stable['seq'][0])/36.))
        a,b=[ids(t['image_tracks'][k]) for t in (prior,cur)]
        linked={(a[t],b[t]) for t in a.keys()&b.keys()}
        la,lb=[Counter(pair[j] for pair in linked) for j in (0,1)]
        prev={r[0]:r for r in old[k] if r[1]==k}
        nxt={r[0]:r for r in stable['frames'][k] if not r[12]}
        f={}
        for i,j in linked:
            if la[i]!=1 or lb[j]!=1 or i not in prev or j not in nxt:continue
            associations[i,j]+=1
            u,v=prev[i],nxt[j]
            f[i,u[-1],j,v[1]]=np.linalg.norm(u[2:4]),world_pose(u[2:5],pose)[0],world_pose(v[2:5],pose)[0]
        rows.append(f)
        if k<2:continue
        x,y,z=rows[-3:]
        for key in x.keys()&y.keys()&z.keys():
            triples.append((y[key][0],*[float(np.linalg.norm(z[key][j]-2*y[key][j]+x[key][j]))for j in (1,2)],k-1,*key))
    report=bins(triples)
    examples={f'{i}/{j}':n for (i,j),n in associations.items()if j in (31,233,530,10)}
    print('matched',report)
    print('cases',examples)
    print('events',[(k,r[14],r[0])for k,fr in enumerate(stable['frames'])for r in fr if r[14]=='handoff'])
    print('pickup',[(k,r[13])for k,fr in enumerate(stable['frames'])for r in fr if r[0]==31 and k in (37,67,68)])
    write_csv(S/'matched.csv','range_m old_m new_m frame old_id old_segment new_id new_segment',triples)
    (S/'matched.json').write_text(json.dumps(dict(scores=report,cases=examples),indent=2))
if __name__=='__main__':compare()
