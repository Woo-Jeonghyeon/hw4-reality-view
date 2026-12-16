"""Previously matched left dashed-lane endpoints and reflectors.
No rendered guide, corrected camera crop, or station interpolation in this test.
"""
from check_manual_alignment import *
import csv
V=Path(__file__).parent.parent/'manual_validation'

def evaluate():
    rows=list(csv.DictReader((V/'left_late.csv').open()))
    data=[]
    for name in sorted(set(r['name'] for r in rows)):
        positions=[]
        for cam in ['front',LR]:
            selected=sorted([r for r in rows if r['name']==name and r['cam']==cam],key=lambda r:float(r['k']))
            if not len(selected):break
            t=np.array([int(float(r['k'])) for r in selected])
            uv=np.array([[float(r['u']),float(r['v'])] for r in selected])
            pos=to_road(cam,t,uv,[{cam:Adjust()},{cam:HAND.get(cam,Adjust())}])
            positions.append((t,pos))
        if len(positions)!=2:continue
        (k,f),(j,r)=positions
        delta=np.median(r,axis=1)-np.median(f,axis=1)
        near=r[:,0]-f[:,-1]
        change=f[0,-1]-f[0,0]
        data.append(dict(tag=name,n=[len(k),len(j)],time=[k[0],k[-1],j[0],j[-1]],
            median_cm=delta*100,nearest_cm=near*100,front_drift_cm=change*100,
            travel_m=(POSE[k[-1],:2]-POSE[k[0],:2])@AXES[1]))
    rep={}
    for pre in ['dash','dot']:
        rows=[r for r in data if r['tag'].startswith(pre)]
        def stat(name):
            a=np.asarray([r[name] for r in rows])
            return np.median(abs(a),axis=0).round(2).tolist()
        rep[pre]=dict(n=len(rows),abs={n:stat(n) for n in ['median_cm','nearest_cm','front_drift_cm','travel_m']},
                      front_drift_signed_cm=np.median([r['front_drift_cm'] for r in rows],axis=0).round(2).tolist())
        print(pre,rep[pre])
    obj=dict(aggregate=rep,points=data)
    (D/'late_evidence.json').write_text(json.dumps(obj,default=lambda a:a.tolist()))
    return obj
if __name__=='__main__':evaluate()
