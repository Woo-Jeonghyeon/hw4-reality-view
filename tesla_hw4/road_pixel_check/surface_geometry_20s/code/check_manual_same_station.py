"""Compare a current pillar sample with the *earlier* front stripe alongside
the same world station. A straight extrapolation is a different test.
This is an audit only. No texture history enters the hand-adjusted viewer.
"""
from check_manual_alignment import *
import pickle
V=Path(__file__).parent.parent/'manual_validation'
def front_points(cam):
    if cam==RP:
        a=np.load(V/'white_observations.npz')['obs']
        a=a[a[:,1]==0]
        return a[:,0].astype(int),a[:,2:4]
    rows=[]
    for k,c,colour,uv,*_ in pickle.loads((CACHE/'lane_study'/'source_strips.pkl').read_bytes()):
        if c!='front' or colour!='yellow' or len(uv)<4:continue
        xy=ground(MODELS['front'],uv)
        dx,dy=np.ptp(xy,axis=0)
        if not (.5<=dy and dx<.30*dy):continue
        x=np.median(xy[:,0])
        if not ((cam==LR and -3.65<x<-.90) or (cam==LP and -8.8<x< -3.65)):continue
        rows.append(np.c_[np.full(len(uv),k),uv])
    a=np.vstack(rows)
    return a[:,0].astype(int),a[:,1:3]
def road(k,p):
    return (p@ROT[k].T+POSE[k,:2])@AXES.T
def pixels(k,xy):
    return apply_h((xy@AXES-POSE[k,:2])@ROT[k],G)
def med(q):
    return np.median(q,axis=0)
def work(sy,cam):
    t,uv=front_points(cam)
    g=ground(MODELS['front'],uv)
    world=(np.einsum('nij,nj->ni',ROT[t],g)+POSE[t,:2])@AXES.T
    horiz=cam==RP
    series=[]
    obs={}
    for k,r in enumerate(sy):
        if not r[cam]:continue
        f,b,adjusted=r[cam]['segments']
        t0=.5*(b[2]+b[3])
        q=np.array([t0,t0*b[0]+b[1]])
        if not horiz:q=q[::-1]
        p=np.stack([q,apply_h(q,HAND[cam].matrix())])
        site=road(k,apply_h(p,GI))
        # Restrict to original support and avoid picking best camera from the residual.
        sel=(t<k)&(np.abs(world[:,1]-site[0,1])<.40)
        if sel.sum()<3:continue
        picked=np.flatnonzero(sel)
        ticks=np.unique(t[picked])
        if len(ticks)<3:continue
        coords=np.array([med(world[picked[t[picked]==v]]) for v in ticks])
        src=np.array([med(uv[picked[t[picked]==v]]) for v in ticks])
        x=coords[:,0];y=coords[:,1]
        diff=x-med(x)
        # The spread is recorded, not used to reject difficult points.
        width=np.percentile(x,90)-np.percentile(x,10)
        lateral=site[:,0]-med(x)
        projected=pixels(k,np.c_[x,np.full(len(x),site[0,1])])
        # Evaluate the current straight line at the SAME road station in metres.
        def world_of_line(t):
            a=np.c_[t,t*f[0]+f[1]]
            return road(k,apply_h(a if horiz else a[:,::-1],GI))
        a,z=world_of_line(np.array(f[2:4]))
        if abs(a[1]-z[1])<.15:continue
        slope=(a[0]-z[0])/(a[1]-z[1])
        ext=site[:,0]-a[0]-(site[:,1]-a[1])*slope
        series.append([k,SEQ[k],site[0,1],len(ticks),ticks[0],ticks[-1],*lateral,*ext,width,
                       a[1],z[1],site[1,1]-site[0,1]])
        if k in [60,112,217,350,497,521,566,590]:
            obs[int(k)]=dict(samples=np.c_[ticks,src,coords].tolist(),sensor=project(MODELS[cam],
               np.c_[apply_h(p[:1],GI),np.zeros(1)])[0][0].tolist(),
               site=site.tolist(),label=cam,front_now=[a.tolist(),z.tolist()])
    e=np.array(series)
    out={'cases':obs}
    if len(e):
        header='k,seq,station,n,first,last,hist0,hist1,ext0,ext1,spread10_90,station_a,station_b,offset_station'
        np.savetxt(D/f'ground_station_{cam}.csv',e,header=header,fmt='%.6f',delimiter=',')
        for l,h in [(0,600),(0,150),(150,300),(300,450),(450,600)]:
            a=e[(e[:,0]>=l)&(e[:,0]<h)]
            if len(a):
                out[f'{l}-{h}']=dict(n=len(a),abs_med_cm=med(abs(a[:,6:11])*100).round(1).tolist(),
                    p90_cm=np.percentile(abs(a[:,6:11])*100,90,axis=0).round(1).tolist())
        print(cam,out['0-600'])
        for k in [60,112,521,566]:
            if k in obs:print(k,e[e[:,0]==k,2:].round(3).ravel().tolist())
    return out

def main():
    sy=json.loads((D/'before_after.json').read_text())['rows']
    summary={c:work(sy,c) for c in KEYS}
    (D/'same_station.json').write_text(json.dumps(summary))
if __name__=='__main__':main()
