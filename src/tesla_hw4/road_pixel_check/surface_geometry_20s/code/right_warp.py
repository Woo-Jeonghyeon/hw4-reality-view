"""Residual correction in metric, camera-registered road samples only."""
from right_correspondence import matched,strokes
from right_marks import marks
from right_road import *
from clip import POSE,ROT
from collections import deque,Counter


def agree(dx,d0,d1,da):
    return bool(abs(dx)<.24 and max(abs(d0),abs(d1))<.61 and abs(d1-d0)<.58 and abs(da)<.175)


def history(m,k,window=82):
    # dX,dY estimate at a five-metre longer look-ahead than the best nearby view.
    # Use only endpoint-verified pairs from earlier times. A single frame may
    # supply many pairs, so cap its influence at one vote per distance band.
    past=m[(m[:,0]<=k)&(m[:,0]>k-window)]
    out=np.zeros((4,2))
    for typ in (0,1):
        for camera in (1,0):
            f=past[(past[:,2]==camera)&(past[:,3]==typ)]
            if camera==1:f=f[(f[:,4]>4.45)&(f[:,4]<9.5)]
            else:f=f[(f[:,4]>13.)&(f[:,4]<21.)]
            if not typ:
                f=f[(abs(f[:,9]-f[:,10])<.78)&(abs(f[:,8])<.21)]
            if len(f)<5:continue
            scales=5./(f[:,4:5]-2.) if camera else 1.
            z=f[:,6:8]*scales
            if camera and not typ:
                z=np.clip(z,[-.36,-1.35],[.36,.13])
            idx,starts=np.unique(f[:,0],return_index=True)
            if len(idx)<4:continue
            votes=np.array([np.median(p,axis=0) for p in np.split(z,starts[1:])])
            med=np.median(votes,axis=0)
            mad=np.median(abs(votes-med),axis=0)
            gain=min(1.,len(idx)/10.)*np.minimum(1.,[.17,.37]/np.maximum(.002,mad))
            out[typ+2*(1-camera)]=med*gain
    return out


def predicted_corrections():
    pairs=matched()
    detected=marks()
    estimates=np.zeros((len(SEQ),9))
    counts=Counter()
    buffer=deque()
    width=None
    last_seen=-99
    last=np.zeros((4,2))
    with source_clock(True):
        for k in frame_split()[0]:
            while buffer and k-buffer[0][0]>63:buffer.popleft()
            f=history(pairs,k)
            # Limit frame-to-frame variation of the photo warp in space.
            f=last+np.clip(f-last,[-.022,-.068],[.022,.068])
            last=f
            front=strokes(k,detected[k][0],0)
            side=strokes(k,detected[k][1],1)
            active=[]
            for w,angle in side[1]:
                q=local_from_world(k,w)
                if q[:,1].max()<1.0 or q[:,1].min()>9.6:continue
                mid=float(np.interp(3.5,q[:,1],q[:,0]))
                active.append((mid,np.ptp(q[:,1])))
            if active:
                # Prefer the innermost regular edge over a gutter beyond it.
                xedge=min(a for a,_ in active)
                if width is None or k-last_seen>13:width=xedge
                else:width+=np.clip(xedge-width,-.13,.13)*.62
                last_seen=k
            if width is None or k-last_seen>12:width=7.6
            # A past front mark may refine the side view only where its two
            # endpoints, direction and centre converge. Do not fuse RGB layers.
            votes=[];edgevotes=[]
            for pt,y,x,a,length,start,end in side[0]:
                if not 2.1<y<10.:continue
                target=f[0]*max(0.,(y-2.)/5.)
                d=[]
                for j,record in buffer:
                    best=None
                    for m,u,v,b,L,first,final in record[0]:
                        if u<11. or abs(L-length)>.74:continue
                        corr=f[2]@ROT[j].T
                        dx,dy=(m+corr-pt)@ROT[k]-target
                        da=a-b
                        s0=((first+corr-start)@ROT[k])[1]-target[1]
                        s1=((final+corr-end)@ROT[k])[1]-target[1]
                        if not agree(dx,s0,s1,da):continue
                        score=abs(dx)+.36*abs(dy)+abs(da)
                        if best is None or score<best[0]:best=(score,dx,dy)
                    if best:d.append(best[1:])
                counts['dash_candidates']+=1
                if len(d)>=2:
                    counts['front_matched']+=1
                    votes.extend(d)
            for w,a in side[1]:
                here=local_from_world(k,w)
                if here[0,1]>7. or here[-1,1]<4.:continue
                ref=here[(here[:,1]>3.)&(here[:,1]<8.)][::3]
                if len(ref)<4:continue
                ref=ref.copy()
                ref[:,0]+=f[1,0]*np.maximum(0.,(ref[:,1]-2.)/5.)
                for j,prev in buffer:
                    for line,b in prev[1]:
                        if abs(a-b)>.16:continue
                        q=local_from_world(k,line+f[3]@ROT[j].T)
                        ok=(ref[:,1]>q[0,1])&(ref[:,1]<q[-1,1])
                        if ok.sum()<3:continue
                        dx=np.interp(ref[ok,1],q[:,1],q[:,0])-ref[ok,0]
                        if abs(np.median(dx))<.22 and np.median(abs(dx-np.median(dx)))<.06:
                            edgevotes.append(float(np.median(dx)))
            buffer.append((k,front))
            estimates[k,0]=width
            estimates[k,1:5]=f[:2].ravel()
            if votes:
                estimates[k,5:7]=np.clip(np.median(votes,0),[-.12,-.28],[.12,.28])*.25
            if len(edgevotes)>=2:
                estimates[k,7]=np.clip(np.median(edgevotes),-.11,.11)*.25
                counts['front_edge_frames']+=1
            estimates[k,8]=len(votes)
    print(dict(counts),flush=True)
    return estimates


def corrections(rebuild=False):
    dest=RDIR/'corrections.npy'
    if not dest.is_file() or rebuild:np.save(dest,predicted_corrections())
    return np.load(dest)


def sample_warp(x,y,row,gain=1.,front_weight=1.,lateral_gain=None):
    edge,dx,dy,sx,sy,fx,fy,fs,_=row
    t=np.clip((x-(edge-2.15))/1.65,0.,1.)
    t=t*t*(3.-2.*t)
    # Dash timing constrains displacements along the lane. A continuous
    # edge has no identifiable endpoint and gives lateral evidence only.
    warp=np.clip(dy/5.*gain,-.235,.025)
    v=(y-2.-front_weight*fy*(1.-t))/(1.+warp)+2.
    extent=np.clip((v-2.)/5.,-.18,1.6)
    u=x-((1.-t)*dx+t*sx)*extent*(gain if lateral_gain is None else lateral_gain)-front_weight*((1.-t)*fx+t*fs)
    return u,v


if __name__=='__main__':
    a=corrections(True)
    print(np.round(a[::60],3))
