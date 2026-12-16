"""RANSAC-style initialization of angular ridge associations, frame-independent thresholds."""
from support import *
from dataclasses import dataclass,asdict

@dataclass
class Track:
    xy: list
    source: str
    frames: list
    width: float
    sign: float
    error: float
    strength: float
    separation: float
    def xyz(self):
        return np.r_[self.xy,K[self.source][4]]

def associate(c):
    obs,ray,eye=prep(c)
    valid=(obs[:,5]>8)&(obs[:,4]<.115)
    # Adjacent features with perspective width inflation can occupy neighbouring 3-D points.
    # Candidate interval allows for several visible states on either side of the anchors.
    n=np.column_stack([ray[:,1],-ray[:,0]])
    k=obs[:,0];dt=k[None,:]-k[:,None]
    valid_pairs=(dt>=3)&(dt<=42)&valid[:,None]&valid[None,:]&(obs[:,None,6]==obs[None,:,6])
    i,j=np.where(valid_pairs)
    den=cross(ray[i],ray[j])
    base=eye[j]-eye[i]
    a=cross(base,ray[j])/den;b=cross(base,ray[i])/den
    wd=obs[i,4]*a;we=obs[j,4]*b
    compat=(a>2.6)&(b>2.6)&(a<47)&(b<47)&(wd>.033)&(we>.033)&(wd<1.1)&(we<1.1)&(np.abs(den)>.12)
    compat&=(np.maximum(wd,we)<np.minimum(wd,we)*2.8)
    i=i[compat];j=j[compat];a=a[compat]
    seeds=eye[i]+ray[i]*a[:,None]
    ok=cKDTree(T[:,:2]).query(seeds)[0]>2.55
    hypotheses=[]
    for xy,start,stop in zip(seeds[ok],i[ok],j[ok]):
        local=np.where((np.abs(k-.5*(k[start]+k[stop]))<43)&(obs[:,6]==obs[start,6]))[0]
        unit=ray[local]; normal=n[local]; o=eye[local]; src=obs[local]
        width=np.mean(np.linalg.norm(xy-eye[[start,stop]],axis=1)*obs[[start,stop],4])
        included=[]
        for loop in range(3):
            dist=np.einsum('ij,ij->i',xy-o,unit)
            lateral=np.einsum('ij,ij->i',xy-o,normal)
            widths=dist*src[:,4]
            tol=.32*np.minimum(.45,width)+.004*dist
            active=(dist>2.2)&(dist<52)&(np.abs(lateral)<tol)&(widths>width*.36)&(widths<width*2.8)
            if active.sum()<3:break
            order=np.argsort(np.where(active,abs(lateral)/np.maximum(tol,1e-5),1e6))
            keep=order[np.unique(src[order,0],return_index=True)[1]]
            keep=keep[active[keep]]
            if len(keep)<3:break
            weight=np.clip(src[keep,5],9,40)/(1+(2*lateral[keep]/tol[keep])**2)/(dist[keep]+1.)**1.0
            lhs=normal[keep]
            rhs=np.einsum('ij,ij->i',o[keep],lhs)
            h=lhs.T@(lhs*weight[:,None])
            if np.linalg.cond(h)>240:break
            xy=np.linalg.solve(h,lhs.T@(rhs*weight))
            width=np.median(widths[keep])
            if loop==2: included=keep
        if len(included)<3:continue
        use=local[included]
        error=np.abs(((xy-eye[use])*n[use]).sum(axis=1))/np.linalg.norm(xy-eye[use],axis=1)*K[c][0]
        sep=np.ptp(obs[use,3]);median=np.median(error);strength=np.median(obs[use,5])
        if not (.04<width<.78) or sep<.18 or strength<10 or median>5:continue
        if len(use)==3 and (sep<.24 or median>3 or strength<15):continue
        tr=Track(xy.tolist(),c,k[use].astype(int).tolist(),float(width),float(obs[start,6]),float(median),float(strength),float(sep))
        score=len(use)*(1+sep)*np.sqrt(strength)/(1+median*.25)
        hypotheses.append((score,tr,use))
    result=[];covered=set()
    for score,tr,use in sorted(hypotheses,key=lambda p:-p[0]):
        if len(set(use)&covered)>=max(2,len(use)-1):continue
        if any(np.linalg.norm(np.subtract(prev.xy,tr.xy))<max(prev.width,tr.width)*.7+.15 for prev in result):continue
        covered.update(use)
        result.append(tr)
    return result
if __name__=='__main__':
    for c in ('left_pillar','right_pillar','front'):
        start=time.time()
        tracks=associate(c)
        (HERE/f'{c}_tracks.json').write_text(json.dumps([asdict(tr) for tr in tracks],indent=2))
        print(c,len(tracks),'time',round(time.time()-start,2))
        for t in tracks[:35]:
            print(round(t.xy[0],2),round(t.xy[1],2),t.frames[0],t.frames[-1],len(t.frames),t.sign,'w',round(t.width,2),'err',round(t.error,1),'strength',round(t.strength,1))
