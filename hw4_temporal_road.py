"""Register repeated, non-collinear road-paint observations before writing the photo atlas."""
from pathlib import Path
import json
from render_hw4_fixed_scene import DEST, source_drive
from hw4_gpu_road_export import np, cv2, export_tiles, RefinedTexture
from hw4_world_photo_seams import export_viewer
from hw4_frame_tracking import Reader
from hw4_sfm_trajectory import indices
from refit_hw4_public import ground
from scipy.spatial import cKDTree

OUT=DEST/'tracked_road'

def on_ground(d,cam,s,uv):
    # Invert the same (possibly non-rigid) floor lookup used by the atlas.
    x=ground(d.road_models[cam],uv)
    valid=np.isfinite(x).all(1)&(np.linalg.norm(x,axis=1)<45)
    x[~valid]=0
    for _ in range(14):
        pred=d.floor_uv(cam,s,x)
        jac=np.stack([(d.floor_uv(cam,s,x+v)-pred)/.01 for v in ([.01,0],[0,.01])],axis=2)
        dx=(np.linalg.pinv(jac)@(uv-pred)[:,:,None])[:,:,0]
        x+=dx/np.maximum(1,np.linalg.norm(dx,axis=1,keepdims=True)/2)
    valid&=(np.linalg.norm(d.floor_uv(cam,s,x)-uv,axis=1)<.35)&(np.linalg.norm(x,axis=1)<30)
    return x@d.world_axes(s)[:2,:2].T+d.pos[s-d.first],valid

def mark(im,exclusions):
    b,g,r=im.astype('f').transpose(2,0,1)
    m=(((r+g)*.5-b>18)&(r>b+12)&(g>b+8)).astype('u1')
    m[:210]=0
    m=cv2.dilate(m,np.ones((9,9),'u1'))
    for obj in exclusions:
        cv2.fillPoly(m,[np.array(obj['poly'],'i4')],0)
    return m

def matches(images,first_mask,last_mask):
    gray=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images]
    pts=cv2.goodFeaturesToTrack(gray[0],300,.008,6,mask=first_mask,blockSize=5)
    if pts is None:return None
    orig=pts.copy();valid=np.ones(len(pts),bool)
    def flow(a,b,p):
        q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3)
        return q,ok[:,0]>0
    for a,b in zip(gray,gray[1:]):
        q,ok=flow(a,b,pts);rev,back=flow(b,a,q)
        valid&=ok&back&(np.linalg.norm(pts-rev,axis=2)[:,0]<1.)
        pts=q
    xy=np.rint(pts[:,0]).astype(int)
    valid&=(xy[:,0]>=2)&(xy[:,0]<638)&(xy[:,1]>=210)&(xy[:,1]<414)
    valid&=last_mask[np.clip(xy[:,1],0,415),np.clip(xy[:,0],0,639)]>0
    return orig[:,0][valid],pts[:,0][valid]

def field(points,models,inverse=False):
    # The affine is used only near its measured support, with a feather into the original atlas.
    result=points.copy()
    best=np.zeros(len(points))
    for model in models:
        src,dst,M=np.array(model['source']),np.array(model['target']),np.array(model['matrix'])
        anchor=dst if inverse else src
        extent=float(np.linalg.norm(dst-src,axis=1).max())
        core=1.5+extent;feather=max(1.5,2*extent)
        lo=anchor.min(0)-core-feather;hi=anchor.max(0)+core+feather
        ids=np.flatnonzero(np.all((points>=lo)&(points<=hi),axis=1))
        if not len(ids):continue
        dist=cKDTree(anchor).query(points[ids])[0]
        t=np.clip((core+feather-dist)/feather,0,1)
        weight=t*t*(3-2*t)
        take=weight>best[ids];ids=ids[take];weight=weight[take]
        if not len(ids):continue
        pred=(points[ids]-M[:,2])@np.linalg.inv(M[:,:2]).T if inverse else points[ids]@M[:,:2].T+M[:,2]
        result[ids]=points[ids]+(pred-points[ids])*weight[:,None];best[ids]=weight
    return result

def fit_clusters(src,dst,previous):
    if len(src)<5:return []
    dst=field(dst,previous)
    tree=cKDTree(src);todo=set(range(len(src)));out=[]
    while todo:
        component=set();queue=[min(todo)]
        while queue:
            i=queue.pop()
            if i not in todo:continue
            todo.remove(i);component.add(i);queue.extend(j for j in tree.query_ball_point(src[i],3.2) if j in todo)
        ids=np.array(sorted(component))
        if len(ids)<5:continue
        a,b=src[ids],dst[ids]
        # Hold out spatially distributed observations when checking the transform.
        hold=np.arange(len(a))%4==2
        # A compact corner supports translation even if its local affine is ill-conditioned.
        translation=np.median((b-a)[~hold],axis=0)
        M=np.column_stack([np.eye(2),translation])
        err=np.linalg.norm(a+translation-b,axis=1)
        affine,_=cv2.estimateAffine2D(a[~hold],b[~hold],method=cv2.RANSAC,ransacReprojThreshold=.24)
        if affine is not None:
            ae=np.linalg.norm(a@affine[:,:2].T+affine[:,2]-b,axis=1)
            scale=np.linalg.svd(affine[:,:2],compute_uv=False)
            spread=np.linalg.svd(a[~hold]-a[~hold].mean(0),compute_uv=False)[1]/np.sqrt((~hold).sum())
            if (spread>.14 and np.linalg.det(affine[:,:2])>0 and scale.min()>.55 and scale.max()<1.65
                and np.median(ae[hold])+.035<np.median(err[hold])):
                M,err=affine,ae
        raw=np.linalg.norm(a-b,axis=1)
        keep=err<.3
        if (keep.sum()<5 or keep.mean()<.68 or np.median(err[hold])>.24 or
            np.median(err[hold])>.65*np.median(raw[hold]) or
            np.median(raw[keep])<.12 or raw[keep].max()>7):continue
        out.append(dict(matrix=M.tolist(),source=a[keep].tolist(),target=(a[keep]@M[:,:2].T+M[:,2]).tolist(),
                   hold_before=float(np.median(raw[hold])),hold_after=float(np.median(err[hold])),n=int(keep.sum())))
    return out

def analyze(d):
    maps=indices();keys=d.ids[::d.step];data={}
    masks=json.loads((DEST.parents[3]/'vehicle_tracks20_contact/traffic_masks.json').read_text())
    for cam in d.cams:
        r=Reader(cam,maps[cam]);prev=[];data[cam]={}
        try:
            first=r.read(keys[0])
            for old,s in zip(keys,keys[1:]):
                ims=[first]+[r.read(k) for k in range(old+3,s+1,3)];first=ims[-1]
                pair=matches(ims,mark(ims[0],masks[cam].get(str(old),[])),mark(first,masks[cam].get(str(s),[])))
                models=[]
                if pair is not None and len(pair[0])>=5:
                    oldxy,ok=on_ground(d,cam,old,pair[0]);newxy,valid=on_ground(d,cam,s,pair[1])
                    use=ok&valid
                    # Stationary paint must move in the raw image with the road.
                    # Vehicle trim and moving cars can pass a forward/back optical-flow test.
                    rot=d.world_axes(s)[:2,:2];pos=d.pos[s-d.first]
                    expected=d.floor_uv(cam,s,(oldxy-pos)@rot)-pair[0]
                    actual=pair[1]-pair[0]
                    a=np.linalg.norm(actual,axis=1);b=np.linalg.norm(expected,axis=1)
                    use&=(b>5)&(a>.48*b)&(a<2.1*b)&((actual*expected).sum(1)>.78*a*b)
                    # Grass and sign edges can track geometrically. Both ends of
                    # a yellow-paint track must have warm, bright paint beside the corner.
                    for im,xy in ((ims[0],pair[0]),(first,pair[1])):
                        blue,green,red=im.astype('f').transpose(2,0,1)
                        pigment=(red>100)&(green>85)&(red-green>4)&(green-blue>14)
                        support=cv2.boxFilter(pigment.astype('f'),-1,(13,13),normalize=False)
                        u,v=np.rint(xy).astype(int).T
                        use&=support[v,u]>=12
                    models=fit_clusters(newxy[use],oldxy[use],prev)
                data[cam][str(s)]=models;prev=models
        finally:r.cap.release()
        print(cam,sum(map(len,data[cam].values())),flush=True)
    return data

class RegisteredTexture(RefinedTexture):
    def __init__(self,d,data):
        super().__init__(d,{})
        self.data=data
        self.bare_owner=np.zeros_like(self.owner)
        self.cleared=0
    def observe(self,drive,cam,s):
        self.current_models=self.data[cam].get(str(s),[])
        super().observe(drive,cam,s)
    def select_update(self,take,already,old_paint,new_paint,region,inside):
        # An independent valid asphalt observation is necessary to displace an
        # established yellow texel in the registered neighbourhood.
        old_y,_=old_paint;new_y,new_w=new_paint
        safe=cv2.erode(inside.astype('u1'),np.ones((5,5),'u1')).astype(bool)
        paint=cv2.dilate((new_y|new_w).astype('u1'),np.ones((9,9),'u1')).astype(bool)
        bare=safe & ~paint
        votes=self.bare_owner[region]
        if self.current_models and old_y.any():
            y,x=np.where(old_y & bare & (votes>0) & (votes!=self.next_owner) & (votes!=self.owner[region]))
            if len(x):
                world=self.origin+np.column_stack((x+region[1].start,y+region[0].start))*.04
                supported=np.zeros(len(x),bool)
                for model in self.current_models:
                    supported|=cKDTree(model['target']).query(world)[0]<2.4
                self.cleared+=int((~take[y[supported],x[supported]]).sum())
                take[y[supported],x[supported]]=True
        votes[bare]=self.next_owner
        votes[inside & paint]=0
        return take
    def source_world(self,cam,s,world,pos,rot):
        models=self.data[cam].get(str(s),[])
        return field(world,models,True) if models else world

if __name__=='__main__':
    import sys
    cv2.setNumThreads(2);OUT.mkdir(exist_ok=True);d=source_drive()
    try:
        frozen=OUT/'road_tracks.json'
        if 'reuse' in sys.argv:data=json.loads(frozen.read_text())
        else:
            data=analyze(d);frozen.write_text(json.dumps(data,separators=(',',':')))
        if 'analyze' not in sys.argv:
            atlas=RegisteredTexture(d,data)
            export_tiles(d,d.ids[::d.step],atlas,OUT)
            print('Confirmed asphalt replacements',atlas.cleared,flush=True)
            export_viewer(OUT)
    finally:d.close()
