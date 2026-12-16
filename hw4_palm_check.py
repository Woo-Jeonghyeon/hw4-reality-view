"""Compare three source observations of the nearest median palm in a fixed chase view."""
import json
from unittest.mock import patch
import hw4_rear_corner as rig
from hw4_front_tree import solve
from hw4_rear_corner import ROOT, ASSETS, Scene, F, np, cv2, source_drive, read_asset
OUT=ROOT/'front_tree'
# Hand-read centre at the ground contact and inner-trunk rectangles on the front images.
samples={660:((222,207),(219,192,225,204)),678:((178,216),(175,195,181,212)),696:((74,242),(70,207,79,235))}
colors=[(10,190,255),(255,180,25),(220,90,240)]
def camera(d,angle):
    _,aim,_,rot=d.chase(696)
    a=np.arctan2(.66,-14.5)+np.deg2rad(angle)
    h=np.hypot(.66,14.5)
    eye=aim+rot@[h*np.sin(a),h*np.cos(a),3.23]
    f=aim-eye;f/=np.linalg.norm(f)
    r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r)
    return eye,np.array([r,np.cross(r,f),f])
def proj(xyz,eye,b):
    q=(xyz-eye)@b.T
    return np.array([320,180])+F*q[:,:2]/q[:,2,None]*[1,-1]
def main():
    d=source_drive()
    pts,route=read_asset(ASSETS/'full_scene_no_sky.js')
    groups=json.loads((ROOT/'sky_scene/generation.json').read_text())['groups']
    xyz=solve(d,{s:np.asarray(v[0]) for s,v in samples.items()})
    ids=[];sources=[];rows=[];start=0
    for g in groups:
        s=g['seq'];end=start+g['new']
        if g['camera']=='front' and s in samples:
            (x,y),(l,t,r,b)=samples[s]
            eligible=np.arange(start+g['ground_low_kept'],end)
            view=d.view('front',s)
            uv,z=view.project(pts['xyz'][eligible])
            use=(uv[:,0]>=l)&(uv[:,0]<=r)&(uv[:,1]>=t)&(uv[:,1]<=b)
            ix=eligible[use];ids.append(ix)
            im=d.frame('front',s);col=colors[len(ids)-1]
            cv2.rectangle(im,(l,t),(r,b),col,1)
            cv2.drawMarker(im,(x,y),col,cv2.MARKER_CROSS,7,1)
            crop=im[40:260,x-65:x+65];crop=cv2.resize(crop,(195,330))
            cv2.putText(crop,f'{(s-372)/36:.1f}s ({len(ix)})',(5,319),0,.55,col,2,cv2.LINE_AA)
            sources.append(crop)
            rows.append(dict(seq=s,centers=len(ix),median_depth=float(np.median(z[use])) if len(ix) else None,
              estimated_contact_depth=float(view.project(xyz[None])[1][0])))
        start=end
    prefix=int(route[162,3]); assert all((ix<prefix).all() for ix in ids)
    scene=Scene(pts[:prefix]);panels=[];draw_stats=[]
    with patch.object(rig,'orbit',lambda angle:camera(d,angle)):
        for a in [-20,0,20]:
            im=scene.draw(a)
            eye,b=camera(d,a);ref=proj(xyz[None],eye,b)[0]
            sheet=im.copy(); ms=[]
            for ix,col in zip(ids,colors):
                if not len(ix):ms.append(None);continue
                uv=proj(pts['xyz'][ix],eye,b)
                for pt in uv:cv2.circle(sheet,tuple(np.rint(pt).astype(int)),2,col,-1,cv2.LINE_AA)
                ms.append(float(np.median(uv[:,0])))
            rx,ry=np.rint(ref).astype(int);x0=int(np.clip(rx-100,0,440));y0=int(np.clip(ry-106,0,240))
            for v in (im,sheet):
                if v is sheet:cv2.drawMarker(v,(rx,ry),(255,255,255),cv2.MARKER_CROSS,11,1)
            row=np.hstack([cv2.resize(v[y0:y0+120,x0:x0+200],(360,216)) for v in (im,sheet)])
            cv2.putText(row,f'{a:+d} deg',(6,20),0,.55,(255,255,255),1,cv2.LINE_AA)
            panels.append(row);draw_stats.append(dict(angle=a,median_x_px=ms))
    d.close()
    cv2.imwrite(str(OUT/'palm_observations.jpg'),np.hstack(sources))
    cv2.imwrite(str(OUT/'palm_orbit.jpg'),np.vstack(panels))
    print(rows,draw_stats,flush=True)
if __name__=='__main__':main()
