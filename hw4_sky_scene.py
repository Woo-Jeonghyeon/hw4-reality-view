"""Rebuild elevated HW4 splats from sky-masked camera inputs on the locked 20 s route."""
import base64
import gzip
import json
import subprocess
import sys

from hw4_rear_corner import ROOT, ASSETS, CAL, TRAJ, Scene, read_asset, source_drive, label, np, cv2
from compare_drive_gaussians import initial, fit_group, observed, session
import imageio_ffmpeg

OUT=ROOT/'sky_scene'
OUTPUT_ASSET=ASSETS/'full_scene_no_sky.js'


class SkyMask:
    def __init__(self):
        self.net=session('segformer_b0_ade.onnx')
        self.input=self.net.get_inputs()[0].name

    def __call__(self,im):
        rgb=cv2.resize(im,(512,512),interpolation=cv2.INTER_LINEAR)[:,:,::-1].astype('f')/255
        rgb=(rgb-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
        scores=self.net.run(None,{self.input:np.ascontiguousarray(rgb.transpose(2,0,1)[None])})[0][0]
        # ADE20K class 2 is sky. Resize the decision margin, not categorical IDs.
        rival=np.maximum(scores[:2].max(0),scores[3:].max(0))
        sky=cv2.resize(scores[2]-rival,im.shape[1::-1],interpolation=cv2.INTER_LINEAR)>0
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        # A coarse semantic map can miss wires and twigs narrower than a logit cell.
        # Retain pronounced dark lines; conservatively trim one pixel at the skyline.
        dark=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((7,7),'u1'))
        remove=cv2.erode(sky.astype('u1'),np.ones((3,3),'u1')).astype(bool)&(dark<7)
        return remove,sky


def sample_mask(mask,view,points):
    uv,z=view.project(points)
    ix=np.rint(uv[:,0]).astype(int);iy=np.rint(uv[:,1]).astype(int)
    valid=(z>0)&(ix>=0)&(iy>=0)&(ix<mask.shape[1])&(iy<mask.shape[0])
    result=np.zeros(len(uv),bool)
    result[valid]=mask[iy[valid],ix[valid]]
    return result


def fit_background(seed,frames,rng,fmt):
    if seed is None:return np.empty(0,fmt)
    raised=seed[:,2]>.16
    if raised.sum()<16:return np.empty(0,fmt)
    result=fit_group(seed[raised],frames,rng,4)
    out=np.empty(len(result),fmt)
    out['xyz']=result[:,:3];out['axes']=result[:,3:9]
    out['rgba']=np.rint(np.clip(result[:,9:13],0,1)*255)
    return out


def overview(im,remove,semantic,cam,s):
    overlay=im.copy()
    overlay[remove]=np.rint(.45*im[remove]+.55*np.array([230,155,23])).astype('u1')
    overlay[semantic&~remove]=[40,200,245]
    tile=cv2.resize(overlay,(320,180))
    cv2.putText(tile,f'{cam}  {(s-372)/36:.2f}s',(5,18),0,.48,(255,255,255),1,cv2.LINE_AA)
    return tile


def build():
    import torch
    torch.set_num_threads(2);cv2.setNumThreads(2)
    OUT.mkdir(exist_ok=True)
    d=source_drive()
    sky_model=SkyMask();depth=session('depth_v2_small_int8.onnx');detector=session('yolov8n-seg.onnx')
    old,route=read_asset(ASSETS/'full_scene_splats.js')
    np.testing.assert_allclose(TRAJ[:,4:7],route[:,:3],atol=1e-8)
    rng=np.random.default_rng(9021)
    old_end=0;new_end=0;chunks=[];rows=[];counts=[];previous={};examples={};probes={}
    evidence=json.loads((ROOT/'rear_corner/corner_report.json').read_text())['source_points']
    for group in CAL['groups']:
        s,cam=group['frame'],group['camera']
        existing=old[old_end:old_end+group['splats']]
        old_end+=len(existing)
        im=d.frame(cam,s);view=d.view(cam,s)
        remove,semantic=sky_model(im)
        valid,_=observed(detector,im)
        valid &= ~remove
        seed=initial(view,im,valid,depth,4,d.uv)
        if seed is not None and sample_mask(remove,view,seed[:,:3]).any():
            raise ValueError(f'Sky seed emitted for {cam}, {s}')
        sample=(view,im,valid)
        raised=fit_background(seed,[sample,previous[cam]] if cam in previous else [sample],rng,old.dtype)
        previous[cam]=sample
        # The existing road has separate calibrated projections and lane tuning.
        # Reuse the low layer verbatim where its source is not classified as sky.
        low=existing[existing['xyz'][:,2]<=.16]
        low_sky=sample_mask(remove,view,low['xyz'])
        chunk=np.concatenate((low[~low_sky],raised))
        chunks.append(chunk);new_end+=len(chunk)
        rows.append(dict(seq=s,camera=cam,sky_pixels=int(remove.sum()),protected_pixels=int((semantic&~remove).sum()),
                         old=len(existing),new=len(chunk),ground_low_kept=len(low)-int(low_sky.sum()),
                         low_sky_excluded=int(low_sky.sum()),new_elevated=len(raised)))
        if s in (372,624,984,1074):
            examples.setdefault(s,[]).append(overview(im,remove,semantic,cam,s))
        for i,pt in enumerate(evidence):
            if (s,cam)==(pt['seq'],pt['source']):
                x,y=pt['source_xy'];probes[i]=bool(remove[y,x])
        if cam==d.cams[-1]:
            counts.append(new_end)
            if len(counts)%5==0:print(f'key {len(counts)}/40   {new_end:,} splats',flush=True)
    d.close()
    assert old_end==len(old) and len(rows)==240 and len(counts)==40 and len(probes)==len(evidence)
    np.testing.assert_array_equal(route[::9,3],np.cumsum([r['old'] for r in rows]).reshape(-1,6)[:,-1])
    route[:,3]=np.repeat(counts,9)
    result=np.concatenate(chunks)
    assert len(result)==counts[-1] and np.isfinite(result['xyz']).all() and np.isfinite(result['axes']).all()
    payload=dict(route=[[*r[:3],int(r[3])] for r in route],
                 packed=base64.b64encode(gzip.compress(result.tobytes(),compresslevel=2,mtime=0)).decode('ascii'))
    tmp=OUTPUT_ASSET.with_suffix('.part')
    tmp.write_text('window.roadScene='+json.dumps(payload,separators=(',',':'))+';',encoding='ascii')
    tmp.replace(OUTPUT_ASSET)
    for s,panels in examples.items():
        cv2.imwrite(str(OUT/f'masks_{s}.jpg'),np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])]))
    report=dict(frames=360,keys=len(counts),inputs=len(rows),old=len(old),new=len(result),
                historical_sky_probes=probes,groups=rows)
    (OUT/'generation.json').write_text(json.dumps(report,indent=2))


def compare():
    old,route=read_asset(ASSETS/'full_scene_splats.js')
    new,route2=read_asset(OUTPUT_ASSET)
    np.testing.assert_array_equal(route[:,:3],route2[:,:3])
    before=Scene(old[:int(route[306,3])])
    after=Scene(new[:int(route2[306,3])],before.ctx)
    path=OUT/'rear_orbit_17s.mp4';temp=path.with_suffix('.partial.mp4')
    args=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24',
          '-s','1280x390','-r','18','-i','-','-c:v','libx264','-preset','veryfast','-crf','15',
          '-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    angles=np.r_[np.linspace(180,163,19),np.linspace(163,197,37)[1:],np.linspace(197,180,19)[1:]]
    rendered={};roi=[];summary=[]
    try:
        for i,angle in enumerate(angles):
            k=round(float(angle),6)
            if k not in rendered:
                a,b=before.draw(angle),after.draw(angle)
                heading=np.hstack([label(np.zeros((30,640,3),'u1'),t) for t in
                                   (f'Original  |  17.00s  |  {angle:.0f} deg','Sky masked before background generation')])
                rendered[k]=np.vstack((heading,np.hstack((a,b))))
                if i==0:
                    for im in (a,b):
                        r=im[76:118,348:430].astype('i2')
                        roi.append(int(((r.mean(axis=2)>105)&(np.ptp(r,axis=2)<30)).sum()))
            panel=rendered[k]
            if i in (0,18,54):summary.append(cv2.resize(panel,(960,292)))
            proc.stdin.write(panel.tobytes())
    finally:
        proc.stdin.close();proc.wait()
    cap=cv2.VideoCapture(str(temp))
    assert cap.get(3)==1280 and cap.get(4)==390 and cap.get(5)==18 and sum(cap.read()[0] for _ in range(74))==len(angles)
    cap.release()
    if proc.returncode:raise RuntimeError(proc.returncode)
    temp.replace(path)
    cv2.imwrite(str(OUT/'rear_angles.jpg'),np.vstack(summary))
    (OUT/'rear_check.json').write_text(json.dumps(dict(roi=[348,76,430,118],area=82*42,
          bright_low_chroma_pixels=roi,video_frames=len(angles)),indent=2))
    print('fixed rear ROI',roi,flush=True)


def check_boundaries():
    # Independently traced segments in frame 982, between acquisition frames.
    # Search a narrow vertical strip to score the dark wire centre at source resolution.
    d=source_drive();segment=SkyMask();report={};panels=[]
    for cam,line in [('left_pillar',(50,75,200,81)),('left_repeater',(50,33,200,67))]:
        im=d.frame(cam,982);mask,_=segment(im);gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        x0,y0,x1,y1=line
        x=np.arange(x0,x1+1);y=np.rint(np.interp(x,[x0,x1],[y0,y1])).astype(int)
        offsets=np.arange(-3,4)[:,None]
        y+=np.argmin(gray[y+offsets,x],axis=0)-3
        visible=(np.minimum(gray[y-5,x],gray[y+5,x]).astype('i2')-gray[y,x])>=3
        x=x[visible];y=y[visible]
        assert len(x)>30
        report[cam]=dict(visible_columns=len(x),retained_wire=int((~mask[y,x]).sum()),
                         above_removed=int(mask[y-5,x].sum()),below_removed=int(mask[y+5,x].sum()))
        display=im.copy()
        display[y,x]=np.where(mask[y,x,None],[30,20,240],[55,225,65])
        panels.append(cv2.resize(display[min(y)-13:max(y)+14,x0-5:x1+6],(624,170)))
        # Score dark canopy silhouettes separately from thin isolated wires.
        xa,xb,ya,yb=(290,355,59,106) if cam=='left_pillar' else (295,342,79,131)
        canopy=[];above=[]
        for col in range(xa,xb):
            values=gray[:,col].astype('f')
            cuts=[r for r in range(ya,yb) if
                  np.min(values[r-5:r-2])-np.max(values[r:r+3])>=15]
            if cuts:
                row=cuts[0]
                canopy.append(not mask[row+1,col])
                above.append(bool(mask[row-5,col]))
                display[row+1,col]=(55,225,65) if canopy[-1] else (30,20,240)
        report[cam].update(canopy_columns=len(canopy),canopy_retained=sum(canopy),sky_above_canopy_removed=sum(above))
        panels.append(cv2.resize(display[ya-6:yb+6,xa-5:xb+5],(624,170)))
    d.close()
    cv2.imwrite(str(OUT/'wire_check.jpg'),np.vstack(panels))
    (OUT/'boundary_check.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    if '--check-boundaries' in sys.argv:
        check_boundaries()
    else:
        if '--render-only' not in sys.argv:build()
        compare()
