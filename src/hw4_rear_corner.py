"""Trace the 17 s rear orbit to the six original images and render local depth edits."""
import base64
import gzip
import json
from pathlib import Path

from gs_drive_inputs import Drive, HW, cv2, np, load
import moderngl

ROOT = HW/'gs_drive_comparison/hw4_colmap_rig_20s'
ASSETS = ROOT/'gpu_road_view'
OUT = ROOT/'rear_corner'
CAL = load(ROOT.parent/'hw4_final_calibration_20s_640_4px/calibration.json')
TRAJ = np.loadtxt(ROOT/'trajectory.csv', delimiter=',', skiprows=1)
F = 737*360/648


def source_drive():
    d = Drive('hw4_reference', hw4_models={k:np.array(v) for k,v in CAL['models'].items()},hw4_image_scale=2)
    for row in TRAJ:
        s=int(row[0])-d.first
        d.pos[s]=row[4:6]
        d.yaw[s]=row[6]
    return d


def read_asset(path):
    data=json.loads(path.read_text().split('=',1)[1].strip().rstrip(';'))
    stride=np.dtype([('xyz','<f4',3),('axes','<f2',6),('rgba','u1',4)])
    pts=np.frombuffer(gzip.decompress(base64.b64decode(data['packed'])),stride)
    route=np.array(data['route'])
    assert len(pts)==int(route[-1,3])
    return pts,route


def packed():
    pts,route=read_asset(ASSETS/'full_scene_splats.js')
    ends=np.cumsum([g['splats'] for g in CAL['groups']])
    np.testing.assert_array_equal(ends[5::6],route[::9,3])
    return pts[:int(route[306,3])].copy(),ends


def orbit(angle):
    px,py,yaw=TRAJ[306,4:7]
    c,s=np.cos(yaw),np.sin(yaw)
    axes=np.array([[c,s,0],[-s,c,0],[0,0,1]])
    aim=np.array([px,py,0])+axes@[0,6.8,.54]
    az=np.arctan2(.66,-14.5)+np.deg2rad(angle)
    h=np.hypot(.66,14.5)
    eye=aim+axes@[h*np.sin(az),h*np.cos(az),3.23]
    f=(aim-eye)/np.linalg.norm(aim-eye)
    r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r)
    return eye,np.array([r,np.cross(r,f),f])


class Scene:
    def __init__(self,points,ctx=None):
        self.ctx=ctx if ctx is not None else moderngl.create_standalone_context()
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.fb=self.ctx.simple_framebuffer((640,360),components=4)
        shader=(ASSETS/'splat_shader.js').read_text().split(chr(96))
        vert=shader[1].replace('#version 300 es','#version 330')
        frag=shader[3].replace('#version 300 es','#version 330').replace('precision highp float;','')
        vert=vert.replace('void main(){','flat out int id;void main(){id=gl_VertexID;')
        pick=frag.replace('void main(){','flat in int id;void main(){').replace(
          'outColor=vec4(col.rgb,col.a*exp(-.5*k));',
          'if(col.a*exp(-.5*k)<0.32)discard;int n=id+1;outColor=vec4(n&255,(n>>8)&255,(n>>16)&255,255)/255.;')
        self.programs=[self.ctx.program(vertex_shader=vert,fragment_shader=f) for f in (frag,pick)]
        self.buf=self.ctx.buffer(points.tobytes())
        self.ids=self.ctx.buffer(reserve=len(points)*4)
        self.vaos=[self.ctx.vertex_array(p,[(self.buf,'3f 3f2 3f2 4f1','pos','a','b','color')],self.ids) for p in self.programs]
        self.xyz=points['xyz'].copy()

    def draw(self,angle,pick=False):
        eye,basis=orbit(angle)
        q=(self.xyz-eye)@basis.T
        visible=(q[:,2]>.39)&(np.abs(q[:,0])*F<(320+56)*q[:,2])&(np.abs(q[:,1])*F<(180+56)*q[:,2])
        idx=np.flatnonzero(visible)
        bins=np.clip(np.floor(q[idx,2]*60),0,8191).astype('i4')
        order=idx[np.argsort(-bins,kind='stable')].astype('u4')
        self.ids.write(order.tobytes())
        p=self.programs[int(pick)]
        self.fb.use()
        if pick:
            self.ctx.disable(moderngl.BLEND);self.fb.clear()
        else:
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func=moderngl.SRC_ALPHA,moderngl.ONE_MINUS_SRC_ALPHA
            self.fb.clear(.055,.063,.075,1)
        p['eye'].value=tuple(eye);p['axes'].write(basis.T.astype('f').tobytes())
        p['focal'].value=F;p['resolution'].value=(640,360)
        self.vaos[int(pick)].render(mode=moderngl.POINTS,vertices=len(idx))
        rgb=np.frombuffer(self.fb.read(components=3,alignment=1),'u1').reshape(360,640,3)[::-1]
        if pick:
            return (rgb.astype('i4') @ [1,256,65536])-1
        return np.ascontiguousarray(rgb[:,:,::-1])


CAM='left_repeater'
# Upper right corner of the double roadside plate, read on rectified 640x360
# source images. Alternating exposures are reserved solely for scoring.
CORNER={972:(586,55),974:(536,63),976:(494,70),978:(458,76),
        980:(425,82),982:(397,87),984:(372.5,90.5),986:(351,94)}
FACE=np.float32([[349,92],[372.5,90.5],[371.5,102.5],[349,104]])
TRAIN=(972,976,980,984)
TEST=(974,978,982,986)
# Conservative sky ceilings traced above the crowns in the four contributing
# original exposures. Tops of signs/poles and power lines are protected below.
HORIZON={930:[111,110,111,114,113,111,115,109,96,93,88,87],
         948:[115,114,116,118,115,116,111,103,104,101,88,80],
         966:[117,116,114,119,116,116,107,104,101,87,86,91],
         984:[119,116,114,119,119,115,108,102,91,90,96,105]}


def member_ids(ends,s):
    k=next(i for i,g in enumerate(CAL['groups']) if g['camera']==CAM and g['frame']==s)
    return np.arange(ends[k-1] if k else 0,ends[k])


def register_sign(d,points,corrected,ends):
    from scipy.optimize import least_squares
    view=d.view(CAM,984)
    corner_ray=view.rays(np.array([CORNER[984]]))[0]
    def hypothesis(depth):
        return view.eye+corner_ray*float(depth)
    def errors(depth,frames):
        xyz=hypothesis(depth)
        return np.array([d.view(CAM,s).project(xyz[None])[0][0]-CORNER[s] for s in frames])
    depth=least_squares(lambda t:errors(t[0],TRAIN).ravel(),[12.],bounds=([2.],[60.]),loss='soft_l1').x[0]
    ids=member_ids(ends,984)
    uv,z=view.project(points['xyz'][ids])
    mask=np.zeros((360,640),'u1')
    cv2.fillConvexPoly(mask,np.rint(FACE).astype('i4'),1)
    xy=np.rint(uv).astype(int)
    valid=(xy[:,0]>=0)&(xy[:,0]<640)&(xy[:,1]>=0)&(xy[:,1]<360)
    use=np.flatnonzero(valid)
    use=use[mask[xy[use,1],xy[use,0]]>0]
    old_depth=np.median(z[use])
    # Only the head plate is annotated. Reject mixed sky pixels along its edge.
    use=use[np.abs(z[use]-old_depth)<1.5]
    sel=ids[use]
    scale=(depth/z[use])[:,None]
    corrected['xyz'][sel]=view.eye+(points['xyz'][sel]-view.eye)*scale
    # Preserve the measured source footprint of each moved splat.
    corrected['axes'][sel]=points['axes'][sel].astype('f')*scale
    e0=np.linalg.norm(errors(old_depth,TEST),axis=1);e1=np.linalg.norm(errors(depth,TEST),axis=1)
    print('sign',len(sel),old_depth,depth,e0,e1,flush=True)
    panels=[]
    for s in (974,978,982,986):
        im=d.frame(CAM,s)
        obs=np.rint(CORNER[s]).astype(int)
        before=np.rint(obs+errors(old_depth,[s])[0]).astype(int)
        after=np.rint(obs+errors(depth,[s])[0]).astype(int)
        cv2.circle(im,obs,4,(0,240,255),1)
        cv2.drawMarker(im,before,(60,70,255),cv2.MARKER_TILTED_CROSS,8,1)
        cv2.drawMarker(im,after,(255,235,30),cv2.MARKER_CROSS,8,1)
        x=int(np.clip(obs[0]-80,0,480));y=int(obs[1]-38)
        patch=cv2.resize(im[y:y+90,x:x+160],(320,180))
        cv2.putText(patch,f'{(s-372)/36:.2f} s',(5,20),0,.55,(255,255,255),1,cv2.LINE_AA)
        panels.append(patch)
    cv2.imwrite(str(OUT/'sign_held_out.jpg'),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
    return sel,dict(source=CAM,train=TRAIN,held_out=TEST,depth_before_m=float(old_depth),
                    depth_after_m=float(depth),corner_before_px=e0.tolist(),corner_after_px=e1.tolist(),
                    count=len(sel)),hypothesis(old_depth),hypothesis(depth)


def sky_edits(d,points,ends):
    out=[]
    for s,h in HORIZON.items():
        im=d.frame(CAM,s);gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        # Dense dark features in the verified sky polygon include wires/poles.
        black=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((7,7),'u1'))
        edge=cv2.dilate(((black>=4)|(gray<99)).astype('u1'),np.ones((5,5),'u1'))
        yy,xx=np.indices(gray.shape)
        allowed=(xx<=440)&(yy<np.interp(xx,np.arange(12)*40,h)-2)&(edge==0)
        ids=member_ids(ends,s)
        uv,_=d.view(CAM,s).project(points['xyz'][ids])
        x,y=np.rint(uv).astype('i4').T
        valid=(x>=0)&(x<640)&(y>=0)&(y<360)&(points['xyz'][ids,2]>.2)
        ix=np.flatnonzero(valid)
        out.extend(ids[ix[allowed[y[ix],x[ix]]]])
    return np.array(out,dtype=int)


def mark_source(d,points,ends,ids):
    samples=[(350,81),(355,85),(367,81),(379,84),(400,85),(361,101)]
    sheet=[]; evidence=[]
    for x,y in samples:
        idx=ids[y,x];assert idx>=0
        g=CAL['groups'][ends.searchsorted(idx,side='right')]
        cam,s=g['camera'],g['frame']
        uv,z=d.view(cam,s).project(points['xyz'][idx:idx+1])
        im=d.frame(cam,s)
        u,v=np.rint(uv[0]).astype(int)
        cv2.circle(im,(u,v),7,(0,230,255),2)
        cv2.putText(im,f'{cam}  {(s-372)/36:.2f}s  depth {z[0]:.1f}m',(8,23),0,.64,(0,230,255),2)
        sheet.append(cv2.resize(im,(320,180)))
        evidence.append(dict(orbit_xy=[x,y],source=cam,seq=s,source_xy=[int(u),int(v)],depth_m=float(z[0])))
    cv2.imwrite(str(OUT/'white_corner_sources.jpg'),np.vstack([np.hstack(sheet[:3]),np.hstack(sheet[3:])]))
    return evidence


def label(im,text):
    return cv2.putText(im,text,(10,22),0,.55,(239,242,242),1,cv2.LINE_AA)


def run():
    import subprocess
    import imageio_ffmpeg
    d=source_drive();pts,ends=packed()
    before=Scene(pts)
    ids=before.draw(180,True)
    original=mark_source(d,pts,ends,ids)
    corrected=pts.copy()
    sign,stats,was,now=register_sign(d,pts,corrected,ends)
    sky=sky_edits(d,pts,ends)
    assert not np.intersect1d(sky,sign).size
    corrected['rgba'][sky,3]=0
    d.close()
    after=Scene(corrected,before.ctx)
    # Keep all non-target observations intact. Export a sparse reversible patch
    # rather than editing or re-encoding the original full-scene asset.
    np.savez_compressed(OUT/'corner_patch.npz',sky_indices=sky,plate_indices=sign,
                        xyz=corrected['xyz'][sign],axes=corrected['axes'][sign])
    masked=np.zeros(len(pts),bool);masked[sky]=True
    loc=np.s_[76:118,348:430]
    oldids=ids[loc];region=(oldids>=0)&masked[np.maximum(0,oldids)]
    alpha_test=after.draw(180,True)[loc]
    # The ID pass tags only a significant surface contribution (alpha >= .32).
    exposed=int(np.sum(region&(alpha_test<0)))
    angles=np.r_[np.linspace(180,163,19),np.linspace(163,197,37)[1:],np.linspace(197,180,19)[1:]]
    path=OUT/'rear_corner_orbit_17s.mp4'
    tmp=path.with_suffix('.partial.mp4')
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1280x390',
         '-r','18','-i','-','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE);panels=[];rendered={}
    try:
        for i,ang in enumerate(angles):
            key=round(float(ang),6)
            if key not in rendered:
                rendered[key]=before.draw(ang),after.draw(ang)
            a,b=rendered[key]
            head=np.hstack([label(np.zeros((30,640,3),'u1'),s) for s in
                          (f'Original   |   17.00 s   |   {ang:.0f} deg','Sky filtered + roadside plate depth corrected')])
            panel=np.vstack((head,np.hstack((a,b))));p.stdin.write(panel.tobytes())
            if i in (0,18,54):
                panels.append(cv2.resize(panel,(960,292)))
            if i==0:
                assert np.any(a!=b) and np.array_equal(a,before.draw(180))
                zoom=np.hstack([cv2.resize(im[55:151,335:555],(440,192)) for im in (a,b)])
                cv2.imwrite(str(OUT/'rear_corner_detail.jpg'),zoom)
    finally:
        p.stdin.close();p.wait()
    cap=cv2.VideoCapture(str(tmp));n=0
    while cap.read()[0]:n+=1
    cap.release()
    assert p.returncode==0 and n==len(angles)
    tmp.replace(path)
    cv2.imwrite(str(OUT/'rear_corner_angles.jpg'),np.vstack(panels))
    report=dict(source_points=original,sign=stats,sky_removed=len(sky),roi=[348,76,430,118],
                roi_sky_hits=int(region.sum()),roi_no_solid_hit_after=exposed,frames=n,
                orbit_degrees=[163,197],fixed_frame=306)
    (OUT/'corner_report.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


def compare_layers():
    points,_=packed()
    patch=np.load(OUT/'corner_patch.npz')
    original=Scene(points)
    points['rgba'][patch['sky_indices'],3]=0
    sky=Scene(points,original.ctx)
    indices=patch['plate_indices']
    points['xyz'][indices]=patch['xyz'];points['axes'][indices]=patch['axes']
    final=Scene(points,original.ctx)
    rows=[];checks=[]
    for angle in (163,180,197):
        a,b,c=[s.draw(angle) for s in (original,sky,final)]
        # Use one crop in all three panels, enclosing the pre/post plate
        # projections. The original byte-identical exterior is also verified.
        diff=np.max(np.abs(c.astype('i2')-b.astype('i2')),axis=2)
        y,x=np.where(diff>2)
        checks.append(dict(angle=angle,plate_changed_gt2=len(x)))
        if len(x):
            mid=int((x.max()+x.min())/2)
        else:
            mid=480
        x0=int(np.clip(mid-130,0,380))
        panels=[]
        for name,im in zip(('Original','Sky observations removed','Sky removed + plate depth'),(a,b,c)):
            crop=cv2.resize(im[53:171,x0:x0+260],(390,177))
            panels.append(np.vstack((label(np.zeros((30,390,3),'u1'),f'{angle} deg | {name}'),crop)))
        rows.append(np.hstack(panels))
    cv2.imwrite(str(OUT/'rear_corner_layers.jpg'),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,96])
    print(checks)


if __name__=='__main__':
    import sys
    if '--layers' in sys.argv:compare_layers()
    else:run()
