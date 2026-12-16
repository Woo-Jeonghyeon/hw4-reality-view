"""Estimate a fixed road-marking map and render it along the HW4 chase trajectory."""
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from fit_hw4_road_pass import OUT
from refit_hw4_public import ground
from pickup_track import CAMERAS, POSES, project
from render_hw4_pickup import camera
import fit_hw4_gaussians as gs
from render_hw4_sides import writer

FIT=json.loads((OUT/'road_fit.json').read_text())
FRONT=np.array(FIT["front"]["model"])
# Coordinates in 640x416 source images. The rows at 474 and 510 are reserved.
YELLOW={420:[(4,388),(87,300),(114,272)],436:[(14,404),(133,304),(187,257)],
        474:[(54,411),(155,331),(228,274)],510:[(54,412),(175,316),(239,269)],
        550:[(74,411),(176,324),(238,274)]}
DASH1={420:[(284,292),(315,313)],436:[(392,328),(443,378)],
       474:[(443,331),(492,380)],510:[(456,340),(519,396)],550:[(402,284),(417,297)]}
# Lateral limits of the painted crosswalk, along each long white border.
CROSS=[
 ('front',372,[(29,343),(165,333),(323,316),(469,300)],[(149,405),(322,377),(461,353),(589,329)]),
 ('left_pillar',384,[(174,244),(293,253),(409,262)],[(130,276),(267,309),(421,341)]),
 ('right_pillar',408,[(209,223),(164,262),(111,303),(40,361)],[(367,224),(403,260),(455,313),(518,376)])]
SIDE_MODELS={}
def model(c):return FRONT if c=='front' else SIDE_MODELS.get(c,CAMERAS[c])
def world(c,s,p):
    org,rot=POSES[s];return ground(model(c),np.array(p))@rot.T+org
def concat(src,times):
    return np.vstack([world('front',s,src[s]) for s in times])
def setup():
    train=[420,436,550]
    yy=concat(YELLOW,train);dd=concat(DASH1,train)
    def residual(z):
        n=np.array([np.cos(z[0]),np.sin(z[0])])
        return np.r_[yy@n-z[1],dd@n-z[2]]
    opt=least_squares(residual,[1.34,3,7],loss='soft_l1',f_scale=.15)
    ang,yellow,dash=opt.x
    right=np.array([np.cos(ang),np.sin(ang)])
    forward=np.array([-right[1],right[0]])
    axes=np.array([forward,right])
    crosses=[np.column_stack((world(c,s,pts)@axes.T,np.full(len(pts),i))) for c,s,a,b in CROSS for i,pts in enumerate((a,b))]
    data=np.vstack(crosses);u,v,k=data.T
    group=np.repeat([0,1,2],[len(crosses[2*j])+len(crosses[2*j+1]) for j in range(3)])
    # The lateral cameras disagree in along-road origin and apparent width.
    # Anchor both borders to the front photo; allow those two nuisance terms
    # per side camera while using their widely separated observations for angle.
    def errors(p):
        shift=np.take([0,p[3],p[4]],group);width=np.take([0,p[5],p[6]],group)
        return np.r_[u-(p[0]+p[1]*v+(p[2]+width)*k+shift),.08*p[3:]]
    cross=least_squares(errors,[10,.16,-3.4,0,0,0,0],loss="soft_l1",f_scale=.14).x[:3]
    return axes,float(yellow),float(dash),cross

AX,YL,DL,CW=setup()
def coords(c,s,uv):return world(c,s,uv)@AX.T
def image_points(c,s,road):
    org,rot=POSES[s];xy=(np.asarray(road)@AX-org)@rot
    return project(model(c),np.c_[xy,np.zeros(len(xy))])
def yellow_pixels(c,s,points,road_y):
    uv=np.array(points)
    x=coords(c,s,points)[:,0]
    pred,z=image_points(c,s,np.c_[x,np.full(len(x),road_y)])
    # Closest distance to the *projected curve*, independent of point along the line.
    rail,_=image_points(c,s,np.c_[np.linspace(x.min()-3,x.max()+3,2400),np.full(2400,road_y)])
    return np.min(np.linalg.norm(uv[:,None]-rail[None],axis=-1),axis=1)
def cross_period():
    # Read the bar spacing from a single clear source strip in the crosswalk.
    s=372;c='front'
    v=np.arange(.0,18,.013);x=CW[0]+CW[1]*v+CW[2]*.49
    uv,z=image_points(c,s,np.c_[x,v])
    ok=(uv[:,0]>10)&(uv[:,0]<625)&(uv[:,1]>270)&(uv[:,1]<410)
    raw=cv2.imread(str(gs.ROOT/"side_reconstruction/observations/front/372.jpg"))
    raw=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    pix=cv2.remap(raw,((uv[:,0]+.5)*raw.shape[1]/640-.5).astype("f").reshape(1,-1),
                  ((uv[:,1]+.5)*raw.shape[0]/416-.5).astype("f").reshape(1,-1),cv2.INTER_LINEAR).ravel()
    v,pix=v[ok],pix[ok].astype(float)
    from scipy.signal import find_peaks
    filt=cv2.GaussianBlur(pix.reshape(1,-1),(21,1),3).ravel()
    peaks,_=find_peaks(filt,distance=65,prominence=16)
    marks=v[peaks]
    if len(marks)<3:raise RuntimeError(("crosswalk stripes",marks))
    slope,inter=np.polyfit(np.arange(len(marks)),marks,1)
    return float(slope),float(inter),marks.tolist()

# Use a real patch of road surface with no painted lines or vehicles. Mirroring
# the rectangular tile avoids a seam. It supplies material, not measured geometry.
def asphalt_tile():
    img=cv2.imread(str(gs.ROOT/"side_reconstruction/observations/front/510.jpg"))
    img=cv2.resize(img,(640,416))
    tile=img[328:413,257:386]
    tile=np.concatenate((tile,tile[::-1]),axis=0)
    return np.concatenate((tile,tile[:,::-1]),axis=1)

STEP=.042
X0,Y0=-31.,-23.
NX,NY=3430,1024
def road_texture():
    tile=asphalt_tile()
    y,x=np.indices((NY,NX),dtype='f')
    u=X0+x*STEP;v=Y0+y*STEP
    tex=cv2.remap(tile,(u*21+2*np.sin(v*.7)).astype('f'),(v*26).astype('f'),
                  cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f')
    tex=tex*.72+np.array([98,107,101],dtype="f")*.28
    # The observed asphalt varies in brightness across the turn; preserve a
    # gentle low-frequency component from the multiview ground texture.
    from pickup_ground import ORIGIN, STEP as old_step
    merged=cv2.imread(str(gs.ROOT/'pickup/static_ground.png'))
    if merged is not None:
        wxy=u[:,:,None]*AX[0]+v[:,:,None]*AX[1]
        q=(wxy-ORIGIN)/old_step
        light=cv2.GaussianBlur(cv2.cvtColor(merged,cv2.COLOR_BGR2GRAY),(0,0),11)
        broad=cv2.remap(light,q[:,:,0].astype("f"),q[:,:,1].astype("f"),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=113)
        tex+=np.clip(broad.astype('f')-113,-23,23)[:,:,None]*.32
    from road_surface_photos import add_photos
    tex=add_photos(tex,AX,X0,Y0,STEP,FRONT,SIDE_MODELS)
    asph=tex.copy()
    def paint(mask,col,opacity=1):
        factor=np.clip(mask*opacity,0,1)[:,:,None]
        color=np.array(col,dtype='f')+(asph[:,:,1:2]-105)*.50
        tex[:]+=factor*(color-tex)
    def stripe(d,width):return np.clip((width/2-abs(d))/STEP+.5,0,1)
    def bounded(d,a,b):return np.clip(np.minimum(d-a,b-d)/STEP+.5,0,1)
    def per(d,period):return (d+period*.5)%period-period*.5
    pitch,offset,observed=cross_period()
    ca,sl,span=CW
    along=u-(ca+sl*v)
    # Endpoints at the two curbs have weaker support; terminate the marks there.
    vlim=bounded(v,-13.0,15.6)
    bounds=bounded(along,span,0)
    paint(np.maximum(stripe(along,.14),stripe(along-span,.14))*vlim,[173,184,178])
    paint(stripe(per(v-offset,pitch),pitch*.32)*bounds*vlim,[177,188,181])
    nose=coords('left_repeater',442,[(75,246)])[0,0]
    raised=coords('left_repeater',442,[(372,329)])[0,0]
    far_y=np.median(coords("front",510,[(0,316),(143,270)])[:,1])
    gap=YL-far_y
    center=(YL+far_y)*.5
    taper=np.clip((u-nose)/max(.1,raised-nose),0,1)
    left=center-gap*.5*np.sqrt(taper)
    right=center+gap*.5*np.sqrt(taper)
    active=(u>nose)
    paint(np.maximum(stripe(v-left,.13),stripe(v-right,.13))*active,[78,155,183])
    island=bounded(v,left+.14,right-.14)*bounded(u,nose,raised)
    paint(stripe(per(u-.4*(v-center)-nose-.6,1.16),.28)*island,[79,145,178],.95)
    curb=bounded(v,far_y+.17,YL-.18)*(u>raised)
    paint(curb,[112,120,113])
    paint(stripe(v-(YL-.18),.12)*(u>raised),[62,69,68])
    # Derive the dash length and repeat from consecutive observed ends in one frame.
    separation=DL-YL
    def phase(c,s,a,b):
        pts=coords(c,s,[a,b]);return np.mean(pts[:,0]),abs(pts[0,0]-pts[1,0])
    origin,length=phase('front',436,(392,328),(443,378))
    next_dash,_=phase('front',436,(319,263),(328,272))
    period=abs(next_dash-origin)
    for lateral in (DL,DL+separation):
        dashed=stripe(v-lateral,.135)*bounded(abs(per(u-origin,period)),0,length*.5)
        paint(dashed*(along>.18),[167,181,176],.94)
    edge=float(np.median(coords('right_pillar',450,[(250,226),(480,232),(610,232)])[:,1]))
    paint(stripe(v-edge,.17)*(along>.14),[162,173,165])
    # Road ends at the right curb after the crosswalk. The rest of the image
    # is left as a neutral backdrop to this road-only geometry check.
    extent=np.minimum.reduce([u-(X0+.5),(X0+NX*STEP-.5)-u,v+14.3,
        np.where(u>ca+sl*v,edge+.20-v,15.8-v)])
    outside=np.clip(1-extent/.7,0,1)[:,:,None]
    tex=tex*(1-outside)+np.array([62,70,70])*outside
    cv2.imwrite(str(OUT/"road_surface.jpg"),np.uint8(np.clip(tex,0,255)),[cv2.IMWRITE_JPEG_QUALITY,95])
    return np.uint8(np.clip(tex,0,255)),dict(crosswalk_spacing_m=pitch,crosswalk_bar_centers_m=observed,
        crosswalk_width_m=abs(span)/np.sqrt(1+sl*sl),first_lane_width_m=separation,
        yellow_line_m=YL,dash_spacing_m=period,dash_length_m=length,median_nose_m=float(nose),raised_median_m=float(raised))
def project_road(levels,i,s):
    tex=levels[0]
    h,w=gs.HEIGHT,gs.WIDTH
    eye,V=camera(i)
    y,x=np.indices((h,w),dtype='f')
    ray=np.stack(((x-(w-1)/2)/737,((h-1)/2-y)/737,np.ones_like(x)),axis=-1)@V
    depth=eye[2]/np.maximum(.001,-ray[:,:,2])
    local=eye[:2]+ray[:,:,:2]*depth[:,:,None]
    org,rot=POSES[s]; road=(local@rot.T+org)@AX.T
    tx=((road[:,:,0]-X0)/STEP).astype('f');ty=((road[:,:,1]-Y0)/STEP).astype('f')
    # Mip levels keep transverse stripes stable in the far field.
    bg=np.array([62,70,70],dtype='f')
    im=cv2.remap(tex,tx,ty,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(map(int,bg)))
    for level,small in enumerate(levels[1:],1):
        mix=np.clip((depth-18*level)/(12*level),0,1).astype("f")[:,:,None]
        if mix.max()==0:break
        lower=cv2.remap(small,(tx+.5)/(2**level)-.5,(ty+.5)/(2**level)-.5,cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(map(int,bg)))
        im=im+(lower.astype("f")-im)*mix
    fade=np.clip((73-depth)/19,0,1)[:,:,None]
    return np.uint8(np.clip(bg+(im-bg)*fade,0,255))
def overlay(c,s):
    im=gs.picture(c,s).copy()
    def draw(road,col):
        pts,z=image_points(c,s,road)
        ok=(z>.4)&(pts[:,0]>-20)&(pts[:,0]<660)&(pts[:,1]>-20)&(pts[:,1]<440)
        runs=np.split(np.flatnonzero(ok),np.where(np.diff(np.flatnonzero(ok))>1)[0]+1)
        for run in runs:
            if len(run)>1:cv2.polylines(im,[np.rint(pts[run]).astype('i4')],False,col,1,cv2.LINE_AA)
    lat=np.linspace(-13.,15.6,280)
    for off in (0,CW[2]):draw(np.c_[CW[0]+CW[1]*lat+off,lat],(30,225,250))
    xx=np.linspace(17.,102.,350)
    for v in (YL,DL):draw(np.c_[xx,np.full(len(xx),v)],(255,215,62))
    return im

def main():
    cv2.setNumThreads(3)
    from road_side_alignment import refine
    local_fit,alignment=refine(CAMERAS,AX,CW,CROSS,YL,DL,float(np.median(coords("front",510,[(0,316),(143,270)])[:,1])))
    SIDE_MODELS.update(local_fit)
    tex,metrics=road_texture()
    metrics["side_crosswalk_check"]={c:{"points":len(check["old"]),
        "before_median_m":float(np.median(check["old"])),"after_median_m":float(np.median(check["new"])),
        "after_max_m":float(max(check["new"]))} for c,check in alignment.items()}
    (OUT/"side_road_projection.json").write_text(json.dumps(alignment,indent=2))
    for name,data,line in [('yellow',YELLOW,YL),('first_lane_divider',DASH1,DL)]:
        err=np.concatenate([yellow_pixels('front',s,data[s],line) for s in (474,510)])
        metrics[name+'_independent_annotation_median_px']=float(np.median(err))
        metrics[name+'_annotation_count']=len(err)
    hold_cross={376:([(29,356),(172,346),(320,330),(510,306)],[(311,411),(466,379),(599,347)]),386:([(18,406),(201,387),(395,364),(559,338)],[])}
    cross_errors=[]
    lat=np.linspace(-14,20,4000)
    for s,edges in hold_cross.items():
        for i,points in enumerate(edges):
            if not points:continue
            uv,z=image_points("front",s,np.c_[CW[0]+CW[1]*lat+i*CW[2],lat])
            cross_errors.extend(np.min(np.linalg.norm(np.array(points)[:,None]-uv[None,z>0],axis=2),axis=1))
    metrics["crosswalk_test_median_px"]=float(np.median(cross_errors))
    metrics["crosswalk_test_point_count"]=len(cross_errors)
    metrics["crosswalk_test_max_px"]=float(max(cross_errors))
    metrics['cross_camera_fitted_crosswalk_median_m']=float(np.median([abs(road[0]-CW[0]-CW[1]*road[1]-i*CW[2]) for c,s,a,b in CROSS for i,pts in enumerate([a,b]) for road in coords(c,s,pts)]))
    print(metrics,flush=True)
    (OUT/'road_metrics.json').write_text(json.dumps(metrics,indent=2))
    output=writer(gs.ROOT/'hw4_road_geometry_5s.mp4','1152x648')
    comparison=writer(gs.ROOT/'hw4_road_geometry_review_5s.mp4','1280x850')
    cap=cv2.VideoCapture(str(gs.ROOT/'hw4_chase_side_detail_5s.mp4'))
    levels=[tex]
    for _ in range(3):levels.append(cv2.pyrDown(levels[-1]))
    for i,s in enumerate(gs.SEQS):
        ok,base=cap.read()
        if not ok:raise EOFError(i)
        im=project_road(levels,i,int(s))
        output.stdin.write(im.tobytes())
        def panel(title,item,height):
            head=np.full((37,640,3),(32,36,37),np.uint8)
            cv2.putText(head,title,(14,25),0,.62,(235,240,240),1,cv2.LINE_AA)
            return np.vstack((head,cv2.resize(item,(640,height),interpolation=cv2.INTER_AREA)))
        top=np.hstack((panel("Earlier chase view",base,360),panel("Road surface and markings",im,360)))
        bottom=np.hstack((panel("Front camera  |  projected road lines",overlay("front",int(s)),416),
            panel("Right pillar  |  projected road lines",overlay("right_pillar",int(s)),416)))
        comparison.stdin.write(np.vstack((top,bottom)).tobytes())
        if i in (0,18,45,89):cv2.imwrite(str(OUT/f'road_{i:02}.jpg'),im)
    for proc in (output,comparison):
        proc.stdin.close()
        if proc.wait():raise RuntimeError("encoding failed")
    cap.release()
if __name__=='__main__':main()
