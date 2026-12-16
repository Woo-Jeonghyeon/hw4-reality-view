"""Register the two ends of photographed stripes across acquisition-time seams."""
import base64
import json
import sys

from hw4_photo_lane_handoff import OUT,COLMAP,GROUND,CELL,cv2,np,paint,label_canvas,writer
from hw4_photo_road import VISIBLE
from hw4_sfm_trajectory import rotations,indices
from evaluate_hw4_colmap_gaussians import Reader,pillar_samples
from compare_drive_gaussians import write_csv
from render_hw4_chase_ego_left42 import outlines


class ObservationTimes:
    """Version of the last changed observed colour at each 4 cm road texel."""
    def __init__(self, directory=None):
        self.dir=directory or COLMAP/'gpu_road_view'
        grid=self.load('map',39)
        self.origin=np.array(grid['origin']);self.tile=grid['tile']
        assert grid['cell']==CELL
        nx,ny=np.max([list(map(int,k.split(','))) for k in grid['tiles']],axis=0)+1
        self.stamps=np.zeros((ny*self.tile,nx*self.tile),'u1')
        self.previous={}
        self.key=-1

    def load(self,name,k):
        return json.loads((self.dir/f'{name}_{k:02d}.js').read_text().split('=',1)[1].rstrip(';\n\r '))

    def at(self,k,pos,rot):
        while self.key<k:
            self.key+=1
            for name,data in self.load('tiles',self.key).items():
                tx,ty=map(int,name.split(','))
                decoded=cv2.imdecode(np.frombuffer(base64.b64decode(data),'u1'),cv2.IMREAD_UNCHANGED)
                patch=decoded[1:-1,1:-1].copy()
                valid=patch[:,:,3]>0
                change=valid if name not in self.previous else valid&np.any(patch!=self.previous[name],axis=2)
                y,x=ty*self.tile,tx*self.tile
                self.stamps[y:y+self.tile,x:x+self.tile][change]=self.key+1
                self.previous[name]=patch
        world=GROUND[:,:,:2]@rot.T+pos
        uv=((world-self.origin)/CELL).astype('f')
        im=cv2.remap(self.stamps,uv,None,cv2.INTER_NEAREST)
        im[~VISIBLE]=0
        return cv2.medianBlur(im,3)


def endpoint(xs,ys,bottom):
    levels=np.unique(ys);levels=levels[-18:] if bottom else levels[:18]
    mids=[]; widths=[]
    for y in levels:
        xx=xs[ys==y]; widths.append(xx.max()-xx.min()+1);mids.append(np.median(xx))
    if len(mids)<8 or np.median(widths)>16:return None
    m,b=np.polyfit(levels,mids,1);errs=np.abs(m*levels+b-mids)
    good=errs<2.5
    if good.sum()<8 or good.mean()<.75 or abs(m)>2.5:return None
    m,b=np.polyfit(levels[good],np.array(mids)[good],1)
    return float(m),float(b),float(levels[-1] if bottom else levels[0]),float(np.median(widths))


def segments(im,owner):
    yellow,white=paint(im)
    b,g,r=im.astype('i2').transpose(2,0,1)
    yellow|=((r+g)/2-b>21)&(r>b+10)
    out=[]
    for kind,mask in enumerate((yellow,white)):
        for label in np.unique(owner[mask]):
            if not label:continue
            valid=(owner==label)&mask;valid[:140]=False
            if valid.sum()<16:continue
            n,lab,stats,_=cv2.connectedComponentsWithStats(valid.astype('u1'))
            for j in range(1,n):
                x,y,w,h,a=stats[j]
                if h<8 or a<15 or w/h>3:continue
                ys,xs=np.where(lab[y:y+h,x:x+w]==j);xs+=x;ys+=y
                top=endpoint(xs,ys,False);bottom=endpoint(xs,ys,True)
                if top and bottom:out.append((kind,label,top,bottom))
    return out


def visible_endpoint(mask,line,cy,step):
    ys=[];xs=[]
    for distance in range(4,17):
        y=round(cy)+step*distance
        if not 0<=y<mask.shape[0]:continue
        expected=line[0]*y+line[1]
        lo=max(0,int(expected)-8);hi=min(mask.shape[1],int(expected)+10)
        if lo>=hi:continue
        hits=np.flatnonzero(mask[y,lo:hi])+lo
        if not len(hits):continue
        runs=np.split(hits,np.flatnonzero(np.diff(hits)>1)+1)
        center=min((np.mean(run) for run in runs),key=lambda x:abs(x-expected))
        ys.append(y);xs.append(center)
    if len(ys)<8:return None
    return np.polyval(np.polyfit(ys,xs,1),cy)


def register(im,owner,ego,frame):
    paths=segments(im,owner); proposals=[]
    visible=paint(im)
    for i,(kind,label,top,end) in enumerate(paths):
        for j,(other,label2,start,bot) in enumerate(paths):
            if kind!=other or label==label2:continue
            gap=start[2]-end[2]
            if gap < -2 or gap>7:continue
            y=.5*(start[2]+end[2]); xa=end[0]*y+end[1];xb=start[0]*y+start[1]
            delta=xb-xa;angle=abs(np.arctan(end[0])-np.arctan(start[0]))
            if not (1.6<=abs(delta)<=19 and angle<np.deg2rad(12)):continue
            if abs(end[3]-start[3])>max(4,.9*max(end[3],start[3])):continue
            xi=np.clip(np.rint([xa,xb]).astype(int),0,639)
            if np.linalg.norm(GROUND[round(y),xi[0],:2]-GROUND[round(y),xi[1],:2])>.65:continue
            seen_a=visible_endpoint(visible[kind],end,y,-1)
            seen_b=visible_endpoint(visible[kind],start,y,1)
            if seen_a is None or seen_b is None:continue
            measured=seen_b-seen_a
            if abs(measured)<2 or abs(measured-delta)>max(3,abs(delta)*.45):continue
            delta=measured
            # Older observations anchor the seam. Only move samples of the
            # newer exposure; no photograph is synthesized across a missing dash.
            upper=label>label2
            side=end if upper else start
            newer=label if upper else label2
            # During a handoff the stamp identifies the incoming photograph
            # before its stripe dominates the displayed blend.
            if newer==frame//9+1 and frame>=9:
                ramp=np.clip((((frame%9)+1)/9-.45)/.35,0,1)
                delta*=ramp*ramp*(3-2*ramp)
                if abs(delta)<.5:continue
            extent=end[2]-top[2] if upper else bot[2]-start[2]
            proposals.append((abs(delta)+abs(gap)*.8+angle*14,i,j,kind,newer,
                              side,y,delta if upper else -delta,upper,extent))
    result=im.copy();used=set();accepted=[]
    b,g,r=im.astype('i2').transpose(2,0,1)
    yellow=((r+g)/2-b>18)&(r>b+9)
    protected=cv2.dilate(yellow.astype('u1'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))
    written=np.zeros_like(ego)
    for _,i,j,kind,label,line,cy,dx,upper,extent in sorted(proposals,key=lambda p:(p[3],p[0])):
        if (i,'end') in used or (j,'start') in used:continue
        used.update([(i,'end'),(j,'start')])
        m,b,_,width=line
        span=min(max(38,min(90,5*abs(dx)+20)),max(12,extent-4))
        band=max(12,abs(dx)+width*2)
        y0=max(0,int(cy-span if upper else cy-5));y1=min(360,int(cy+5 if upper else cy+span)+1)
        x0=max(0,int(min(m*y0+b,m*y1+b)-3*band));x1=min(640,int(max(m*y0+b,m*y1+b)+3*band)+1)
        yy,xx=np.mgrid[y0:y1,x0:x1].astype('f')
        flat=min(12,span*.35)
        t=np.clip((abs(yy-cy)-flat)/(span-flat),0,1);along=1-t*t*(3-2*t)
        center=m*yy+b+dx*along
        u=np.clip((abs(xx-center)-band)/(band*1.25),0,1)
        shift=dx*along*(1-u*u*(3-2*u))
        mx=(xx-shift).astype('f')
        sampled=cv2.remap(im,mx,yy,cv2.INTER_LINEAR)
        region=np.s_[y0:y1,x0:x1]
        valid=(owner[region]==label)&(cv2.remap(owner,mx,yy,cv2.INTER_NEAREST)==label)&~ego[region]
        valid&=(abs(shift)>.04)&~written[region]
        if kind==1:
            valid&=(protected[region]==0)&(cv2.remap(protected,mx,yy,cv2.INTER_NEAREST)==0)
        if not valid.any():continue
        written[region]|=valid
        result[y0:y1,x0:x1][valid]=sampled[valid]
        accepted.append((kind,float(cy),float(dx),int(label)))
    return result,accepted


def main():
    times=ObservationTimes();traj=np.loadtxt(COLMAP/'trajectory.csv',delimiter=',',skiprows=1)
    ego=np.zeros((360,640),'u1');cv2.fillConvexPoly(ego,outlines()[1],1);ego=ego.astype(bool)
    test='--probe' in sys.argv
    if test:
        i=47;stamp=times.at(i//9,traj[i,4:6],rotations(np.array([traj[i,6]]))[0])
        z=np.load(OUT/'seam_47.npz');im=z['before'];after,pairs=register(im,stamp,ego,i)
        np.savez_compressed(OUT/'registered_47.npz',before=im,after=after,old_owner=z['old_owner'],new_owner=stamp)
        print('stamp',stamp[212,225],stamp[228,201], 'pairs',pairs)
        print('segments',[(int(k),int(l),np.round(t,1).tolist(),np.round(b,1).tolist()) for k,l,t,b in segments(im,stamp) if k==0])
        return
    cap=cv2.VideoCapture(str(OUT/'photo_lane_ab_20s.mp4'));assert cap.get(7)==360
    out=OUT/'photo_lane_registered_20s.mp4';tmp=out.with_suffix('.partial.mp4');proc=writer(tmp,'1280x398')
    heading=label_canvas(1280,38,[(10,4,'기존 사진 노면',20,(235,240,244)),(650,4,'사진 접합부 차선 정합',20,(235,240,244))])
    rows=[];checks=[]
    pillar=Reader("left_pillar",indices()["left_pillar"])
    try:
        for i,row in enumerate(traj):
            ok,panel=cap.read();assert ok
            old=panel[38:,:640].copy()
            stamp=times.at(i//9,row[4:6],rotations(np.array([row[6]]))[0])
            new,pairs=register(old,stamp,ego,i)
            xy=pillar_samples(pillar.read(int(row[0])))
            check=dict(frame=i,samples=len(xy))
            for name,img in (('before',old),('after',new)):
                dist=cv2.distanceTransform((~paint(img)[0]).astype('u1'),cv2.DIST_L2,5)
                check[name]=int((dist[xy[:,1],xy[:,0]]<=4).sum()) if len(xy) else 0
            checks.append(check)
            compared=np.vstack((heading,np.hstack([old,new])))
            cv2.putText(compared,f'{i/18:.2f} s',(1165,26),0,.6,(240,240,240),1,cv2.LINE_AA)
            proc.stdin.write(compared.tobytes())
            for kind,y,dx,label in pairs:rows.append(dict(frame=i,colour=('yellow','white')[kind],y=y,dx=dx,key=label-1))
            if i in (47,126,306):
                cv2.imwrite(str(OUT/f'registered_{i}.jpg'),compared,[cv2.IMWRITE_JPEG_QUALITY,97])
                np.savez_compressed(OUT/f'registered_{i}.npz',before=old,after=new,old_owner=stamp,new_owner=stamp)
    finally:
        cap.release();pillar.cap.release();proc.stdin.close();proc.wait()
    assert proc.returncode==0
    cap=cv2.VideoCapture(str(tmp));assert cap.get(5)==18 and sum(cap.read()[0] for _ in range(361))==360;cap.release();tmp.replace(out)
    write_csv(OUT/'registered_seams.csv',rows)
    write_csv(OUT/'registered_pillar.csv',checks)
    print('seams',len(rows),'frames',len(set(r['frame'] for r in rows)))
    from check_hw4_selective_density import check_panels
    check_panels(out,('before','after'),38,398,lambda i:f'registered_{i}.jpg','registered_source_checks')

if __name__=='__main__':
    main()
