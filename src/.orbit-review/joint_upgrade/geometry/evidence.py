"""Back-project thin structure tracks only where raw observations are mutually consistent."""
from track import *
import warnings

HEIGHT=np.arange(.2,6.05,.045)
N=len(HEIGHT)
OFF=np.arange(-24,25)/12.
SIGNED_CLASSES=np.array([0,1,4,5,7,8,16,17,18,25,32,38,43,46,48,51,53,61,66,68,72,87,93,94,101,104,128,136,140])
STATIC=np.isin(np.arange(256),SIGNED_CLASSES)
CAMS=['left_pillar','right_pillar','front']
@lru_cache(maxsize=72)
def image(c,k):
    # Limit resident camera data to 72 training frames irrespective of route length.
    ids=FRAMES[c]
    i=np.searchsorted(ids,k)
    if i==len(ids) or ids[i]!=k:raise ValueError((c,k))
    return np.load(HERE/(c+'.npy'),mmap_mode='r')[i].copy()
class Camera:
    def __init__(self,cam):self.cam=cam
    def __getitem__(self,k):return image(self.cam,int(k))
@lru_cache(maxsize=None)
def cache(c):
    return Camera(c)
@lru_cache(maxsize=None)
def camera(k,c):
    return cal(k,c)
def tracks(c):
    return [Track(**s) for s in json.loads((HERE/f'{c}_tracks.json').read_text())]

def measures(tr, c, span=60):
    # Geometric visibility first. Additional views did not vote in the initial triangulation.
    P=tr.xyz()
    result=[]
    for k in FRAMES[c]:
        if k<tr.frames[0]-span or k>tr.frames[-1]+span:continue
        eye,R=camera(k,c)
        q=P-eye
        h,r,z=R@q
        if z<2.3 or z>44 or abs(h)>1.2*z: continue
        middle,depth=proj(k,c,P)
        if not 8<middle[0]<631 or not 30<middle[1]<380:continue
        rho=np.linalg.norm(q[:2])
        if tr.width*K[c][0]/rho<3.5: continue
        xaxis=np.array([q[1],-q[0],0.])/rho
        result.append((int(k),c,xaxis))
    return result

def ribbons(obs, xyz, w):
    # Rectify per-view profile through the estimated world-space axis.
    # No static colors are sampled at assumed world locations without support checks.
    rgb=[];sem=[];valid=[]
    for k,c,right in obs:
        im=cache(c)[k]
        uv,z=proj(k,c,xyz[:,None,:]+w*right*OFF[None,:,None])
        uv=uv.astype('f')
        s=cv2.remap(im,uv,None,cv2.INTER_LINEAR)
        rgb.append(s[:,:,:3].astype('f'))
        sem.append(cv2.remap(im[:,:,3],uv,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=254))
        valid.append((z>1.5)&(uv[:,:,0]>2)&(uv[:,:,0]<637)&(uv[:,:,1]>2)&(uv[:,:,1]<338))
    return np.array(rgb),np.array(sem),np.array(valid)
def mean_rows(y,size):
    # vertical moving mean over neighboring heights, preserving the profile at each height
    z=np.cumsum(np.pad(y,((0,0),(size,size+1),(0,0)),'edge'),axis=1)
    return (z[:,2*size+1:]-z[:,:-2*size-1])/(2*size+1)
def measurements(tr, obs, xyz, w):
    rgb,sem,valid=ribbons(obs,xyz,w)
    lum=(rgb[:,:,:,1]*.63+rgb[:,:,:,0]*.3+rgb[:,:,:,2]*.07)*tr.sign
    lum=mean_rows(lum,2)
    # Evaluate narrow, medium and broad silhouettes to support perspective changes.
    lumin=(lum[:,:,2:]+2.*lum[:,:,1:-1]+lum[:,:,:-2])*.25
    median=lumin[:,:,14:-14]
    score=np.full(median.shape,-1e5,'f')
    for radius in (6,9,13):
        left=lumin[:,:,14-radius:-14-radius]
        right=lumin[:,:,14+radius:-14+radius]
        diff=np.minimum(left,right)*.7+(left+right)*.15-median
        score=np.maximum(score,diff)
    vv=valid[:,:,15:34]&(sem[:,:,15:34]!=254)
    score[~vv]=-1e5
    corr=score-24.*np.abs(OFF[None,None,15:34])**1.4
    ids=np.argmax(corr,axis=2)
    take=lambda a:np.take_along_axis(a,ids[:,:,None],axis=2)[:,:,0]
    delta=OFF[ids+15]*w
    contrast=take(score)
    shift=np.exp(-3*(delta/w)**2)
    wt=np.clip((contrast-8.)/42,0,1)*shift
    return delta,wt,score[:,:,9],sem,rgb,valid
def refine(tr, obs):
    # Triangulation only permits locally consistent displacement updates. Solve in shared world XY.
    xyz=np.zeros((N,3))
    xyz[:,2]=HEIGHT
    xyz[:,:2]=tr.xy
    w=tr.width
    normals=np.array([o[2] for o in obs])[:,:2]
    source=np.array([c==tr.source for k,c,_ in obs])
    # Prevent many small far observations in a different camera from overriding high-parallax fits.
    baseline=np.array([np.linalg.norm(camera(k,c)[0]-tr.xyz()) for k,c,_ in obs])
    pri=np.where(source,1.,.5)*np.clip(10./baseline,.28,1.)
    A=np.column_stack((np.repeat(normals,N,axis=0),np.repeat(normals,N,axis=0)*np.tile(HEIGHT-1.50,len(obs))[:,None]))
    params=np.zeros(4)
    for i in range(3):
        d,weight,scores,sem,rgb,valid=measurements(tr,obs,xyz,w)
        if i==2:break
        valid_z=np.clip(1.-abs(HEIGHT-1.5)/3,0,1)
        wt=(weight*pri[:,None]*valid_z[None,:]).ravel()
        reg=np.diag([3.,3.,19.,19.])
        reg*=max(.6,np.sum(wt)/150)
        resid=np.linalg.solve(A.T@(A*wt[:,None])+reg,A.T@(wt*d.ravel())-reg@params)
        params+=resid*.95
        params[:2]=np.clip(params[:2],-.45*w,.45*w)
        params[2:]=np.clip(params[2:],-.15,.15)
        xyz[:,:2]=tr.xy+params[:2]+(HEIGHT-1.5)[:,None]*params[2:]
    return xyz,params,d,weight,scores,sem,rgb,valid

def summarize_score(tr):
    obs=measures(tr,tr.source)+measures(tr,'front',75)
    if len(obs)<3:return None
    xyz,params,d,wt,scores,sem,rgb,valid=refine(tr,obs)
    valid_row=valid[:,:,24]&(sem[:,:,24]!=254)
    # Support by visible surface labels; allow a small fraction of boundary labels if other views agree.
    sup=(scores>14)&STATIC[sem[:,:,24]]&valid_row
    visible=(valid_row& (HEIGHT[None,:]<3.3)).sum(axis=1)
    ok=(sup&(HEIGHT[None,:]<3.3)).sum(axis=1)>=np.maximum(12,.34*visible)
    cidx=np.array([c==tr.source for k,c,r in obs])
    strong=ok&cidx
    others=ok&~cidx
    test=cidx&(visible>=35)
    consecutive=np.longdouble(0)
    core=((sup.sum(axis=0)>=2)&(HEIGHT<3.5))
    heights=np.flatnonzero(core)
    total=len(heights)
    extent=(np.ptp(heights)+1)*.045 if total else 0.
    ratio=float(strong.sum()/max(1,test.sum()))
    interesting=bool(strong.sum()>=3 and ratio>=.46 and extent>1.05)
    return interesting,[strong.sum(),test.sum(),others.sum(),(~cidx).sum(),total,np.round(extent,2)],(tr,obs,xyz,params,d,wt,scores,sem,rgb,valid)
if __name__=='__main__':
    import sys
    for c in sys.argv[1:] or CAMS[:2]:
        print(c)
        start=time.time()
        for i,tr in enumerate(tracks(c)):
            if tr.sign<0:continue
            res=summarize_score(tr)
            if res is None:continue
            hit,evidence,data=res
            print(('*' if hit else ' '),i,tr.frames[0],np.round(tr.xy,2),round(tr.width,2),evidence, np.round(data[3],3))
        print('elapsed',time.time()-start)
