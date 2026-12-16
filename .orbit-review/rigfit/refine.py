"""Conservative seed resize and radiance-aware silhouette supervision."""
from seeds import *
def compact(m,limit=.008,min_opacity=.04):
    d,_=tree.query(m[:,:2])
    dist=np.sqrt(d*d+(m[:,2]-1.5)**2)
    size=np.maximum(np.linalg.norm(m[:,3:6],axis=1),np.linalg.norm(m[:,6:9],axis=1))
    # Bound the physical radius in the entire swept volume, independent of the output frame.
    cap=limit*np.maximum(dist,2.5)
    factor=np.minimum(1.,cap/size)
    keep=(m[:,12]>min_opacity)&(factor>.24)
    p=m[keep].copy()
    p[:,3:9]*=factor[keep,None]
    print('compact',len(m),'->',len(p),'resized',int((keep&(factor<1)).sum()),'cap',limit)
    return p
def repair(rgb,sem):
    # Refine uncertain sky/tree boundaries by local sky chromaticity and texture.
    sky=(sem==2).astype('u1')
    core=cv2.erode(sky,np.ones((7,7),'u1'))
    if int(core.sum())<2500:return sem
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    mu=cv2.blur(gray,(7,7))
    std=cv2.sqrt(np.maximum(0,cv2.blur(gray*gray,(7,7))-mu*mu))
    ref=cv2.blur(core.astype('f'),(121,91))
    level=cv2.blur(gray*core,(121,91))/np.maximum(.001,ref)
    near=ref>.035
    clean=sem.copy()
    foliage=surface(sem)
    clear=near&(abs(gray-level)<10)&(std<4.)&(mu>96)
    clean[foliage&clear]=2
    adj=cv2.dilate(foliage.astype('u1'),np.ones((13,13),'u1'))!=0
    clean[(sky>0)&adj&near&(gray<level-30)&(std>7)]=4
    return clean
if __name__=='__main__':
    x=compact(np.load(exp/'joint02.npy'))
    np.save(exp/'tight.npy',x)
