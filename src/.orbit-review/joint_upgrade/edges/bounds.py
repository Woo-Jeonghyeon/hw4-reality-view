"""Constrain optimization to the spatial support of the measurements, protect sparse extrema.
Fit color, orientation and centers. Restrict the total change of each tangent to a physical scale.
"""
from inspect_scene import *
def clamp_axes(m,initial,scale):
    from numpy.linalg import norm
    out=m.copy()
    g=np.arange(len(m))>=BUDGET
    for j in (3,6):
        a=initial[:,j:j+3];b=m[:,j:j+3]
        delta=b-a
        length=norm(a,axis=1)
        # Keep a tighter thickness budget in a ground tangent to avoid a new upright patch.
        radius=np.minimum(np.where(g,.095,.135),np.where(g,.38,.5)*length)
        factor=np.minimum(1,radius*scale/np.maximum(1e-7,norm(delta,axis=1)))
        out[:,j:j+3]=a+delta*factor[:,None]
        out[g,j+2]=a[g,2]+np.clip(out[g,j+2]-a[g,2],-.009,.009)
    disp=m[:,:3]-initial[:,:3]
    radius=np.where(g,.135,.10)
    out[:,:3]=initial[:,:3]+disp*np.minimum(1,radius/np.maximum(1e-7,norm(disp,axis=1)))[:,None]
    out[:BUDGET,2]=np.maximum(.181,out[:BUDGET,2])
    return out
def clip(source,tag,scale=1):
    m=model(source)
    base=model('base')
    ids=np.load(D/'patch_ids.npy')
    base[ids]=model('patch')[ids]
    out=clamp_axes(m,base,scale)
    print('changed',int((np.abs(m-out).max(1)>1e-5).sum()),'largest axis update',np.linalg.norm((out[:,3:9]-base[:,3:9]).reshape(-1,3),axis=1).max())
    np.save(D/(tag+'.npy'),out)
    sc=Mixed(out)
    evaluate(sc,tag);sc.close()
if __name__=='__main__':clip(*sys.argv[1:3],*map(float,sys.argv[3:]))
