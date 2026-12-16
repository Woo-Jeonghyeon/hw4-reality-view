"""Limit unsupported opacity on sky rays separately from near-ground rays, using training data."""
from responsibility import *
def balance(m,evidence,k):
    pos,sky,road,_=evidence.sum(0).T
    # Preserve foreground evidence from close views. Motion-masked and unlabelled
    # pixels are not negative examples. Road/grass uncertainty is much larger than sky.
    normal=pos+sky+road+.38
    sky_risk=smoothstep((sky/normal-.058)/.42)
    road_risk=smoothstep((road/normal-.11)/.55)
    dominant=np.max(evidence[:,:,0],axis=0)
    corroborated=(evidence[:,:,0]>1.).sum(axis=0)>=2
    q=smoothstep(dominant/9.)
    scale=(1.-.32*q-.18*corroborated)
    out=m.copy()
    out[:,12]=np.maximum(.001,m[:,12]*np.exp(-k*scale*(sky_risk+.31*road_risk)))
    changed=int(((m[:,12]-out[:,12])>.05).sum())
    print('alpha reduced >.05',changed,flush=True)
    return out
if __name__=='__main__':
    set_pose()
    parent,tag=sys.argv[1:3]
    m=load_model(parent)
    cache=HOME/(parent+'_support.npy')
    if not cache.exists():np.save(cache,measure(m))
    evidence=np.load(cache)
    views=list(raw_views())
    for x in sys.argv[3:]:
        name=tag+'_'+x
        out=balance(m,evidence,float(x)/100.)
        np.save(candidate_file(name),out)
        scene=renderer.Scene(out,training=False)
        validate(scene,views,name,True)
        scene.close()
