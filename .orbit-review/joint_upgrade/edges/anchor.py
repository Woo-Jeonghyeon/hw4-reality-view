"""Constrain the final fit to independently supported structure, without creating geometry."""
from trust import *
def main(src='constrained_06'):
    choose(src,'lockedpose','stable')
    gather('lockedpose')
    a=model('lockedpose')
    ext=np.load(D/'lockedpose_conflict.npy')
    confidence_v=confidence('lockedpose')
    # A line that actually explains a foreground pixel in several cameras is protected.
    mass=ext[:,:,0];v=ext.sum(1)
    conflict=v[:,1]/(v[:,0]+1e-5)
    verified=(ext[:,:,2]/(mass+.05)>.51)&(mass>1.0)
    target=confidence_v*np.clip((conflict-.02)/.16,0,1)
    target[verified.sum(1)>=2]*=.25
    target[mass.sum(1)<.6]=0
    print('attenuate',int((target>.1).sum()),int((target>.5).sum()),flush=True)
    for factor,name in [(.71,'joint_safe'),(.35,'joint_mild')]:
        m=a.copy()
        m[:BUDGET,12]*=1.-factor*target
        np.save(D/(name+'.npy'),m)
        sc=Mixed(m);evaluate(sc,name);sc.close()
if __name__=='__main__':main()
