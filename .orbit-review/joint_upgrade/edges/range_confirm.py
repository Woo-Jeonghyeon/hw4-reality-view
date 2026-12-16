"""Switch in world distance. Evaluate withheld pixels without ever reading their labels in the gate."""
from range_gate import *
def confirm():
    g=[np.load(D/(s+'_geo.npy')) for s in ('base','lockedpose')]
    new=quantized('lockedpose');patch=np.load(D/'patch_ids.npy')
    sc=Fade(new,patch)
    out={}
    for name,a,b in [('match',12,16),('ramp',12,14)]:
        sc.params=(float(a),float(b),0.)
        val=check(sc);out[name]=val
        report({name:val},g)
        evaluate(sc,'trial_'+name,'val',False)
    np.savez(D/'range_confirm.npz',**out)
    sc.close()
if __name__=='__main__':confirm()
