"""Range experiment. No RGB blending, no additional objects. Distances relative to rig throughout."""
from range_test import *
@lru_cache(None)
def makegate():
    return Module(r"""
extern "C" __global__ void fade(int n,float *scene,const int *ids,const float *alpha,float x,float y,float a,float b,float floor){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=n)return;
 int i=ids[j]*13;
 float dx=scene[i]-x,dy=scene[i+1]-y;
 float t=fminf(1.f,fmaxf(0.f,(sqrtf(dx*dx+dy*dy)-a)/(b-a)));
 scene[i+12]=alpha[j]*(1.f-(1.f-floor)*t*t*(3.f-2.f*t));
}
""")
class Fade(Mixed):
    def __init__(self,m,pts):
        super().__init__(m)
        self.pcount=len(pts); self.pid=Buf(pts.astype('i4')); self.orig=Buf(m[pts,12].copy())
    def prepare(self,k,c,custom=None):
        co=EXPOSURES[k]
        makegate().fade(self.pcount,self.pcount,self.data,self.pid,self.orig,float(co[0]),float(co[1]),*self.params)
        super().prepare(k,c,custom)
def score():
    g=[np.load(D/(s+'_geo.npy')) for s in ('base','lockedpose')]
    new=quantized('lockedpose');patch=np.load(D/'patch_ids.npy')
    sc=Fade(new,patch)
    out={}
    for name,a,b,w in [('native',12,20,1),('rig',12,20,0),('reduced',12,20,.10),('occlusion',10,16,0),('closer',8,14,0),('no_patch',-2,-1,0)]:
        sc.params=(float(a),float(b),float(w))
        val=check(sc)
        out[name]=val
        report({name:val},g)
        if name=='native':assert np.max(np.abs(val[:,2]-g[1][:,6]))<.003
        evaluate(sc,'trial_'+name,'val',False)
    np.savez(D/'range_metrics.npz',**out)
    sc.close()
if __name__=='__main__':score()
