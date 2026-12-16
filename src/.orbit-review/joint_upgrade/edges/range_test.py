"""Measured effects at matched tracks. Do not move unrelated samples between reserve slots."""
from inspect_scene import *
from planes import partition
def quantized(tag):
    m=model(tag)
    m[:,3:9]=m[:,3:9].astype('f2');m[:,9:]=np.rint(m[:,9:]*255)/255.
    return m
def rows():
    _,tracks=partition()
    for c in ds.cams:
        for k in np.unique(tracks[:,10]).astype(int):
            v=tracks[(tracks[:,11]==ds.cams.index(c))&(tracks[:,10]==k)]
            if len(v):yield k,c,v
def check(sc):
    result=[]
    for k,c,v in rows():
        sc.examine(k,c)
        x,y=np.rint(v[:,3:5]).astype(int).T
        g,h,z,z2=sc.facts.get()[y,x].T
        result.append(np.c_[g,h,z/np.maximum(g+h,.001),z2/np.maximum(g+h,.001)])
    return np.vstack(result)
def report(variants,g):
    old,new=g
    ok=(old[:,4]>.65)&(new[:,4]>.65)
    far=ok&(old[:,2]==4)&(old[:,3]>=20)
    near=ok&(old[:,2]==4)&(old[:,3]<12)
    for key,vals in variants.items():
        est=vals[:,2]
        err=np.abs(est-old[:,3])
        print(key,'near far median,mean far,change from 3 mean, z spread, p90, weak coverage',
            np.round([np.median(err[near]),np.median(err[far]),err[far].mean(),np.mean((est-new[:,6])[far]),
            np.median(np.sqrt(np.maximum(0,vals[far,3]-est[far]**2))),np.percentile(err[far],90),np.sum(vals[far,0]<.65)],4),flush=True)
def main():
    g=[np.load(D/(s+'_geo.npy')) for s in ('base','lockedpose')]
    base,new=[quantized(k) for k in ['base','lockedpose']]
    allocated=np.load(D/'dense_ids.npy')
    ground=np.arange(len(base))>=BUDGET
    normal=ground.copy();normal[allocated]=False
    sc=Mixed(new)
    out={}
    for name,idx,col in [('new',None,None),('old',slice(None),slice(None)),('old_upper',~ground,slice(None)),
          ('old_ground',ground,slice(None)),('old_centers',normal,slice(0,3)),('old_axes',normal,slice(3,9)),
          ('old_alpha',normal,12),('old_slots',allocated,slice(None)),('old_verge_alloc',np.load(D/'patch_ids.npy'),slice(None)),('old_road_alloc',np.load(D/'dense_road.npy'),slice(None)),
          ('old_shape_opacity',normal,slice(3,13))]:
        m=new.copy()
        if idx is not None:m[idx,col]=base[idx,col]
        sc.data.put(m)
        val=check(sc)
        out[name]=val
        report({name:val},g)
        if name in ('new','old'):
            ref=g[0 if name=='old' else 1]
            assert np.max(np.abs(val[:,2]-ref[:,6]))<.003
    np.savez(D/'range_ablation.npz',**out)
    sc.close()
if __name__=='__main__':main()
