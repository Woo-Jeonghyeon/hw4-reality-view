"""Control the drift of the previously fitted high structures at low, ambiguous boundaries.
No hand-selected region, timeline or object. Apply to all six cameras/train frames equally.
"""
from conflict import *
def choose(tag,name,mode):
    base=model();a=model(tag)
    n=BUDGET
    prev=base[:n];new=a[:n]
    raw=np.load(D/'base_votes.npy')[:n]
    total=raw[:,:4].sum(1)
    cover=raw[:,0]/(total+.01)
    lower=(raw[:,2]+raw[:,3])/(total+.01)
    unsure=confidence('limited_05')
    normal=np.cross(prev[:,3:6],prev[:,6:9])
    nz=np.abs(normal[:,2])/np.maximum(np.linalg.norm(normal,axis=1),1e-8)
    # Safer treatment of upright surfaces: do not expand color blobs over the adjacent ground.
    if mode=='ablate':
        new[:]=prev
    elif mode=='prior':
        w=np.minimum(1.,total/3.)*np.clip((cover-.36)/.57,0,1)
        beta=(.04+.19*w)*np.where(nz<.65,.55,1.)
        new[:,:9]=prev[:,:9]+beta[:,None]*(new[:,:9]-prev[:,:9])
        new[:,9:12]=prev[:,9:12]+(.18*w)[:,None]*(new[:,9:12]-prev[:,9:12])
        new[:,12]=prev[:,12]+np.clip(new[:,12]-prev[:,12],-.03,.03)*w
        new[:,12]*=1.-.7*np.clip((lower-.32)*3.,0,1)*unsure
    elif mode=='stable':
        # Fix the silhouette when depth estimates disagree. Only allow appearance changes
        # where the previous object has genuinely consistent support.
        w=np.clip((cover-.55)/.38,0,1)*np.minimum(1.,total/4.)
        beta=np.float32(.10)*w
        new[:,:9]=prev[:,:9]+beta[:,None]*(new[:,:9]-prev[:,:9])
        new[:,9:12]=prev[:,9:12]+(.17*w)[:,None]*(new[:,9:12]-prev[:,9:12])
        new[:,12]=prev[:,12]+np.clip(new[:,12]-prev[:,12],-.02,.015)*w
        new[:,12]*=1.-.55*np.clip((lower-.62)*4.,0,1)*unsure
    else:raise ValueError(mode)
    np.save(D/(name+'.npy'),a)
    print('changed upper',np.any(new!=prev,axis=1).sum(),flush=True)
    sc=Mixed(a);evaluate(sc,name);sc.close()
if __name__=='__main__':
    for mode in sys.argv[2:]:choose(sys.argv[1],mode,mode)
