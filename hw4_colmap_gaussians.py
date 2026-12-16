"""Refit measured Gaussian footprints against six fixed-pose HW4 source views."""
from gs_drive_inputs import cv2, np, load, HW
from compare_drive_gaussians import fit_group
from hw4_final_calibration_gs import FinalDrive
from hw4_sfm_trajectory import SOURCE, SEQS, rotations
from render_hw4_sfm_comparison import load_scene

COLMAP = SOURCE.parent/'hw4_colmap_rig_20s'
OUT = COLMAP/'gaussian_refit'


def inputs():
    table=np.loadtxt(COLMAP/'trajectory.csv',delimiter=',',skiprows=1)
    np.testing.assert_array_equal(table[:,0],SEQS)
    poses=[{s:(p[:2],r) for s,p,r in zip(SEQS,arr,rotations(arr[:,2]))}
           for arr in (table[:,1:4],table[:,4:])]
    (_,seed),keys,counts=load_scene(poses)
    d=FinalDrive(2)
    # Hold the same planar COLMAP replay fixed for both models, including odd
    # source frames between the 18 Hz output frames.
    idx=np.array(d.ids)-d.first
    for axis in (0,1):
        d.pos[idx,axis]=np.interp(d.ids,SEQS,table[:,4+axis])
    d.yaw[idx]=np.interp(d.ids,SEQS,np.unwrap(table[:,6]))
    return d,seed,keys,counts


def source_sample(d,cam,s,masks):
    im=d.frame(cam,s)
    mask=np.full((416,640),255,np.uint8)
    for obj in masks[cam][str(s)]:
        cv2.fillPoly(mask,[np.asarray(obj['poly'],np.int32)],0)
    uv=(d.maps[cam][1]+.5)/d.image_scale-.5
    valid=cv2.remap(mask,uv,None,cv2.INTER_NEAREST)
    valid=cv2.erode(valid,np.ones((7,7),np.uint8))
    return d.view(cam,s),im,(valid>0)&np.any(im>4,axis=2)


def train():
    OUT.mkdir(exist_ok=True)
    d,seed,keys,counts=inputs()
    masks=load(HW/'vehicle_tracks20_contact/traffic_masks.json')
    rng=np.random.default_rng(778)
    result=seed.copy()
    start=0
    try:
        for i,(key,end) in enumerate(zip(keys,counts)):
            frames=[]
            for s in ([key-4,key] if i else [key]):
                for cam in d.cams:
                    frames.append(source_sample(d,cam,int(s),masks))
            # Each key's six source groups are fit together, including
            # competing splats in camera overlaps. Only past imagery is used.
            visits=[frames[j] for _ in range(3) for j in rng.permutation(len(frames))]
            result[start:end]=fit_group(seed[start:end],visits,rng,4,fit_rotation=True,sample_count=3072,
                                        adaptive=True,background=(.055,.063,.075))
            start=end
            if i%5==0:
                print('trained',i+1,'/ 40',flush=True)
    finally:
        d.close()
    assert np.isfinite(result).all() and start==len(seed)
    tmp=OUT/'model.partial.npz'
    np.savez_compressed(tmp,gaussians=result,frames=keys,prefix_sizes=counts)
    tmp.replace(OUT/'model.npz')
    print('model saved',len(result),flush=True)


if __name__=='__main__':
    train()
