"""COLMAP SIFT, verified matching, triangulation and fixed-rig bundle adjustment."""
import argparse
import json
from pathlib import Path

from hw4_sfm_trajectory import CAMS, KEYS, SEQS, HW, MODELS, SOURCE, Reader, basis, cv2, indices, load, np, rotations, telemetry
import pycolmap as pc

DEST = SOURCE.parent / "hw4_colmap_rig_20s"
WORK = DEST / "intermediate"
IMAGES = WORK / "images"
DB = WORK / "features.db"


def mount(cam):
    m = MODELS[cam]
    r = basis(*m[1:4])
    return pc.Rigid3d(np.c_[r, -r @ np.r_[m[6:8], m[4]]])


def prepare():
    masks = load(HW/"vehicle_tracks20_contact/traffic_masks.json")
    maps = indices()
    opts = pc.FeatureExtractionOptions(num_threads=4)
    opts.sift.max_num_features=1300
    for cam in CAMS:
        names=[]
        folder=IMAGES/cam
        folder.mkdir(exist_ok=True,parents=True)
        maskdir=WORK/"masks"/cam
        maskdir.mkdir(exist_ok=True,parents=True)
        rd=Reader(cam,maps[cam])
        try:
            for s in KEYS:
                name=f"{s:04}.jpg"
                names.append(f"{cam}/{name}")
                im=rd.read(s)
                excluded=cv2.inRange(cv2.cvtColor(im,cv2.COLOR_BGR2HSV),(8,28,55),(45,255,255))
                for obj in masks[cam][str(s)]:
                    cv2.fillPoly(excluded,[np.asarray(obj['poly'],np.int32)],255)
                if cam in ('front','left_pillar'):
                    excluded[198:]=255
                assert cv2.imwrite(str(maskdir/(name+'.png')),255-cv2.dilate(excluded,np.ones((13,13),'uint8')))
                assert cv2.imwrite(str(folder/name),im,[cv2.IMWRITE_JPEG_QUALITY,97])
        finally:
            rd.cap.release()
        m=MODELS[cam]
        reader=pc.ImageReaderOptions(camera_model='SIMPLE_DIVISION',camera_params=f'{m[0]},320,208,{-m[5]}',
                                     mask_path=WORK/'masks')
        pc.extract_features(DB,IMAGES,names,pc.CameraMode.PER_FOLDER,reader,opts,pc.Device.cpu)
        print('COLMAP SIFT',cam,flush=True)
    cfg=[]
    for cam in CAMS:
        c=pc.RigConfigCamera(image_prefix=cam+'/',ref_sensor=(cam=='front'))
        if not c.ref_sensor:
            c.cam_from_rig=mount(cam)*mount('front').inverse()
        cfg.append(c)
    with pc.Database.open(DB) as db:
        pc.apply_rig_config([pc.RigConfig(cameras=cfg)],db)
    pairs=[]
    for i,s in enumerate(KEYS):
        for ci,cam in enumerate(CAMS):
            src=f'{cam}/{s:04}.jpg'
            for step in (1,2,4):
                if i+step<len(KEYS):
                    pairs.append(f'{src} {cam}/{KEYS[i+step]:04}.jpg')
            for other in CAMS[ci+1:]:
                if np.dot(basis(*MODELS[cam][1:4])[2],basis(*MODELS[other][1:4])[2])>.1:
                    pairs.append(f'{src} {other}/{s:04}.jpg')
    pair_file=WORK/'pairs.txt'
    pair_file.write_text('\n'.join(pairs)+'\n')
    pc.match_image_pairs(DB,pc.FeatureMatchingOptions(num_threads=4),
                         pc.ImportedPairingOptions(match_list_path=pair_file,block_size=80),
                         device=pc.Device.cpu)


def seed():
    poses=telemetry()
    rec=pc.Reconstruction()
    with pc.Database.open(DB) as db:
        for camera in db.read_all_cameras():
            rec.add_camera(camera)
        for rig in db.read_all_rigs():
            rec.add_rig(rig)
        ims={im.image_id:im for im in db.read_all_images()}
        for f in db.read_all_frames():
            members=[ims[d.id] for d in f.data_ids]
            assert len(members)==6
            seq=int(Path(members[0].name).stem)
            p=poses[np.searchsorted(SEQS,seq)]
            r=np.eye(3)
            r[:2,:2]=rotations([p[2]])[0].T
            f.rig_from_world=mount('front')*pc.Rigid3d(np.c_[r,-r@np.r_[p[:2],0]])
            rec.add_frame(f)
            for im in members:
                im.frame_id=f.frame_id
                rec.add_image(im)
            rec.register_frame(f.frame_id)
    assert rec.num_reg_frames()==len(KEYS) and rec.num_cameras()==6 and rec.num_rigs()==1
    opts=pc.IncrementalPipelineOptions(fix_existing_frames=True,ba_refine_sensor_from_rig=False,
          ba_refine_extra_params=False,ba_refine_focal_length=False,ba_refine_principal_point=False,
          extract_colors=False,num_threads=4,random_seed=4)
    tmp=WORK/'triangulated'
    tmp.mkdir(exist_ok=True)
    rec=pc.triangulate_points(rec,DB,IMAGES,tmp,options=opts)
    print('Triangulated',rec.summary(),flush=True)


def pose_series(rec):
    poses=[]
    for s in KEYS:
        cam=rec.find_image_with_name(f'front/{s:04}.jpg')
        ego=(mount('front').inverse()*cam.cam_from_world()).inverse()
        r=ego.rotation.matrix()
        poses.append([*ego.translation[:2],np.arctan2(r[0,1],r[1,1])])
    poses=np.array(poses)
    poses[:,2]=np.unwrap(poses[:,2])
    return poses


def validation(rec,tracks,planar):
    mats={}
    for iid,im in rec.images.items():
        cam=Path(im.name).parent.name
        i=np.searchsorted(KEYS,int(Path(im.name).stem))
        p=planar[i]
        r=np.eye(3)
        r[:2,:2]=rotations([p[2]])[0].T
        mats[iid]=(mount(cam)*pc.Rigid3d(np.c_[r,-r@np.r_[p[:2],0.]])).matrix()
    errors=[]
    for track in tracks:
        # Predict the middle observation from the other exposures of a track
        # excluded wholesale from the bundle adjustment.
        j=len(track)//2
        train=track[:j]+track[j+1:]
        xyz=pc.triangulate_multi_view_point([mats[i] for i,_,_ in train],
                                            np.stack([ray for _,ray,_ in train]))
        iid,_,pixel=track[j]
        m=mats[iid]
        uv=None if xyz is None else rec.images[iid].camera.img_from_cam(m[:,:3]@xyz+m[:,3])
        errors.append(1e3 if uv is None else np.linalg.norm(uv-pixel))
    return float(np.median(errors))


def fit():
    seed_model=pc.Reconstruction(WORK/'triangulated')
    series=telemetry()
    prior=series[np.searchsorted(SEQS,KEYS)]
    np.testing.assert_allclose(pose_series(seed_model),prior,atol=1e-6)
    cid={im.camera_id:im.name.split('/')[0] for im in seed_model.images.values()}
    for i,c in seed_model.cameras.items():
        m=MODELS[cid[i]]
        np.testing.assert_allclose(c.params,[m[0],320.,208.,-m[5]],atol=1e-9)
    rng=np.random.default_rng(743)
    tests=[]
    for pid in rng.permutation(sorted(seed_model.point3D_ids())):
        point=seed_model.points3D[pid]
        if point.track.length()<4:
            continue
        track=[]
        for el in point.track.elements:
            im=seed_model.images[el.image_id]
            pixel=im.points2D[el.point2D_idx].xy.copy()
            ray=np.r_[im.camera.cam_from_img(pixel),1.]
            track.append((el.image_id,ray/np.linalg.norm(ray),pixel))
        track.sort(key=lambda row: int(Path(seed_model.images[row[0]].name).stem))
        tests.append(track)
        seed_model.delete_point3D(pid)
        if len(tests)==400:
            break
    assert len(tests)>=100
    base_score=validation(seed_model,tests,prior)
    best=None
    scores={}
    for stride in (9,18):
        rec=pc.Reconstruction(seed_model)
        conf=pc.BundleAdjustmentConfig()
        for i in rec.reg_image_ids():
            conf.add_image(i)
        for s in np.unique(np.r_[KEYS[::stride],KEYS[-1]]):
            conf.set_constant_rig_from_world_pose(rec.find_image_with_name(f'front/{s:04}.jpg').frame_id)
        opts=pc.BundleAdjustmentOptions(refine_focal_length=False,refine_extra_params=False,
              refine_principal_point=False,refine_sensor_from_rig=False,min_track_length=3)
        opts.ceres.use_gpu=False
        opts.ceres.solver_options.num_threads=4
        opts.ceres.solver_options.max_num_iterations=60
        ba=pc.create_default_bundle_adjuster(opts,conf,rec)
        summary=ba.solve()
        assert summary.is_solution_usable(),summary.brief_report()
        for i,c in rec.cameras.items():
            np.testing.assert_array_equal(c.params,seed_model.cameras[i].params)
        for rig_id,rig in rec.rigs.items():
            for sensor in rig.sensor_ids():
                if sensor==rig.ref_sensor_id:
                    continue
                np.testing.assert_allclose(rig.sensor_from_rig(sensor).matrix(),
                     seed_model.rigs[rig_id].sensor_from_rig(sensor).matrix(),atol=1e-12)
        planar=pose_series(rec)
        score=validation(rec,tests,planar)
        scores[str(stride)]=score
        print('anchor stride',stride,'held-out px',score,flush=True)
        if best is None or score<best[0]:
            best=(score,rec,planar,stride)
    score,rec,planar,stride=best
    output=DEST/'sparse'
    output.mkdir(exist_ok=True)
    rec.write(output)
    delta=planar-prior
    after=series+np.column_stack([np.interp(SEQS,KEYS,v) for v in delta.T])
    np.savetxt(DEST/'trajectory.csv',np.c_[SEQS,series,after],delimiter=',',fmt='%.9f',
               header='seq,before_x,before_y,before_yaw_rad,after_x,after_y,after_yaw_rad',comments='')
    (DEST/'fit.json').write_text(json.dumps(dict(pycolmap=pc.__version__,frames=rec.num_reg_frames(),
        images=rec.num_reg_images(),points=rec.num_points3D(),observations=rec.compute_num_observations(),
        validation_tracks=len(tests),baseline_px=base_score,candidate_px=scores,selected_anchor_stride=stride,
        max_planar_shift_m=float(np.linalg.norm(delta[:,:2],axis=1).max()),
        max_yaw_shift_deg=float(np.rad2deg(np.abs(delta[:,2]).max()))),indent=2))


if __name__=='__main__':
    pc.logging.minloglevel=2
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','seed','fit'])
    stage=parser.parse_args().stage
    if stage=='prepare':
        prepare()
    elif stage=='seed':
        seed()
    else:
        fit()
