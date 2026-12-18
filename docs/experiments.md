# HW4 Reality View experiments

[Project and demo](../README.md) · [Code map](#code-map) · [Experiment inputs](#inputs-for-the-full-experiment) · [Credits](#sources-and-licensing)

The experiment scripts use paths relative to `src/`. Start with the [CPU check](../README.md#quick-start) from the repository root. The check verifies the configuration hashes, round-trip ground coordinates for all six cameras, and monotonicity of the right repeater correction. A small round-trip error shows that the forward and inverse transforms agree. Measuring physical mounting accuracy or absolute lane error requires independent observations.

Before running the research commands below, switch to the source directory with `Set-Location src`. Run the publication checks at the end of this guide from the repository root. Full playback needs external assets. This system has not been validated for vehicle control.

## Reference drive and calibration

| Setting | Value for this experiment |
|---|---|
| Virtual camera | Elevated rear view, 640 × 360 |
| Input timing | Six cameras aligned to a common 36 Hz frame counter |
| Playback | 20 seconds at 30 Hz, with 600 timestamps mapped to source frames 372–1090 |
| Ego vehicle | Displayed 42 cm to the left of the reference position |

The [road calibration profile](../src/tesla_hw4/calibration/road_approved_20s.json) defines the view and playback interval. The [physical camera models](../src/tesla_hw4/calibration/rig_20s_models.json) and [original road coordinate system](../src/tesla_hw4/calibration/fixed_20s.json) retain their original file contents. The 18 fps value in the older configuration belongs to an earlier comparison video. The current viewer reads a separate playback schedule and frame mapping.

The [ground transforms](../src/hw4_approved_road.py) adjust both pillar cameras and both repeaters while keeping the front and rear projections unchanged. For the right repeater, the inverse projection shifts samples by 0.4867 m at lateral coordinates up to 1.5 m. The shift tapers to zero at 2.9 m. These values were fitted on this drive and need fresh validation on other road slopes and vehicles.

## Code map

| Stage | Entry points | Purpose |
|---|---|---|
| Camera geometry and trajectory | [Calibration](../src/calibrate_hw4_road.py), [COLMAP rig](../src/hw4_colmap_rig.py) | Estimate coordinate transforms and process camera poses across views. |
| Static background | [Scene construction](../src/hw4_final_calibration_gs.py), [Joint training](../src/.orbit-review/rigfit/fit.py) | Fit shared Gaussians to observations from multiple cameras. |
| Road surface | [Front and repeater views](../src/tesla_hw4/road_pixel_check/surface_geometry_20s/code/near_repeater.py), [Ground Gaussians](../src/tesla_hw4/road_pixel_check/surface_geometry_20s/code/final_ground_splats.py) | Match road markings and refine their ground coordinates. |
| Vehicles | [Detection](../src/hw4_traffic_masks.py), [Sequential tracking](../src/hw4_live_vehicles.py) | Estimate vehicle positions as observations arrive. |
| GPU viewer | [Viewer template](../src/tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/joint_fit.html), [Road shader](../src/tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/registered_surface.js) | Composite the scene and camera-derived road textures in WebGL 2. |

## Inputs for the full experiment

The research scripts expect the original local directory layout. Supply these inputs separately.

| Path | Contents |
|---|---|
| `tesla_hw4/videos/clip_00/` | MP4 recordings for `front`, `back`, `left_pillar`, `right_pillar`, `left_repeater`, and `right_repeater` |
| `tesla_hw4/data/` | `camera_frames.parquet` and `telemetry.parquet` |
| `tesla_hw4/models/` | Detection, segmentation, and depth models, plus vehicle meshes you have permission to use |
| `tesla_hw4/vehicle_tracks20_contact/` | Synchronized tracks and `traffic_masks.json` |
| `tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/` | `trajectory.csv`, `sky_scene`, and the trained scene and playback assets in `gpu_road_view` |
| `.orbit-review/road_surface_20s/` | Road marking correspondences, per-camera observation caches, and validation data |

`requirements-research.txt` lists the main Python dependencies. GPU training uses the CUDA driver and NVRTC on Windows. Some tools also require the Malgun Gothic font, Chrome, or Node.js. The full dependency set and execution order still need verification in a clean environment.

The public viewer is a source template with the video-derived values of `laneSupport`, `transitionLanes`, and `pillarOverlay` cleared. For playback, regenerate those values, `fixed_calibration/playback_30.js`, `fixed_calibration/joint_fit/scene.js`, photo tiles, web meshes, trajectories, and mask bundles. The viewer interface uses Korean. This guide gives the English meanings of the controls.

## Compare vehicle detectors

In the viewer, open **Review → Compare vehicle detections** and choose one of the six cameras. The original frame appears alongside bounding boxes, masks, and scores from YOLO26n-seg, YOLO26s-seg, and YOLO26m-seg at the same timestamp. These precomputed comparisons leave the active tracker and its 3D trajectories unchanged.

The comparison requires the six recordings, frame mapping, 30 fps playback schedule, ONNX Runtime with DirectML on Windows, and [compatible YOLO26 ONNX weights](https://huggingface.co/unileon-robotics/YOLO26-ONNX/tree/e046fc5125ee6b579f1801f0b6df68a60b949c42). The models take 640 × 480 inputs and produce two outputs before postprocessing.

- Place the n model in `tesla_hw4/models` and the s and m models in `.orbit-review/detection_audit`. Check each file’s SHA-256 hash to verify the model version.
- Use a separate DirectML environment to avoid package conflicts with CPU-only ONNX Runtime. Device 1 was the GPU on the test laptop. Choose the appropriate device for your machine.

```powershell
python -B hw4_detection_audit.py --prepare --models nsm --device 1
python -B hw4_detection_extra.py
python -B hw4_detection_video.py --viewer
python -B hw4_detection_video.py --models nsm
python -B hw4_detection_video.py --compare
```

The first command resizes the recordings to 640 × 416 and creates about 2.88 GB of temporary arrays. The second checks source frames skipped by the 30 fps playback schedule. Video export requires Malgun Gothic and an FFmpeg executable in `.gs_runtime/imageio_ffmpeg/binaries`. The viewer exports `detector_inputs.mp4` and `detection_boxes.js` locally.

Optional checks require additional experiment data. `hw4_detection_score.py` reads manually labeled boxes for each camera from `sample_boxes.json`. `hw4_detection_motion_check.py` uses existing tracks, telemetry, and a separate run of `hw4_detection_audit.py --models n --confidence 0.10`. A single vehicle can contribute many detection boxes.

## Track vehicles with fixed dimensions

The rear camera uses YOLO26m-seg. The other five use YOLO26n-seg. The tracker selects a 3D body from several early classifications and silhouettes, then holds its shape and dimensions constant for the life of the track. Dimensions are representative values for each class. The tracker compensates for ego motion before classifying movement. A stationary vehicle may simply have stopped in traffic.

Run the following in a working directory with saved detections, telemetry, previous tracks, six recordings, and scene data. The vehicle filter updates in time order within a precomputed scene. Playback speed does not measure end-to-end six-camera throughput.

```powershell
python -B hw4_hybrid_observations.py
python -B evaluate_hw4_stability.py --rebuild --tag stable --publish
python -B compare_hw4_vehicle_replays.py
python -B -m unittest -q test_hw4_stable_vehicles
```

Here, `--publish` replaces only the local viewer’s `stable_vehicle_data.js`. Playback files and intermediate validation data stay local. In **Vehicle tracking review**, select a viewpoint to compare the previous ego-motion estimate with the updated tracks. IDs can change across runs, so match vehicles by camera, timestamp, and detection box. Examine second differences in position alongside box reprojection errors.

### Vehicle appearance

Turn off **Simple 3D body** to use camera images associated with each track. Select **18.63 s · Inspect box truck texture** to compare the front camera with the virtual view while keeping the selected estimator. Both modes retain the base body and wheel materials and contact shadows. Unobserved surfaces keep their base material.

Because IDs can differ across trackers, the viewer checks timestamps, dimensions, and pixel values before sharing image storage. The new track supplies the body position and size. During a short prediction gap, the viewer reuses only the previous image from the same track. Regenerate older playback data with the commands above if the schema has changed.

### Validate nearby vehicle positions and headings

This experiment keeps the timestamps, IDs, and dimensions of the fixed-body tracks. It uses detection boxes near the edges of wide-angle views and wheel contact points on both axles in 640 × 416 camera coordinates. Calibration, vehicle shapes, and road rendering stay fixed.

```powershell
python -B -m unittest -q test_hw4_near_vehicles
python -B evaluate_hw4_near.py --rebuild --tag nearRelease --publish
```

The replay requires the combined detections and tracks from the previous step, synchronized camera recordings, and the baseline viewer assets. Compare against the fixed-body run on the same inputs before exporting `near_vehicle_data.js`. Select **Compare before near-range correction** for synchronized views.

The position metric measures the pixel distance between the bottom center of a detection box and the reprojected 3D box. The six-frame prediction uses the elapsed time between camera exposures. This pixel metric cannot establish absolute distance accuracy in meters.

The default estimator processes observations in time order. **Offline front/rear check** looks across multiple frames for repeated red taillight candidates at the same end of each vehicle. If the track faces backward, the check reverses its heading across the entire track. Enable IDs to see arrows pointing toward the estimated front. This diagnostic has not been validated for driving decisions.

### Bridge brief gaps in vehicle visibility

After exporting the near-range replay, run these commands in `src/` with the same local inputs and the six-view detector montage.

```powershell
python -B -m unittest -q test_hw4_vehicle_continuity
python -B export_hw4_continuity.py
```

The [continuity layer](../src/hw4_vehicle_continuity.py) predicts a missing vehicle from its last measured world position, speed and heading. It compensates for ego motion at exposure and display time. The original track supplies the ID, dimensions and appearance. Predictions never update the motion history. During longer gaps, the current image must resemble the last observed patch near its projected position. A single clipped box cannot start a new prediction. Occupied footprints take priority over extra predictions.

The [exporter](../src/export_hw4_continuity.py) writes sparse additions to `continuity_vehicle_data.js` locally. The viewer defaults to this mode when the matching data is present. Select **16.40초 · 깜빡임 전후** to inspect the same instant with and without the added predictions. The left pillar view also shows the original image. Orange IDs mark predicted poses.

Across all six cameras, there were 450 internal gaps between appearances of the same ID and segment. The forward pass fully bridged 233 of them, including 171 of 220 original one-frame gaps. It shortened another 106. The count includes off-screen tracks. The 6,873 existing vehicle records remain unchanged. Of 1,130 additional vehicle-frame predictions, 632 followed the last appearance of their track without another same-segment observation in the clip. Those positions remain unverified. The new extension expires within four source ticks (111 ms). The earlier handoff logic remains separate.

The evaluation reads later observations only after export rows have been computed. Reappearance under the same ID measures display continuity. It cannot verify physical identity or 3D accuracy.

## Compare vehicle trajectories

The [motion estimator](../src/hw4_vehicle_motion.py) processes observations with a shared 3D ID in world coordinates. It ignores box edges clipped by the image boundary and uses wheel contact points when it can distinguish the front and rear wheels. It keeps exposure time separate from display time.

| Estimator | Observations used | How to interpret the result |
|---|---|---|
| Sequential | Positions, velocities, and ego poses available up to the current timestamp | Tracks predicted across short gaps can be marked or hidden. |
| Offline | Past and future observations of the same ID over the full interval | Fixed-interval smoothing provides a reference. Shared detection or calibration errors may be invisible in the comparison. |

Both modes use precomputed camera poses and a precomputed background. Testing the sequential vehicle filter alone cannot establish real-time reconstruction performance on an unfamiliar road.

The [ego-motion model](../src/hw4_ego_dynamics.py) uses speed, steering wheel angle, heading changes, and longitudinal and lateral acceleration synchronized to camera frames at 36 Hz. It estimates the steering-to-rotation relationship from up to 10 seconds of telemetry before the interval. With insufficient history, it uses default coefficients. Axis and sign conventions follow this recording.

The estimator tracks position and velocity in the sensor reference frame. When a measurement disagrees sharply with the velocity prediction, it carries up to 15 cm of the position discrepancy into the next update. If both position and color conflict at a camera handoff, it starts a new motion history while retaining the original observation ID.

In **Vehicle before/after comparison**, choose a vehicle to compare the original sequential estimator with the ego-motion model at the same instant. The lower panel compares the predicted bottom center of the box from six frames earlier with the current detection in 640 × 416 pixels. The prediction excludes the current detection. The result measures prediction consistency in image space.

Run `python -m unittest test_hw4_vehicle_motion test_hw4_ego_dynamics` without video to check time ordering, uneven sample intervals, gaps, duplicate IDs, dimensions, and angles.

With local inputs available, pass a synchronized detection mask cache to the [exporter](../src/export_hw4_motion.py) or run `python hw4_live_vehicles.py --dynamics` for frame-by-frame estimation. Use `--motion` for the earlier sequential estimator. The dynamics mode also requires DuckDB and `tesla_hw4/data/telemetry.parquet`. The exporter accepts a custom path via `--telemetry`. The cache is gzip-compressed JSONL. Its first record describes the detector, and subsequent records contain a source frame number and per-camera observations.

## Refine the joint 3DGS background

The [optimizer](../src/.orbit-review/joint_upgrade/optimize.py) redistributes the existing 886,592 above-ground Gaussians while keeping their count fixed. It uses `sourcePoses` at the actual exposure times for fitting and retains the 30 Hz trajectory for playback. New samples come from [thin structures observed across views](../src/.orbit-review/joint_upgrade/geometry/general.py) and [regions with large rendering residuals](../src/.orbit-review/joint_upgrade/seed_residual.py). The optimizer weights observations by occlusion and projected area, updates Gaussian centers, both axes, color, and opacity, and then refines color against the camera images. The viewer renders trees as part of the reconstructed scene.

**Result on the reference drive.** Mean absolute RGB error for the static background fell from **19.05 to 16.95** on 240 images excluded from color fitting. This offline experiment shares COLMAP poses and segmentation from the full drive. The metric tells us little about playback speed or performance on a new route.

The run below requires the previous joint fit at `.orbit-review/rigfit/clean07.npy`, the split file `split.json`, `.orbit-review/pano-road-seq.json`, `.orbit-review/raw-camera-classes`, vehicle masks, `playback_30.js`, and the fixed versions of `joint_fit/scene.js` and `final_ground.json`. The [CUDA loader](../src/.orbit-review/rigfit/gpu.py) uses the Windows NVIDIA driver and a local NVRTC runtime. These inputs and trained outputs stay outside the public source tree. Run from `src/` with Python assertions enabled.

```powershell
$u = ".orbit-review/joint_upgrade"
python -B "$u/data/prepare_fit.py"
python -B "$u/data/prepare.py" --held-only
python -B "$u/supervise.py"
python -B "$u/geometry/rig.py"
python -B "$u/geometry/support.py"
python -B "$u/geometry/track.py"
python -B "$u/geometry/general.py" seeds_v2
python -B "$u/geometry/audit.py" seeds_v2
python -B "$u/find_residuals.py"
python -B "$u/seed_residual.py"
python -B "$u/optimize.py" clock_source --model native --epochs 3 --rate .38 --detail --save 1 3
python -B "$u/allocate.py" clock_source_03 full_input geometry/seeds_v2 depth
python -B "$u/optimize.py" full --model full_input --rate .39 --epochs 8 --density 3 --budget 24000 --adaptive .94 --sky .78 --road .42 --detail --save 2 5 8
python -B "$u/optimize.py" fine --model full_05 --rate .29 --epochs 10 --density 1 5 --budget 26000 --adaptive .97 --sky .56 --road .40 --detail --save 4 7 10
python -B "$u/balance.py" fine_10 stable 155
python -B "$u/color_fit.py" stable_155 tone 4
python -B "$u/certify.py" lock tone_4
python -B "$u/certify.py" test
python -B "$u/geometry/vertical_eval.py" previous improved --split test
python -B "$u/view/export_joint.py"
```

The [exporter](../src/.orbit-review/joint_upgrade/view/export_joint.py) writes the background to `joint_refined.js`. Clear **Refined joint 3DGS** to see the previous background from the same viewpoint. The road and vehicle trajectories stay fixed. Use a separate experiment folder when changing checkpoints so that earlier validation results remain identifiable.

## Optimize boundaries between the ground and vertical structures

The viewer offers three scene variants. The camera, road texture stage, and scene variant can be selected independently.

| Model | Geometry |
|---|---|
| 1 | Original joint fit |
| 2 | Refined above-ground background |
| 3 | Jointly refined ground and above-ground boundaries, preserving the Gaussian count in each layer |

The [boundary experiment](../src/.orbit-review/joint_upgrade/edges/) starts from model 2 and the ground layer generated with the fixed calibration. It requires the earlier source images, per-camera masks, poses, training caches, `joint_refined.js`, `final_ground.js`, `final_ground.json`, and `scene.js` in a Windows CUDA environment. Use a separate experiment directory for new inputs because some steps reuse caches.

The experiment triangulates points from three timestamps of one camera and checks candidate ground heights across views. It then jointly optimizes tangent planes, Gaussian centers, colors, and opacities along the boundary. The fit protects visible road markings and limits changes to vertical structures with little supporting evidence. The viewer composites road textures after this step.

```powershell
$e = ".orbit-review/joint_upgrade/edges"
python -B "$e/base.py"
python -B "$e/samples.py"
python -B "$e/triangulate.py"
python -B "$e/inspect_scene.py" base audit
python -B "$e/planes.py"
python -B "$e/sweep.py"
python -B "$e/resolve.py"
python -B "$e/joint.py" coupled --epochs 3 --initial --save 1 3
python -B "$e/seed.py" patch coupled_03 .75 .91 15.5
python -B "$e/joint.py" verge --source patch --seeds patch_ids --no-geometry --epochs 4 --lr .58 --initial --save 2 4
python -B "$e/bounds.py" verge_02 safe2
python -B "$e/joint.py" limited --source safe2 --seeds patch_ids --bounded --no-geometry --epochs 5 --lr .52 --save 1 3 5
python -B "$e/conflict.py" limited_05 occlude
python -B "$e/joint.py" separate --source occlude --seeds patch_ids --no-geometry --bounded --separation .34 --epochs 4 --lr .48 --save 1 2 4
python -B "$e/floor_samples.py" limited_05
python -B "$e/pavement.py" separate_04 dense
python -B "$e/joint.py" constrained --source dense --seeds dense_ids --origin dense_origin --no-geometry --bounded --separation .88 --epochs 6 --lr .64 --initial --save 1 3 6
python -B "$e/anchor.py"
python -B "$e/review.py" base lockedpose joint_safe joint_mild
```

Record the selected model’s hash before evaluating held-out images. This run uses `lockedpose` to preserve thin structures.

```powershell
python -B -c "from pathlib import Path; import hashlib,json; p=Path('$e/lockedpose.npy'); (p.parent/'locked.json').write_text(json.dumps(dict(tag=p.stem,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),ref='base')))"
python -B "$e/validation.py" lockedpose
python -B "$e/export.py" lockedpose
```

After validation, place `edges/lockedpose/joint_boundary.js` under `fixed_calibration/joint_fit/` for the matching base scene. The viewer loads compressed differences and verifies hashes for both the original scene and the reconstructed buffer.

The two metrics moved in different directions on this 20-second drive.

| Metric | Before | Model 3 |
|---|---:|---:|
| Mean absolute RGB error on the ground side of the boundary, 240 held-out images | 29.59 | 15.97 |
| Median grass depth error relative to triangulation | 4.04 m | 4.19 m |

### Experimental distance fade for grass

In model 3, **Distant grass fade** gradually reduces the opacity of 144,988 newly allocated roadside samples between horizontal distances of 12 and 16 m from the ego vehicle. Their contribution reaches zero at 16 m. The original Gaussians and road textures remain in place. The option is off by default.

```powershell
python -B "$e/export_verge.py"
python -B "$e/range_test.py"
python -B "$e/range_gate.py"
python -B "$e/range_confirm.py"
python -B "$e/ray_switch.py"
```

The first command writes `verge_alloc.js` into the same viewer folder and ties it to the model 3 hash. The remaining commands evaluate contributions and depth using held-out ground points and camera images. Depth is measured along the optical axis, while the viewer uses horizontal distance. A separate test rendered both scenes and switched between them over a projected ground distance of 12–20 m. That version left more gaps, so the default view omits it.

## Update the ground layer

[Training a new scene](../src/hw4_final_calibration_gs.py) with `train --step 4` uses the 640 × 360 configuration and writes to a separate folder. [Reprojecting an existing scene](../src/render_hw4_fixed_scene.py) and [updating ground Gaussians](../src/tesla_hw4/road_pixel_check/surface_geometry_20s/code/final_ground_splats.py) both require a trained scene. Run these steps on a working copy to preserve the baseline.

`final_ground_splats.py` reads the following paths relative to `tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/`.

- `trajectory.csv` and `sky_scene/generation.json`
- `calibration_run.json`, `full_scene_no_sky.js`, and `joint_fit/scene.js` under `gpu_road_view/fixed_calibration/`
- `../hw4_final_calibration_20s_640_4px/calibration.json` from the earlier training run

The script verifies the trajectory and calibration hashes and checks that ground samples match across both existing scenes. It writes the changes to `joint_fit/final_ground.js`. The two legacy HTML files referenced by `install_viewer()` in `hw4_gpu_road_export.py` are omitted. The current ground update runs independently of that function.

## Composite road textures

The road calibration takes effect when the pipeline projects source pixels onto a grid with 4 cm spacing. It processes all six cameras at 40 timestamps. Where the front camera has a favorable viewing angle and distance, the pipeline keeps that observation fixed. Other views fill gaps or contribute where road marking boundaries agree. The pipeline matches exposure across overlapping asphalt and blends transitions between maps.

The same settings regenerate front-camera road markings, nearby lane textures, and right-side lane textures. Existing height estimates and the curb and grass positions derived from the physical camera models stay unchanged. A separate comparison view projects the original six camera images onto a flat plane.

## Validate the local viewer

Run these commands in a working directory containing the experiment data and the six-camera projection bundle. Browser checks require Chrome on Windows and Node.js 22 or later.

```powershell
$d='tesla_hw4/road_pixel_check/surface_geometry_20s/code'
python -B hw4_approved_road.py
python -B "$d/final_ground_splats.py"
python -B "$d/export_approved_photos.py"
python -B "$d/export_approved_photos.py" --paint
python -B hw4_front_road.py
python -B "$d/export_approved_lanes.py"
python -B "$d/check_approved.py" --measure
node "$d/check_approved.mjs"
```

The `--measure` option samples 60 road images evenly across the 600 playback timestamps, measures color differences between cameras, and generates `road_balance.js`. The ground update adjusts the positions and tangent planes of 598,836 existing samples while preserving the background. Check sample counts and test conditions again for a new scene.

Both sides of the road texture comparison use the same corrected Gaussians. The visual check cannot establish absolute spatial accuracy or real-time throughput.

## Sources and licensing

- **Drive recording** — [Tesla FSD Drive by cfahlgren1](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demo reconstructs a new viewpoint from six synchronized cameras on a Model Y.
- **Initial camera geometry** — [DashSplat’s HW4 calibration table](https://github.com/R44VC0RP/dashsplat/blob/56c652ff96df4667009f3e7e2bb30985e1963c2f/pipeline/calib/REPORT.md). Values may vary with the vehicle and camera mounting.
- **Vehicle segmentation** — [YOLO26 ONNX](https://huggingface.co/unileon-robotics/YOLO26-ONNX).
- **Ego vehicle visualization** — [2024 Tesla Model 3 by RBLXSupercars](https://sketchfab.com/3d-models/2024-tesla-model-3-fd22be415215453693d67e33aa7812d0), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [DashSplat](https://github.com/R44VC0RP/dashsplat/blob/main/THIRD_PARTY.md) prepared the mesh and separated the wheels. The viewer adds custom paint, shading, and wheel animation.

Each external asset is subject to its provider’s terms. This repository has no separate distribution license.

## Sync and review local sources

Return to the repository root. Run `python -B tools/sync.py --from-project ..` from the repository root only when this checkout sits inside the original working project. Review local edits first. The command overwrites copies on the [source list](../tools/sources.txt) with files from the parent project. It leaves previously copied files in place if they drop off the list and runs entirely locally.

```powershell
python -B tools/sync.py
python -B src/smoke.py
git status --short
git add -- README.md docs src tools .gitignore .gitattributes
python -B tools/sync.py --index
git diff --cached --stat
git diff --cached --check
```

The `.gitignore` rules restrict tracking to approved paths. Before adding a file, review its contents and usage rights and update the list. Inspect the entire staged diff before committing or publishing.
