# HW4 Reality View experiments

[Project and demo](../README.md) · [Code map](#code-map) · [Experiment inputs](#inputs-for-the-full-experiment) · [Credits](#sources-and-licensing)

The experiment scripts use paths relative to `src/`. Start with the [CPU check](../README.md#quick-start) from the repository root. The check verifies the configuration hashes, round-trip ground coordinates for all six cameras, and monotonicity of the right repeater correction. A small round-trip error shows that the forward and inverse transforms agree. Measuring physical mounting accuracy or absolute lane error requires independent observations.

Before running the research commands below, switch to the source directory with `Set-Location src`. Run the publication checks at the end of this guide from the repository root. Full playback needs external assets. This system has not been validated for vehicle control.

## Reference drive and calibration

| Setting | Value for this experiment |
|---|---|
| Virtual camera | Elevated rear view, 640 × 360 |
| Input timing | 36 Hz front reference with measured per-camera offsets for vehicle tracking |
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
| Vehicles | [Detection](../src/hw4_traffic_masks.py), [Sequential tracking](../src/hw4_live_vehicles.py), [World motion](../src/hw4_world_motion.py), [Camera checks and IMM](../src/hw4_motion_review.py), [Heading continuity](../src/hw4_pose_continuity.py) | Match detections and refine poses as observations arrive. |
| Occupancy | [Six-camera inference](../src/export_hw4_occ.py), [Motion checks](../src/hw4_occ_motion.py) | Compare occupied space with tracked vehicles at the same exposure. |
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

The [exporter](../src/export_hw4_continuity.py) writes sparse additions to `continuity_vehicle_data.js` locally. This is the previous baseline. Select it in the vehicle menu and use **16.40초 · 깜빡임 전후** to inspect the same instant with and without the added predictions. The left pillar view also shows the original image. Orange IDs mark predicted poses.

Across all six cameras, there were 450 internal gaps between appearances of the same ID and segment. The forward pass fully bridged 233 of them, including 171 of 220 original one-frame gaps. It shortened another 106. The count includes off-screen tracks. The 6,873 existing vehicle records remain unchanged. Of 1,130 additional vehicle-frame predictions, 632 followed the last appearance of their track without another same-segment observation in the clip. Those positions remain unverified. The new extension expires within four source ticks (111 ms). The earlier handoff logic remains separate.

The evaluation reads later observations only after export rows have been computed. Reappearance under the same ID measures display continuity. It cannot verify physical identity or 3D accuracy.

### Causal vehicle motion

The [motion estimator](../src/hw4_causal_motion.py) asks whether successive views of a fixed-size body fit a parked vehicle or a moving one. It fits [camera bearings](../src/hw4_bearing_fit.py) over a rolling history of up to 1.05 seconds. A stationary estimate needs enough change in viewpoint to constrain depth. Nearby parked tracks can lend support. Consistent motion releases the stationary fit. For moving vehicles, the estimator damps sideways motion more strongly than forward motion. A prediction never becomes a new measurement.

A second pass within each update fits the residuals of recent silhouette bearings over at most 0.4 seconds. The estimator resists range changes more than lateral changes when stationary support is strong. The response depends on elapsed time and estimated motion. A reused track number starts with fresh pose history when its lifetime changes. When the observer and a vehicle in a queue have both stopped and the input position remains fixed in world coordinates, small mask changes no longer displace the last accepted position. New motion releases the lock.

**Controlled comparison.** Both panels use the same adaptive visibility policy, physical camera models, masks, IDs, body sizes, and measured ego motion during association. The earlier adaptive replay used a different ego reference, so we rebuilt the control. Both panels show 8,071 vehicle appearances across 600 ticks, including 1,684 predictions. That preserves brief gaps, duplicate IDs and misdetections in both panels. In the local viewer, open `joint_fit.html?review=start` for the full comparison, `?review=parking` for the parked row or `?review=passing` for oncoming traffic. Click a vehicle in either panel to inspect both crops and the recent trail. Dragging still orbits the camera. `?review=drift` and `?review=entry` show two windows where the correction made the measured motion worse. The assets stay local.

| Check over 20 s | Control | Motion fit |
|---|---:|---:|
| Parked row on the right, median world displacement over 0.2 s | 75.0 cm | 32.9 cm |
| Passing vehicles on the left, median lateral deviation over 0.2 s | 4.05 cm | 1.96 cm |
| All tracks, 95th percentile lateral deviation | 18.47 cm | 10.29 cm |
| Same-camera image motion disagreement over 0.2 s, 95th percentile | 11.38 px | 9.76 px |
| Current box reprojection residual, 95th percentile | 12.45 px | 12.80 px |
| Constant-velocity forecast residual 0.2 s later, 95th percentile | 18.68 px | 19.03 px |

The first two rows use manually reviewed groups of 40 parked and 11 moving track segments. IDs may split, so these counts do not measure unique vehicles. The groups contribute 1,788 and 801 overlapping windows with all seven ticks present. The windows end at 354 distinct ticks from 1.27 to 13.03 s on the right and 399 ticks from 3.00 to 18.17 s on the left. Missing observations do not count as zero movement. The lateral metric measures how far the middle position departs from the line between endpoints along the ego vehicle’s lateral axis. A real change in direction can increase it. The [image check](../src/audit_hw4_pixels.py) compares the projected motion with the motion of tracked image features in 3,752 same-camera pairs. The estimator never receives those features, group memberships or later observations used by the [scorer](../src/audit_hw4_path.py).

Smoother motion can still mean lag or a wrong depth. Over a full second, median parked displacement was 1.57 m, down from 2.81 m. The 0.2-second forecast residual increased overall. Among vehicles within 20 m of the observer according to the control, its 95th percentile fell from 25.85 to 24.89 px. We also checked a second 20-second interval from this drive and used it to investigate jitter in a queue. Its 95th percentile lateral deviation fell from 8.92 to 4.96 cm, the current reprojection residual fell from 12.89 to 12.31 px and the forecast residual increased from 13.05 to 13.07 px. These checks have no surveyed 3D ground truth. Playback uses precomputed calibration, synchronization and a scene trained offline. The causal constraint applies to vehicle updates after synchronization. The presentation rate does not measure inference throughput.

**Variation by segment.** Median displacement decreased on all 40 parked segments. Median lateral deviation decreased on 10 of the 11 passing segments. One vehicle entering the edge of a pillar view went from 6.62 to 6.95 cm. Overlapping windows share observations, so these are descriptive statistics.

**Chase camera.** We also projected each window into the midpoint camera at 640 × 360, retaining tracks inside the frame on both sides. For 1,339 parked windows, median screen displacement decreased from 2.14 to 1.82 px, but the 95th percentile **increased from 8.11 to 9.58 px**. Two tracks at 9–11 s account for much of this tail. A shorter displacement in metres can have a larger screen component. For the 366 oncoming windows the median reprojection of lateral deviation went from 0.31 to 0.16 px and its 95th percentile from 2.44 to 1.19 px. These are projected footprints, including points that scenery might occlude.

**Timing.** The [sequential profiler](../src/bench_hw4_stream.py) decodes the six views and runs ONNX detection, mask extraction, association and both tracking stages without cached detections. A local run on an RTX 3050 Laptop GPU using DirectML had a median of 426 ms and a 95th percentile of 606 ms per six-view timestamp after the first ten ticks. This includes file access. It excludes sensor buffering, vehicle textures and rendering. Every output row matched the saved viewer stream. A repeat with the profiler matched all 8,071 vehicle rows again, with 425 ms at the median and 589 ms at the 95th percentile. With the private inputs installed, run `python bench_hw4_stream.py --clock <pre-roll-report> --device <adapter-index> --verify <motion-export>` from `src`. The optional reference is opened after the last estimate.

After [aligning exposures](#align-vehicle-exposures-and-review-handoffs) and preparing the adaptive assets, run these commands from `src/` with the external data in place. The exporter replays truncated histories and checks that earlier poses are unchanged.

```powershell
$work = '.orbit-review/vehicle_stability/aligned'
$view = 'tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view'
$out = "$view/fixed_calibration/joint_fit/causal_vehicle_data.js"
python -B export_hw4_aligned.py --telemetry-association --adaptive --clock "$work/clock.json" --cache "$work/drive.gz" --audit "$work/telemetry.json.gz" --output "$work/telemetry.js"
python -B export_hw4_path.py --audit "$work/telemetry.json.gz" --source "$work/telemetry.js" --output "$out" --report "$work/motion.json" --prefix 36 177 359 493
python -B audit_hw4_pixels.py --audit "$work/telemetry.json.gz" --cache "$work/drive.gz" --viewer "$out" --report "$work/image-motion.json"
python -B -m unittest test_hw4_causal_motion
```

By default, the reports cover all eligible vehicles. To evaluate subsets, pass `--labels` to the last two scoring scripts with a local JSON object mapping each group name to an array of `[track_id, segment]` pairs. The labels stay out of the public release.

### Vehicle display continuity

The [display filter](../src/hw4_display_continuity.py) runs after the causal vehicle fit. When a duplicate check or a conflicting image box hides an established vehicle, it can display a short forecast from the last observation. Its lifetime depends on measurement history, prior confidence and position uncertainty. Predictions never update the tracker or extend the last observation time. A camera track that has changed owners cannot support the old vehicle.

The filter checks vehicle footprints at both exposure and presentation time, using 82% of the width and length. If two vehicles were recently distinct in the same camera, a forecast can shift by at most 10% of its width to clear one measured neighbour. Larger conflicts stay hidden. An established track can also coast briefly between cameras. All measured poses and the prior replay remain available for comparison.

We measured gaps between successive appearances of the same track and segment in a 600-frame replay. The filter uses observations available at each step. Only the retrospective audit checks whether the vehicle returns. Six truncated runs reproduced the corresponding prefixes of the full output.

| 20-second interval | Previous | Updated |
|---|---:|---:|
| All internal gaps | 77 | 52 |
| Gaps starting with a duplicate or observation conflict | 54 | 30 |
| Same causes with both endpoint centres in the chase view | 39 | 21 |
| Missing vehicle-frames inside gaps | 166 | 113 |
| Direct measurements | 6,387 | 6,387 |
| Overlapping footprint pairs across frames | 119 | 119 |
| 95th percentile of projected error at reacquisition | 1.27 px | 2.05 px |

Of 159 extra vehicle-frames, 53 filled internal gaps and 106 followed the last measurement of a track. Some predictions may linger after a vehicle leaves. Reacquisition compares a one-step forecast to the next observation, with different sample counts in the two runs. These are consistency checks on one recording without ground-truth trajectories.

Among 35 conflict events with fully visible endpoint boxes at least six pixels across, the median peak frame-to-frame RGB change fell from 23.29 to 18.35 on a 0–255 scale. We sampled the central 76% of the box on an 18 × 12 grid, interpolating the evaluation window between endpoints. This measures visible flicker and can also respond to occlusion, scene changes and nearby vehicles.

After the causal motion export, run the following with the same local inputs. The camera comparison also needs the synchronized replay record from the next section. The sky export requires the local masks and scene inputs.

```powershell
$joint = "$view/fixed_calibration/joint_fit"
python -B export_hw4_display.py --audit "$work/telemetry.json.gz" --source "$joint/causal_vehicle_data.js" --output "$joint/gap_vehicle_data.js" --log "$work/gap_log.json" --prefix 36 119 175 285 477 599
python -B export_hw4_source_views.py "$work/occ-reference" "$joint/causal_vehicle_data.js" --output "$joint/source_cameras"
python -B export_hw4_observed_sky.py --output "$view"
python -B -m unittest test_hw4_display
```

In the local viewer, select `깜빡임 전후` for the paired replay and `20초 전체 재생` to start at zero. Select any of the six camera positions to compare the rectified recording and virtual rendering at the same exposure. The RGB readout measures appearance and depends on lighting, masks and coverage. The sky exporter now rejects samples whose interpolation footprint crosses the image border, so black padding cannot seed the sky texture. Source images and camera caches stay local.

### Six-camera joint matching

Select `6카메라 매칭 전후` in the local viewer and press `20초 전체 재생`. The left pane replays the previous display filter. The right pane shows joint matching at the same time and viewpoint. Select a car or a camera handoff to see its ID, recent path and measurement status. For example, the white SUV at 5.07 seconds keeps ID 67 as it enters the left pillar view. The earlier tracker assigned ID 148.

The matcher predicts one world pose per vehicle from previously accepted positions, velocity and ego motion. It projects the fixed body into each lens and compares it with instance masks, box edges and camera-local track IDs. Each lens can assign at most one detection to each vehicle. A second assignment links provisional 3D tracks to existing identities. Repeated evidence of two distinct cars in one camera vetoes a merge. A brief loss of depth can be bridged by a 2D track or by motion, subject to support, elapsed time and footprint conflicts. The viewer marks predictions separately.

#### Six-camera association results before motion classification

We selected 45 transitions for 26 vehicles from the original views before scoring the new tracks. At each end, a vehicle needed at least two direct associations and a majority of the available votes within five replay ticks of the reference image. The same 3D ID and segment had to remain present between the two ends. These are visual checks on a development clip. They do not provide independent 3D ground truth.

| Measure | Previous | Joint |
| --- | ---: | ---: |
| Continuous handoffs | 25 / 45 | 41 / 45 |
| ID agreement using the two exact reference frames | 25 / 45 | 36 / 45 |
| Gaps bounded by the same track and segment | 52 | 38 |
| Missing vehicle-frames inside those gaps | 113 | 83 |
| Gaps with both endpoint centres in the chase view | 28 | 21 |
| Lateral deviation, 95th percentile | 10.89 cm | 6.44 cm |
| Lateral deviation when the camera set changed, 95th percentile | 11.68 cm | 8.77 cm |
| Box projection residual, 95th percentile | 12.81 px | 13.20 px |

The four unresolved handoffs all ran from the right pillar to the right repeater. In 59 of 64 separate checks with different vehicles, both sides had enough evidence for a decision. None of those 59 pairs shared an ID.

Lateral deviation is the absolute sideways distance between the middle position and the midpoint of the two endpoints in a 200 ms window, using a common world frame and the ego heading. We paired 6,145 overlapping windows, including 459 with a change of cameras. This measures short-term motion smoothness. Real turns can also increase the value. The projection check compares the bottom centre of a projected 3D box with its detector box across 6,060 paired observations. The slight rise in image error shows that smoother tracks can still miss the observed position.

We also checked 25 of the original gaps with fully visible endpoint boxes at least six pixels across. Both renders used the same sampling grid in each vehicle's interpolated image region. The median peak frame-to-frame RGB change fell from 19.68 to 15.26 on a 0–255 scale. With a tolerance of 0.5, 14 cases improved, three stayed similar and eight worsened. This measure also responds to camera motion, lighting and changes in occlusion.

The joint tracker kept vehicles on screen for longer. Across all six views, predictions after a track's last direct 3D measurement rose from 1,226 to 2,256 vehicle-frames. Some still had 2D support. Others could linger after a vehicle left. Overlapping parked cars near 5.8 seconds still cause gaps. On another 20 seconds from the same drive, gaps fell from 11 to 5 and lateral deviation at the 95th percentile fell from 5.05 to 3.74 cm. That second clip has no handoff labels.

#### Local replay

Run after the previous display export with the same private cache, rig and vehicle data. The six shorter replays must match the corresponding prefix of the full replay, including observation assignments. The matcher reads current and earlier aligned exposures. Later frames are used for evaluation. The background reconstruction, detection cache and browser replay are prepared offline.

```powershell
python -B export_hw4_joint.py --audit "$work/telemetry.json.gz" --cache "$work/drive.gz" --source "$joint/causal_vehicle_data.js" --before "$joint/gap_vehicle_data.js" --output "$joint/multi_vehicle_data.js" --prefix 36 119 175 285 477 599
python -B -m unittest test_hw4_joint
```

### Viewer controls

Open the local viewer to play the 20-second drive. The four main checkboxes control surrounding vehicles, predicted poses between observations, road photos and observed sky. The scene menu (`장면 이동`) next to the clock jumps to a recorded event. Click a vehicle in the six-camera tracker to inspect its ID and motion state.

| Expand | Controls |
| --- | --- |
| 차량 추적과 외형 | Tracker versions, side-by-side tracking, body appearance and shadow |
| 노면과 배경 설정 | Road versions, Gaussian background and distant imagery |
| 실험과 비교 | Additional comparisons and calibration controls |
| 자차 주행 정보 | Speed, steering angle, yaw rate, acceleration and track counts |

The [latest tracking comparison](#vehicle-identity-through-occlusion) holds the scene, calibration and rendering resolution fixed. Open `?motion=identity&motionPair=on` to compare the two latest versions. Earlier comparisons are available at `?review=crossing&sample=all`, `?review=imm`, `?review=world` and `?review=multi`.

### Vehicle motion classification

In the local viewer, select a vehicle in the joint matching view. Its camera history and last measurement appear alongside its motion state. At 5.07 seconds, ID 67 has just reappeared in the left pillar camera. The tracker bridged eight display frames between the two direct 3D measurements. The camera-local IDs can differ even when the 3D identity stays the same.

`export_hw4_joint.py` runs a motion estimator after association. Each 3D track keeps up to 0.84 seconds of recent silhouettes, expressed in a common frame using ego motion. Tangent rays and apparent size let us compare a parked rectangle with one translating along its estimated heading. Cars approaching nearly head-on also change angular height. The estimator checks that change against range and velocity. Partial boxes near an image edge provide weak evidence and are skipped for this decision. A track can remain undecided. New measurements can release a stationary track, and the association model still sees the original proposals.

The motion state describes movement relative to the road. A car waiting at a light can be stationary. A stopped track publishes zero world velocity, though fresh camera evidence can refine its estimated position. A stationary track without a usable silhouette or a fresh 3D fix holds its position between consecutive frames. The display marks extrapolated poses separately from observed ones.

#### Comparing the same identities

The previous [six-camera release](https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases/tag/demo-89065f4) provides the baseline below. The new pass preserves associations, body sizes, visibility flags and all 41 successful handoffs out of 45. The viewer's two-pane matching comparison uses the earlier display filter on the left, so its baseline predates this table.

We inspected source images at 35 handoffs. A strict comparison required the same ID to receive at least two direct votes and a majority at both ends. The table counts distinct vehicle and time pairs around these handoffs, including gaps between the two views. Repeated frames from one car are correlated.

| Visual sample | Decision | Previous | Current |
| --- | --- | ---: | ---: |
| 9 stationary vehicles | Stationary | 49 | 79 |
| Same 111 observations | Moving | 21 | 0 |
| | Undecided | 41 | 32 |
| 8 oncoming vehicles | Moving | 393 | 440 |
| Same 440 observations | Stationary | 0 | 0 |
| | Undecided | 47 | 0 |

Three additional parked-vehicle handoffs lacked a reliable connection. Among 170 vehicle and time pairs in the broader stationary sample, 18 lacked an association and 10 had conflicting IDs. These checks use a short development recording with visual labels. They do not establish general accuracy or measure vehicle speed directly.

Over all 600 frames the number of adjacent state changes fell from 290 to 82, including changes involving an undecided state. Direct flips between moving and stopped fell from 66 to zero. Undecided observations increased from 3,959 to 4,528 out of 9,785. The clip has no independently verified starts or stops. Synthetic tests cover departure, stopping, movement along the optical axis and camera gaps.

For 39 tracks near the parking row, median displacement over half a second fell from 0.88 to 0.79 m and the 95th percentile from 2.58 to 2.06 m. There was a tradeoff. Over 200 ms the 95th percentile lateral deviation rose from 5.90 to 6.55 cm and the corresponding 95th percentile bottom-centre projection residual on 1,964 direct observations rose from 14.11 to 16.35 px. Some of these tracks include partially occluded vehicles or merged detections. The 11 passing tracks on the left retained their previous positions. State stability alone does not remove lateral jitter.

Replaying prefixes of 36, 119, 175, 285, 477 and 599 frames produced the same vehicle outputs through each cutoff. Run the export command above and `python -B -m unittest test_hw4_joint_state` to check the motion pass. The scene and detector inputs are prepared separately.

### Vehicle identity through occlusion

In the local viewer, select **차량 ID·이동 전후** or open `joint_fit.html?motion=identity&motionPair=on`. The left side shows the [previous heading and position pass](https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases/tag/demo-7bbd736). The right side uses the same road, scenery, camera poses and 640 × 360 view with the two updates below. The switch preserves playback time.

1. [Verify identity](../src/hw4_identity.py). Compare masked colour and contrast on the upper, middle and lower body with the projected motion of the silhouette. A detection ID can pass to the occluding car. With the host stopped, preserve an established stationary position while a second vehicle crosses its image. Accept a replacement observation only when the geometry and appearance agree. [Check simultaneous rear and side views](../src/hw4_shared_views.py) for duplicate vehicles. Keep ambiguous pairs separate. A forecast retains the last measurement timestamp and fixed body dimensions.
2. [Update motion](../src/hw4_motion_guard.py). When the host is almost stopped, use several clear side profiles and signed bearing changes to recognize cross traffic. Combine the ground contact, angular width and apparent height when they agree. Limit heading changes and lateral corrections, test the vehicle footprints, and check the projected silhouette against each usable observation. A camera change alone cannot reset speed.

On the second additional interval, a white sedan interrupted the view of a stationary blue SUV. With the new tracker the SUV keeps ID 6. The sedan keeps ID 107 between the front and right pillar views. At 16.40 s both positions are predictions. The first new pillar observation of the sedan arrives at 16.43 s. The estimated forward coordinate of the sedan at 16.40 s changed from 18.4 to 30.7 m. We have no surveyed distance for that point. In the eighth additional interval, a gray SUV previously appeared twice for 190 frames across the left side and rear views. The replay now shows one vehicle throughout that overlap.

#### How we measured the change

All nine intervals come from the same drive. The main replay is the only clip in the release. Vehicle tracking consumes current and earlier synchronized measurements. We replayed the first 85% of each interval separately. All 4,500 steps matched the corresponding full-run outputs. The recorded masks, host telemetry, offline scene fitting and display playback are separate parts of the experiment. These checks establish neither live throughput nor performance on a different drive.

We measure lateral deviation in the host's rightward direction after transforming three displayed positions to world coordinates. The middle sample is compared with the midpoint of the endpoints over 0.2 s. Windows overlap and include real turns. A gap is a disappearance followed by a return of the same ID and segment. Rejoining a previously split ID can create a counted gap. A pair of overlapping footprints can be a depth error or two tracks for one car. Ground-truth identities are unavailable.

| Metric | Previous | After identity pass | After motion pass |
| --- | ---: | ---: | ---: |
| Windows above 10 cm lateral deviation | 146 | 139 | 79 |
| Gaps in an ID and segment | 87 | 84 | 84 |
| Pairs with overlapping footprints, summed over frames | 346 | 165 | 164 |
| Capture residuals over 1 m or yaw steps over 10° | 0 | 0 | 0 |

The previous and final passes had 35,536 and 35,457 eligible windows. Overlapping footprints dropped mainly because one vehicle was drawn twice for much of interval 8. The change did not introduce any new conflicting pairs. There were still 99 overlapping pairs summed over interval 5.

| Interval | Frames | Over 10 cm | Lateral P95 (cm) | Gaps | Mean image centre error (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main | 600 | 29 → 9 | 4.14 → 3.46 | 38 → 34 | 6.712 → 6.715 |
| 1 · Straight | 225 | 1 → 0 | 3.75 → 3.23 | 1 → 1 | 9.304 → 9.114 |
| 2 · Stop | 600 | 47 → 39 | 2.88 → 2.63 | 5 → 6 | 6.904 → 6.813 |
| 3 · Curve | 600 | 8 → 1 | 2.56 → 2.60 | 5 → 5 | 6.084 → 5.789 |
| 4 · Oncoming traffic | 600 | 18 → 6 | 4.66 → 4.10 | 24 → 24 | 9.378 → 9.384 |
| 5 · Highway | 600 | 0 → 0 | 3.71 → 3.65 | 7 → 7 | 7.076 → 6.688 |
| 6 · Highway continuation | 300 | 12 → 6 | 4.31 → 3.81 | 1 → 1 | 8.337 → 8.371 |
| 7 · Longer replay | 1170 | 0 → 0 | 2.72 → 2.69 | 1 → 1 | 7.483 → 7.476 |
| 8 · Additional check | 600 | 31 → 18 | 3.92 → 4.06 | 5 → 5 | 8.625 → 8.612 |

**Limits.** Lateral P95 fell from 3.73 to 3.44 cm overall and increased in interval 8. Gaps of at most three frames fell from 75 to 70, but the total number of missing vehicle samples inside gaps increased from 172 to 180. Some reinstated IDs would previously have been counted as separate cars. Occlusions, clipped silhouettes and distant vehicles still cause missed tracks and wrong orientations. The maximum single-step capture residual rose from 0.84 to 0.94 m and the largest heading change rose from 4.87° to 7.80°.

**Camera handoffs.** We counted 86 transitions in each replay where successive direct observations of a track used disjoint camera sets within 0.46 s. At the handoff we compared the new position with the previous measured position advanced at its estimated world velocity. The 95th percentile fell from 0.297 to 0.227 m. This measures continuity conditional on the ID being maintained. It does not estimate ID recall.

**Image check.** Compare projected 3D box centres to the same camera-local mask boxes in both versions, excluding clipped, narrow (under 16 pixels) or invalid projections. On 30,675 shared samples the mean error went from 7.581 to 7.502 pixels on the 640 × 416 camera grid. The chase view is 640 × 360. The 0.4 s constant-velocity forecast error went from 11.664 to 11.530 pixels across 24,687 shared camera-local samples at the target frames. Later boxes were used for scoring only. The subset and scoring rule differ from the historical forecast benchmark below.

**Replay.** Run `python -B -m unittest test_hw4_identity` from `src` for synthetic checks. With the private replay inputs, run [the exporter](../src/export_hw4_identity.py) with `--before` for the heading replay, `--audit` for its compressed synchronized observations, `--cache` for the corresponding mask stream and `--output` for a separate JS file. It checks timestamps, rig, assignments, body dimensions and observation history. Keep the original and verify the new `identity` block before installing the generated file as `multi_vehicle_data.js` in the local viewer.

### Heading and position continuity

A turning vehicle can appear to travel straight when its position comes from one camera. The direction experiment uses the silhouette and the changing bearing as two more clues. It also exposed a failure mode at intersections. When two detections overlapped, a track could adopt a different orientation and depth in one step.

Open **차량 방향 전후** in the viewer, or use `joint_fit.html?review=crossing`. The left pane shows the [previous IMM replay](https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases/tag/demo-a8ebe3a). The right pane adds the new pass. Select **측면 차량 방향** at 3.90 s or **오른쪽 차량** at 2.23 s. The arrow shows estimated body orientation relative to the host vehicle. Positive angles turn right. The line records 0.6 s of past displacement, so it can be short even when the arrow points sideways.

#### What the tracker can see

1. [Fit orientation candidates](../src/hw4_profile_fit.py) using instance outlines, fixed body dimensions and the calibrated camera. The [track history](../src/hw4_crossing.py) carries hypotheses across short gaps and checks new silhouettes against previous bearings.
2. [Update world poses](../src/hw4_pose_continuity.py) using elapsed time, the shortest angular difference and the previous world velocity. Limit how quickly a new heading can replace the previous one. With a single camera the IMM usually supplies most of the position and speed. A rejected observation cannot start a new orientation for a coasting stopped track.
3. Check for newly overlapping vehicle footprints at capture and display time. Preserve IDs, segment boundaries, body dimensions, visibility and state labels. Only the vehicle pass is causal. The viewer plays stored results over a scene fitted offline.

#### What changed

We evaluated the same nine intervals listed [below](#vehicle-motion-with-camera-checks), totaling 5,295 frames from one drive. Each transition joins consecutive samples of the same ID and segment, including predictions. The unpublished direction trial is a diagnostic baseline. The deployed comparison is IMM versus the new pass.

| Measure | Previous IMM | Direction trial | New pass |
| --- | ---: | ---: | ---: |
| Heading changes over 10° in 39,979 transitions | 0 | 12 | 0 |
| Maximum heading change | 2.88° | 143.37° | 4.87° |
| Capture position residuals over 1 m | 6 | 14 | 0 |
| Maximum capture residual | 1.28 m | 15.02 m | 0.84 m |
| Display position residuals over 1 m | 3 | 11 | 0 |
| Capture residuals over 0.5 m | 120 | 228 | 150 |
| Lateral deviations over 10 cm in 35,536 windows | 95 | 489 | 146 |

The residual is the distance from the previous world position advanced by the previous velocity for the elapsed time. Heading changes use wrapped world angles. Lateral deviation uses the midpoint of a 0.2 s window relative to the line between its ends, projected on the host's lateral axis. Overlapping windows can count the same event more than once. These measurements describe continuity. They cannot validate the true vehicle pose. The rate limit itself reduces the maximum measured angle and can delay a genuine turn.

**Trade-off.** The new pass avoids the largest jumps but adds small corrections. In the intersection interval, 10 cm excursions numbered 3 with IMM, 332 in the trial and 47 in the new pass. Across 27,766 eligible camera observations, extrapolating 12 ticks at constant velocity gave a mean absolute projected box-center error of 8.94 px with IMM and 9.00 px with the new pass. On the 824 affected observations the error rose from 13.24 to 15.26 px. Later detections served only as evaluation targets. Matching a detector box cannot establish accuracy in metres.

**Published 20 seconds.** Only 78 of 9,785 vehicle samples changed. Both IMM and the new pass had zero events over 10° or 1 m. The trial had two and one respectively. Lateral deviations above 10 cm numbered 29, 79 and 29 for IMM, trial and new pass. The 95th percentile rose slightly from 4.13 to 4.14 cm. Remaining errors include occlusions, uncertain depth and occasional delays when a vehicle turns.

#### Reproduce locally

Run the [joint export](#local-replay) with `--prefix 118 312` to check the initial portions independently. From `src/`, run `python -B -m unittest test_hw4_crossing test_hw4_motion_replay`. With the local inputs, run `python -B audit_hw4_world.py --audit <aligned-audit.json.gz> --replay <multi_vehicle_data.js>`. The audit selects `beforeHeading` and `frames` for this version. Its `innovation` block reports the capture thresholds. On older exports it selects the latest available pair. No recording, tracking data or scene bundle is distributed in this repository.

### Vehicle motion with camera checks

In the local viewer, select **이전 IMM 전후** or open `joint_fit.html?review=imm&sample=all`. The left pane replays the [previous world tracker](https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases/tag/demo-dd1f664). The right pane uses camera reprojection and an interacting multiple model (IMM) filter. The two views share the six camera clocks, calibration, 640 × 360 renderer, road photos and jointly fitted scene. Select **20초 전체 지표 보기** for numerical results, including excursions over 10 cm.

| Scene | What to inspect |
| --- | --- |
| `sample=pillar` · 3.83 s · #65 | A vehicle in the right pillar view. Its estimated centre moves 81.5 → 25.1 cm in the preceding 0.5 s. |
| `sample=moving` · 7.37 s · #92 | Oncoming traffic seen by several cameras. Compare the short trails during the pass. |
| `sample=stopped` · 9.33 s · #188 | A regression in the right camera overlap. The estimated centre moves 16.5 → 71.5 cm over 0.5 s. |
| `sample=residual` · 11.37 s · #321 | The current pose is predicted. A car can drift into a visibility gap if the prior anchor was wrong. |

#### Estimation

1. [Project the locked body](../src/hw4_body_projection.py) at capture time. For each assigned camera, differentiate the projected 3D box edges with respect to horizontal world position. Use the box centre and bottom as image cues. For a partial silhouette, the visible side can constrain bearing. A clipped box does not establish new depth.
2. [Mix the motion hypotheses](../src/hw4_vehicle_imm.py). Each ID and segment has stationary, constant velocity and coordinated turn branches. The filter mixes the previous branch means and covariances, predicts each model and updates the probabilities using the observation likelihood and the existing motion classification. The percentages in the viewer describe motion. The upstream tracker still decides whether a vehicle exists and whether to display it.
3. [Verify the stationary anchor](../src/hw4_park_anchor.py). Use up to 1.65 s of earlier and current bearings. For a nearly head-on approach, relative height changes **within one lens** can help constrain range. A vertical contact mismatch weakens the depth correction. A parked car held through a completely blind tick keeps its world position. A [parking-row orientation](../src/hw4_parking_axis.py) can be initialized from nearby vehicles at birth.
4. [Update the displayed pose](../src/hw4_motion_review.py). Bound the correction relative to predicted travel after switching cameras. A returning ID keeps its filter history but yields to continuously visible neighbours when footprints conflict. Apply the display delay separately. The display prediction never enters the next observation.

The earlier world estimate, the fitted body and the detector boxes share evidence. These probabilities and covariance estimates are model-dependent. They have not been calibrated against surveyed vehicle positions. The tracker uses available measurements through each aligned capture. The 3DGS scenery and the replay assets are prepared offline. Video playback at 30 fps says nothing about live tracking throughput.

#### Paired results

The left side of each arrow is the previous world tracker. We replayed identical detections and camera assignments. All 9,785 vehicle samples on the main interval retained their IDs, segment boundaries, state labels and visibility flags. This isolates the pose update. It cannot remove an existing blink or repair a broken identity. The footprint check found no new overlaps. We replayed 22 truncated sequences across the nine intervals. At every cutoff the assignments, poses and mixture diagnostics matched the corresponding prefix of the full replay.

| Main replay, 20 seconds | Paired samples | Before | After |
| --- | ---: | ---: | ---: |
| Stopped, median displacement over 0.5 s (cm) | 2,200 | 33.35 | 25.83 |
| Moving, lateral P95 (cm) | 2,006 | 3.73 | 3.28 |
| Moving, longitudinal P95 (cm) | 2,006 | 12.90 | 13.48 |
| All states, lateral P95 (cm) | 7,968 | 5.09 | 4.13 |
| Windows with lateral deviation above 10 cm | 7,968 | 53 | 29 |
| Reacquisition, correction P95 (cm) | 348 | 23.45 | 17.68 |
| Camera change, correction P95 (cm) | 20 | 17.99 | 11.69 |
| Projected contact residual P95 (px) | 6,540 | 15.60 | 16.00 |

The 20 camera changes give limited evidence. Their median correction **increased** from 2.49 to 2.78 cm. Among 50 stationary track segments with enough history, median drift decreased on 38 and increased on 12. In the inspected right-side stationary group the median displacement fell from 47.85 to 39.98 cm, while contact residual P95 rose from 17.87 to 19.41 px. For left-side moving traffic, lateral P95 fell from 4.21 to 3.61 cm and contact residual P95 fell from 16.55 to 14.11 px.

A lateral or longitudinal deviation compares the midpoint of seven consecutive poses with the midpoint of the line between the endpoints, 0.2 s apart. Axes follow the ego heading at the middle sample. Stopped displacement compares the endpoints of 16 consecutive poses. Windows retain one ID and segment, and state-specific windows require one label throughout. Real acceleration and turning contribute to the deviations. Overlapping windows can count one disturbance several times.

The contact residual compares the lower centre of the projected body box with the lower centre of its detection at capture time, in 640 × 416 detector pixels. It excludes predicted samples, boxes within 3 px of a boundary and boxes smaller than 6 px on either axis. This uses the same detections that inform the tracker, so it is a consistency check. The distance to the true tire contact point is unknown.

#### Additional intervals from the same recording

All nine non-overlapping intervals use one fixed set of parameters. The last row of footage was evaluated after fixing the estimator. A dash means there was no qualifying window. The pooled row uses all eligible samples, so longer tracks have greater weight.

| Source and first–last sampled frame | Seconds | All lateral P95 (cm) | Moving lateral P95 (cm) | Stopped median (cm) | Contact P95 (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `clip_00` · 372–1090 | 20 | 5.09 → 4.13 | 3.73 → 3.28 | 33.35 → 25.83 | 15.60 → 16.00 |
| `clip_00` · 1116–1384 | 7.5 | 4.89 → 3.63 | 3.44 → 3.31 | 11.84 → 15.08 | 14.66 → 12.64 |
| `clip_00` · 1404–2122 | 20 | 3.12 → 2.55 | 3.64 → 3.19 | 0.00 → 0.00 | 12.20 → 12.57 |
| `clip_01` · 3510–4228 | 20 | 3.08 → 2.46 | 1.37 → 1.62 | — | 14.19 → 13.16 |
| `clip_04` · 10020–10738 | 20 | 5.51 → 4.61 | 4.86 → 3.75 | 47.74 → 45.50 | 20.73 → 20.63 |
| `clip_02` · 5475–6193 | 20 | 4.99 → 3.71 | 4.43 → 3.29 | 113.55 → 99.65 | 18.54 → 15.70 |
| `clip_02` · 5100–5458 | 10 | 5.14 → 4.31 | 4.26 → 2.95 | 39.99 → 58.72 | 19.40 → 15.29 |
| `clip_03` · 7205–8607 | 39 | 3.01 → 2.69 | 0.94 → 1.18 | 5.23 → 11.15 | 11.02 → 11.38 |
| `clip_04` · 9275–9993 | 20 | 4.82 → 3.87 | 3.97 → 3.28 | 48.98 → 46.48 | 19.02 → 19.79 |
| **Pooled** | **176.5** | **4.53 → 3.63** | **3.69 → 3.13** | **5.80 → 7.04** | **16.62 → 16.25** |

All-state lateral P95 fell in every interval. Across 35,536 overlapping windows, the count above 10 cm fell from 175 to 95. Moving-only lateral P95 rose in two intervals. Across 5,201 stopped windows the median displacement increased, even though its P95 fell from 132.14 to 121.06 cm. On 378 disjoint stopped windows, sampled greedily per track, the median fell from 9.45 to 6.32 cm. This sensitivity to sampling and the pooled increase in reacquisition P95 (25.61 → 27.47 cm) are reasons to inspect individual failures. Further recordings and independent position references are needed to test generalization.

#### Reproduce the comparison

Use the [local replay](#local-replay) command and the same synchronized mask cache. The export retains `beforeWorld` (after six-camera matching and motion classification), `beforeIMM` (previous world tracker), `beforeHeading` (IMM poses), `frames` (latest poses) and `imm` (IMM diagnostics). Older exports without the last motion pass keep their original comparison. From `src/` run

```powershell
python -B -m unittest test_hw4_body_projection test_hw4_parking_axis test_hw4_park_anchor test_hw4_vehicle_imm test_hw4_motion_review test_hw4_motion_replay
python -B audit_hw4_world.py --audit "$work/telemetry.json.gz" --replay "$joint/multi_vehicle_data.js"
python -B validate_hw4_world_drive.py --folder tesla_hw4/videos/clip_04 --clip clip_04 --pre-roll 8705 9265 --start 9275 --frames 600 --prefix 200 450 --out "$work/clip04-imm"
```

The [audit](../src/audit_hw4_world.py) checks identity, state, visibility, finite values, mixture weights and new overlaps. It reports motion and image metrics separately. The camera-change check uses the previous capture, its velocity and the current exposure time. A change requires two disjoint camera sets no more than 15 display ticks apart. A reacquisition needs a direct 3D observation following a tick without one. Both checks require the same ID and segment on consecutive ticks. An ID swap can evade these checks.

### Causal world motion

Select **이전 정지·이동 보정 전후** or open `joint_fit.html?review=world&sample=all` in the local viewer. The left side shows the previous motion classifier and the right side adds the world motion filter. Both sides use the same associations, visibility, vehicle sizes, camera poses, static scene and road. Select **오른쪽 정지차** (9.33 s), **왼쪽 이동차** (7.37 s) or **밀림이 남은 차** (11.37 s) to follow a single track. The last example shows a regression. Open **20초 전체 지표 보기** for the aggregate results.

The [world motion filter](../src/hw4_world_motion.py) keeps one state per 3D ID and continuous segment across cameras. A stopped vehicle holds its world position between observations. An angular residual beyond the tolerance can move the anchor in bounded steps. Recent parallax and nearby parked vehicles can constrain range. A moving vehicle follows a coordinated turn with damped longitudinal acceleration. New observations correct the estimate according to camera geometry. The tracker never feeds a pose extrapolated to display time back into the filter.

#### Results on the 20-second reference

All 9,785 paired poses share the same motion labels. There were 3,122 stopped, 2,135 moving and 4,528 undecided poses. The previous and current paths use the same 600 display times.

| Measure | Samples | Previous | Current |
| --- | ---: | ---: | ---: |
| Stopped displacement over 0.5 s, median | 2,200 | 72.12 cm | 33.35 cm |
| Stopped displacement over 0.5 s, P95 | 2,200 | 179.46 cm | 141.23 cm |
| Moving lateral deviation, P95 | 2,006 | 5.00 cm | 3.73 cm |
| Moving longitudinal deviation, P95 | 2,006 | 18.27 cm | 12.90 cm |
| Moving lateral deviations above 10 cm | 2,006 | 15 | 3 |
| All lateral deviations, P95 | 7,968 | 6.39 cm | 5.09 cm |
| Detection bottom-centre residual, P95 | 6,540 | 14.96 px | 15.60 px |

A stopped window spans 16 consecutive display times. For each seven-sample window (0.2 s), we subtract the midpoint of the two end positions from the middle position and measure the absolute components along the ego vehicle's right and forward axes. Real turns and acceleration contribute. Windows overlap, require one continuous identity and, for state-specific measures, the same motion label throughout. P95 denotes the 95th percentile. These measurements describe smoothness. They do not establish accuracy.

Median displacement improved for 36 of 50 eligible stopped tracks and increased for 14. Lateral P95 improved for all 20 eligible moving tracks in this interval. None of the 170 consecutive stopped steps without fresh evidence moved more than 1 mm. Camera association is unchanged. Of 45 previously reviewed transitions, 41 retained the same identity.

Restricting evaluation to windows with direct observations at every step gave the same trend. Stopped median displacement fell from 56.97 to 27.61 cm across 525 windows. Moving lateral P95 fell from 5.16 to 3.85 cm across 1,641 windows. Using the earliest eligible non-overlapping windows per track also reduced both measures, from 67.74 to 36.34 cm and from 5.33 to 3.76 cm respectively.

The image check measures distance between projected 3D box and detected 2D box bottom centres at 640 × 416. It uses the same direct observations on both sides and excludes small, clipped and invalid projections. The 95th percentile grew by 0.64 px even as the count above 25 px fell from 77 to 62. Box edges can move with occlusion. Independent 3D labels would be needed to measure true position error.

#### Additional intervals

These five disjoint intervals add 87.5 seconds from the same drive. They exercise several road headings, braking, occlusion and high speed. They are development checks on one recording. The reference clip retains its original road direction prior. Each additional interval initializes the prior for new tracks from the current ego heading on **both** sides. Each interval starts with a fresh tracker.

| Clip and first front frame | Duration | Stopped median, cm (windows) | Moving lateral P95, cm (windows) | Image P95, px |
| --- | ---: | ---: | ---: | ---: |
| `clip_00` 1116 | 7.5 s | 20.11 → 11.84 (76) | 3.73 → 3.44 (286) | 13.43 → 14.20 |
| `clip_00` 1404 | 20 s | 0.54 → &lt;0.01 (2,242) | 4.95 → 3.64 (1,682) | 11.94 → 12.20 |
| `clip_01` 3510 | 20 s | No eligible window | 2.10 → 1.37 (1,789) | 13.59 → 14.19 |
| `clip_04` 10020 | 20 s | 92.91 → 47.74 (382) | 8.47 → 4.86 (2,176) | 19.69 → 20.72 |
| `clip_02` 5475 | 20 s | 84.86 → 113.55 (39) | 6.25 → 4.43 (2,160) | 17.53 → 18.54 |

The high-speed interval had only five eligible stopped tracks. Four drifted more. The short straight interval also showed a rise in moving longitudinal P95 from 12.91 to 14.89 cm. Image P95 rose in all five intervals. The braking interval lacked two right-pillar exposures, which were left unobserved.

#### Reproduction and timing

Run the [joint export](#local-replay) above with the calibrated rig, camera clock and local assets. In current exports, this earlier experiment compares `beforeWorld` with `beforeIMM`. In the original two-pass export the latter was called `frames`. The [audit](../src/audit_hw4_world.py) only reads the outputs. The [interval validator](../src/validate_hw4_world_drive.py) uses the six video files and matching camera and telemetry tables, without requiring a new Gaussian scene. Give it a fresh output folder.

```powershell
python -B -m unittest test_hw4_world_motion
python -B audit_hw4_world.py --audit "$work/telemetry.json.gz" --replay "$joint/multi_vehicle_data.js"
python -B validate_hw4_world_drive.py --folder tesla_hw4/videos/clip_04 --clip clip_04 --pre-roll 9390 9810 --start 10020 --frames 600 --prefix 120 300 593 --out "$work/clip04-world"
```

To repeat the reference interval with the standalone validator, select `--clip clip_00 --start 372 --pre-roll 32 372 --reference-axis --viewer-order` and use its corresponding video folder. The last flag retains the original camera iteration order. Small differences in a legacy bearing update can otherwise persist after a handoff. Additional intervals used the default order on both sides.

Replaying the reference with 36, 119, 175, 285, 477 and 599 samples reproduced the full run through each cutoff. We also truncated the mask file to 175 timestamps and reran the tracker from camera input. All 3,998 paired poses and assignments matched the viewer through the cutoff. Three shorter replays per additional interval also matched. Only current and earlier aligned observations and ego telemetry enter the vehicle update. Camera clocks are calibrated on an earlier interval. The rear stream in the reference uses a native index offset of +17 at 36 Hz. A live implementation may need to buffer streams. The scene and masks were prepared offline. The video rate of 30 fps is a playback setting.

### Occupancy and motion

The local viewer can compare two independent estimates at the same camera exposure. **A** tracks individual vehicles. **B** estimates which parts of space contain vehicles and how those regions move. The public chase video uses A. B runs separately and has no effect on the trajectories or background.

Open `joint_fit.html?space=1` or click **차량·점유 비교**. Try **7초 교행**, **9.93초 주차열** and **16.8초 가림**. Click a box in A to follow its current track segment. The readout compares its speed with the median speed in B inside that footprint. Each map retains its original estimates. **영상으로 이동 검증** switches between motion from the occupancy grid and motion checked against the cameras. Purple indicates unknown motion. Dashed boxes indicate a held track. Dark wedges fall outside the rectified views.

**윤곽 겹치기** shows 2D masks in blue and projected vehicle voxels in orange. White indicates overlap. Pink hatching calls attention to large regions with weak evidence in the camera masks. We count a connected region when at least 64 rays hit it in one camera. We flag it when under 10% of its hits lie within one sample of a detected mask across the available views. This is a review aid. It never deletes a detection, changes a velocity or treats missing evidence as free space.

#### Method and evidence

- We exported the single-frame [FlashOCC M0 model](https://github.com/Yzichen/FlashOCC/blob/449dc7947d6549ccb72a99d6f6d8c02f166ec0dd/projects/configs/flashocc/flashocc-r50-M0.py). [Six calibrated views](../src/hw4_occ_rig.py) feed an 80 × 80 m grid with 200 × 200 × 16 cells at 0.4 m resolution. Changing the projection or rig invalidates the [packed graph](../src/hw4_occ_packed.py).
- We estimate [grid displacement](../src/hw4_occ_flow.py) against earlier maps after compensating for ego motion. We check it with [image tracks](../src/hw4_occ_bearings.py) at the first visible surfaces. [Repeated evidence](../src/hw4_occ_motion.py) is required for a stop. The motion estimator uses current and past images and telemetry. M0 supplies occupancy only. No YOLO labels or vehicle tracks enter B.
- [Scoring](../src/hw4_occ_report.py) reads saved predictions. The first 227 exposures of an independent truncated run matched the corresponding prefix of the full run. Later observations are used only for retrospective scoring. The camera calibration, pre-roll clock and scene reconstruction are prepared separately.
- We compared five sampling profiles on this drive and selected `mixed`. The input uses a 704 × 256 rectified crop per camera. The front camera retains its original depth bins. Other cameras scale depth by the focal ratio. This is a domain transfer experiment with no 3D ground truth.

| Check over 600 timestamps | Grid motion | With image checks |
|---|---:|---:|
| Right row, stationary verdict on 485 common readings | 41 | 457 |
| Left traffic, approaching verdict on 286 common readings | 264 | 267 |
| Right row, available readings out of 1,515 | 761 | 568 |
| Left traffic, available readings out of 674 | 301 | 290 |
| Occupied again at predicted location after about 0.33 s | 63.61% | 64.08% |
| Same check on cells with a checked velocity | 66.73% | 66.33% |

We used the same reviewed groups as in the motion comparison. A box needs a direct observation in A, a centre inside the grid and a footprint of at least four cells. A speed reading needs at least four sufficiently confident cells. A speed of at most 1.5 m/s counts as stationary. A forward component below −3 m/s counts as approaching. Unknowns stay in the coverage denominator. Of 568 available right-hand readings, 540 indicated a stop. Of 290 on the left, 271 indicated approaching traffic. These are observations across time, so the same vehicle can contribute many times.

The location check uses 1,147,661 source cells whose predicted destinations all lie inside the later field of view. A missing velocity defaults to zero **only for this score**. Assuming zero for every cell gives 60.25%. A second 20-second interval in the same recording went from 81.95% to 82.63% with image checks. Future occupancy is itself an estimate. A hit does not establish vehicle identity.

With the viewer field-of-view mask, pooled vehicle silhouette IoU against YOLO was 37.36% on the main interval and 62.51% on the later interval. We sampled the original views every eight pixels and excluded two missing right-pillar exposures in the later interval. The left pillar and left repeater account for 75% of mask area there. In the main interval, 135 of 1,457 large region observations triggered review across 127 frames. At 9.93 s a region over the left median matched only 61 of 2,423 sampled vehicle rays. Parked cars can merge, foliage can resemble a vehicle, and an occluded car can disappear entirely.

#### Reproduce the occupancy comparison

Run from `src/` after generating the private [vehicle replay](#causal-vehicle-motion). Obtain the [M0 checkpoint](https://github.com/Yzichen/FlashOCC) separately. The exporter checks its digest. The local export used PyTorch and ONNX 1.17.0. On Windows the GPU run used ONNX Runtime DirectML 1.24.4 in place of the CPU runtime. Use the appropriate adapter index or omit `--device` to use the CPU. Each run needs a new output directory.

```powershell
$work = '.orbit-review/vehicle_stability/aligned'
$joint = 'tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/fixed_calibration/joint_fit'
$pair = "$joint/causal_vehicle_data.js"
$run = "$work/occ-reference"
python -B hw4_occ_network.py flashocc-r50.pth "$work/graphs"
python -B export_hw4_occ.py --clock "$work/clock.json" --networks "$work/graphs" --profile mixed --device 1 --flow --folder $run
python -B hw4_occupancy_eval.py --viewer-mask --masks "$work/drive.gz" $run
python -B hw4_occ_report.py $run --pair $pair --output "$work/occ-report.json"
python -B export_hw4_occupancy_view.py $run $pair "$joint/occupancy_replay.js" --masks "$work/drive.gz"
python -B export_hw4_occupancy_cameras.py $run $pair --masks "$work/drive.gz" --output "$joint/occupancy_cameras.js"
python -B -m unittest test_hw4_occupancy test_hw4_occ_replay
```

For named subsets, add `--cohorts` with the same local group file used in the vehicle audit. For the alternate interval run the estimator with `--start 1404`, a fresh folder and the corresponding mask cache for scoring. The viewer requires a matching A replay. Keep the camera strips, checkpoints, graphs and replay data private.

The optional FP16 path runs the calibrated image, lifting and voxel stages on one device. Readers process different cameras at the same timestamp. The motion workers process the same exposure and join before the next observation.

```powershell
python -B hw4_occ_packed.py flashocc-r50.pth "$work/graphs" --profile mixed --half
python -B export_hw4_occ.py --clock "$work/clock.json" --packed "$work/graphs/mixed-fp16.onnx" --device 1 --profile mixed --readers 3 --flow --parallel-motion --folder "$work/occ-packed"
```

On an RTX 3050 Laptop GPU, median time for B with decoded inputs went from 280.7 ms in the split FP32 run to 167.4 ms in the packed FP16 run and 147.4 ms with concurrent motion estimation. Reading the six original videos brought the packed run to 294.7 ms sequentially or 240.7 ms with three camera readers and concurrent motion estimation. The latter had a 327.1 ms 95th percentile. Both FP16 runs produced identical occupancy and motion arrays across all 600 exposures. FP16 changed approximately 0.35% of the FP32 voxel labels. These times exclude the first ten steps, A, rendering and writing the results to disk. Playback uses precomputed data.

### Adaptive vehicle visibility

When a 3D measurement drops out, the viewer now decides at each exposure whether to keep drawing that vehicle. The [previous replay](https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases/tag/demo-631d027) allowed two input ticks for motion alone and six with supporting evidence. Both paths in the new viewer receive the same 6,384 measurements, 352 track segments and 20,120 detections from six cameras. They share calibration, vehicle dimensions, scene geometry and the presentation clock.

#### Decision rule

1. After a 3D measurement, save the existing Kalman filter’s full world position and velocity covariance for the vehicle ID and segment. [Propagate it](../src/hw4_hold.py) to presentation time with the motion model’s process noise. Retain the cross terms and estimate lateral and depth uncertainty along the current viewing ray. A separate drift allowance grows with elapsed time and recent changes in estimated velocity.
2. Update a Bernoulli existence estimate once per exposure. Detection quality, truncation, supporting masks, image correlation, a camera boundary or an unexplained miss affect the update. The likelihood ratios and drift terms are engineering assumptions. The displayed probabilities have no independent calibration.
3. Discount that estimate for both absolute position uncertainty and uncertainty in displacement since the last measurement. A confirmed silhouette helps constrain bearing. It cannot reset depth, covariance or the 3D timestamp. The [visibility check](../src/hw4_track_visibility.py) requires a score of at least 0.58 and rejects conflicts and overlapping bodies. An expired prediction requires another direct measurement to resume. The longest displayed age on this clip was ten input ticks (278 ms). This is an observed maximum.
4. The decision uses current and earlier observations. A separate display correction smooths the return to the measured position. The recording, static scene, camera trajectory and detector outputs were processed offline. The rendered frame rate measures playback.

#### Compare the same 20 seconds

Open `joint_fit.html` and select **유지 시간 비교 → 20초 전체 재생**. The left panel uses the previous limits. The right panel uses the adaptive score. The two panels share camera controls and a timeline. Each bookmark magnifies the same image coordinates on both sides. Try **8.97초 · 궤적 유지** for a visible change, **10.33초 · 예측 중단** for an earlier stop and **16.40초 · 같은 결과** for a control. Select **현재 구간 ¼배속 반복** to step through every intervening frame. Use `?review=long` to open the 222 ms mask-supported prediction at 8.67 s.

| All six cameras | Previous limits | Adaptive |
|---|---:|---:|
| Intervals with an internal gap | 90 | 73 |
| Missing vehicle-frames within those gaps | 190 | 160 |
| Single-frame gaps | 47 | 37 |
| Displayed poses after the final measurement of each segment | 871 | 1,118 |
| Returns following a displayed prediction | 272 | 289 |
| 95th percentile of the return jump, m | 0.4221 | 0.4229 |
| Overlapping pairs involving a predicted pose under the audit’s footprint test | 0 | 0 |

The [paired audit](../src/audit_hw4_aligned.py) checks all 362 intervals between consecutive measurements of a given ID and segment with at least one intervening playback frame. Seventeen became continuous, nine gaps shortened, one grew by a frame, and no previously continuous interval broke. The 17 recoveries started beyond 21 m in estimated range. Many fall outside the elevated forward view. The older optical-flow check, reported separately, pairs only camera correspondences up to seven input ticks apart.

The trade-off is longer persistence after the last measured pose. There were 253 additional vehicle-frames there and six removals. No later 3D observation of that segment can validate these predictions. The data do not establish how many were false positives. Median and 95th percentile near-range reprojection residuals remained 6.79 and 19.47 camera pixels over 670 paired samples. The experiment measures continuity, with no independent ground truth for accuracy or identity.

#### Withhold detections

The [dropout test](../src/stress_hw4_tracking.py) branches the saved replay at 54 starting points, withholds all six cameras’ detections together and keeps the images available. The table counts eligible vehicle trials that stayed visible throughout the gap **and** regained the same direct ID on the first frame back. Trials can share vehicles. The association algorithm is unchanged.

| Hidden playback frames | Eligible trials | Previous | Adaptive |
|---:|---:|---:|---:|
| 1 | 477 | 448 | 451 |
| 2 | 448 | 412 | 423 |
| 3 | 417 | 361 | 386 |
| 4 | 398 | 280 | 342 |
| 6 | 365 | 0 | 193 |

A second 20-second interval starting at stamp 1404 in the same drive used telemetry poses. Gaps went from 18 to 12, with seven recoveries and one new break. This interval informed development. Evaluation on another drive remains open.

#### Reproduce the comparison

Run the [aligned replay](#align-vehicle-exposures-and-review-handoffs) below first to create the baseline audit, clocks and mask cache. Keep those files. From `src/`, use the following commands for the adaptive export. The new viewer file contains both policies. The audits and generated data stay local.

```powershell
$work = '.orbit-review/vehicle_stability/aligned'
$view = 'tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view'
python -B -m unittest -q test_hw4_hold
python -B export_hw4_aligned.py --adaptive --clock "$work/clock.json" --cache "$work/drive.gz" --audit "$work/adaptive.json.gz" --output "$view/fixed_calibration/joint_fit/aligned_vehicle_data.js"
python -B audit_hw4_aligned.py --cache "$work/drive.gz" --control "$work/main.json.gz" --audit "$work/adaptive.json.gz" --save "$work/adaptive.json"
python -B stress_hw4_tracking.py --cache "$work/drive.gz" --control "$work/main.json.gz" --audit "$work/adaptive.json.gz"
```

### Align vehicle exposures and review handoffs

The fixed-duration baseline uses the same camera calibration, 640 × 360 chase view, joint Gaussian background and road textures as [the previous release](https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases/tag/demo-ea4f353). Only the vehicle pipeline changes. The detector produces separate instance masks in 640 × 416 camera images. It uses YOLO26m-seg at the rear and YOLO26n-seg for the other five views.

1. [Estimate the camera clocks](../src/hw4_camera_clock.py) from chassis rotation before the replay. For reference stamp `s`, read `s` for the front and pillars, `s-1` for the two repeaters and `s+17` for the rear in this recording. Five disjoint windows in the replay agreed on the rear shift. Its rotation correlation increased from 0.18 to 0.89. These offsets describe the recorded counters. They cannot establish hardware latency or transfer to an unrelated recording.
2. [Match visible silhouettes](../src/hw4_track_links.py) to predicted bodies. A camera can leave an observation unmatched. Concurrent masks in one camera provide evidence that two nearby IDs belong to different cars. A clipped mask may confirm visibility without changing depth. Body dimensions stay fixed within a segment.
3. [Estimate world motion](../src/hw4_trajectory.py) with ego compensation, directional process noise and a soft lateral velocity constraint. When the lower contour has at least three plausible peaks, [check the tyre edges](../src/hw4_tyre_contact.py) against local contrast and projected axle spacing. A full silhouette provides a bearing constraint when the axle is unavailable.
4. [Bridge brief gaps](../src/hw4_track_visibility.py) from the most recent measured state. Motion alone lasts up to two input ticks. An unclaimed mask, image correlation or a verified camera seam can support up to six ticks (167 ms). A prediction never advances its own observation time. Check for overlap at both capture and presentation time.
5. The optional [stationary review](../src/hw4_stationary_fit.py) fits one fixed world pose to repeated observations of a candidate vehicle. It can use later frames. Selecting this layer leaves the forward estimate unchanged.

#### Local replay

Build the previous continuity experiment first. The following commands also require the original camera sequence tables and pre-roll starting at stamp 32, the local detector weights, telemetry and the reconstructed scene. Choose the DirectML adapter for the local GPU. All caches and exports below stay local.

```powershell
$work = '.orbit-review/vehicle_stability/aligned'
$view = 'tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view'
python -B -m unittest -q test_hw4_camera_clock test_hw4_aligned
python -B hw4_camera_clock.py --save "$work/clock.json"
python -B export_hw4_aligned.py --device 1 --clock "$work/clock.json" --cache "$work/drive.gz" --audit "$work/main.json.gz" --output "$view/fixed_calibration/joint_fit/aligned_vehicle_data.js"
python -B audit_hw4_aligned.py --audit "$work/main.json.gz" --cache "$work/drive.gz" --save "$work/main.json"
```

Open `joint_fit.html` in the aligned tracking mode and select **14.83초 · 끊김** or **16.03초 · 중복**. The left panel uses the previous trajectory and the right panel uses aligned exposures. Each run assigns its own IDs. The timeline distinguishes measured 3D poses, image-supported predictions, motion or seam holds, and gaps. Select **현재 구간 ¼배속 반복** to inspect the surrounding frames in sequence. Disable predictions to check where direct 3D measurement ends. The viewer can also show a source camera beside both virtual renders.

#### Vehicle validation

The [audit](../src/audit_hw4_aligned.py) counts all six cameras, including vehicles outside the visible chase view. The baseline is the previous published replay with its short prediction layer enabled. The two runs have different track segments (435 and 352) and different numbers of measured body poses (6,742 and 6,384). The matched checks below reduce that selection bias.

| Measure over 20 seconds | Previous | Aligned |
|---|---:|---:|
| Internal gaps in displayed track segments | 217 | 90 |
| Missing vehicle-frames inside those gaps | 524 | 190 |
| Gaps lasting one output frame | 80 | 47 |
| ID changes on 3,663 common optical flow matches | 79 | 27 |
| 95th percentile of position jumps on return, m | 0.614 | 0.422 |
| 95th percentile of absolute lateral travel in 0.2 s, m | 1.296 | 0.859 |
| Median near-range forecast residual, px | 7.61 | 8.42 |
| 95th percentile of near-range forecast residual, px | 46.21 | 26.41 |

- **Matched intervals.** The front and both pillars retain the same exposures in both runs. For each pair of track segments, group common measured endpoints separated by at least one intervening frame and at most seven source ticks. Of 198 intervals, 108 stayed continuous in both runs, 48 gained continuity, 12 lost it and 30 had gaps in both. There were 131 vs 62 missing positions among 348 intermediate samples.
- **Image correspondence.** Forward and backward optical flow supplies mutually consistent mask matches without consulting track IDs. Among 6,838 links, 3,663 had measured 3D identities at both ends in both runs. Another 136 had both endpoints only in the previous run, 180 only in the aligned run, and 2,859 in neither. The check measures consistency across images. No independent identity labels are available.
- **Geometry.** Forecast error compares the projected bottom center of a fixed-size body six output frames ahead with the later detection box on 181 paired samples within 20 m by the baseline estimate. Its median increased even as the largest residuals fell. The lateral metric uses 2,882 matched windows and includes real sideways motion. The return metric compares a re-observation with the preceding one-frame world prediction on each run's own returns.
- **Overlap.** Counting each pair once per frame, substantial overlap of footprints shrunk to 82% of each dimension fell from 58 to 0 with at least one estimated center within 20 m. There were still 222 overlapping pairs farther away. These are visual conflicts between estimated bodies.
- **Residual uncertainty.** Of 1,409 predicted vehicle-frames, 871 follow the last direct 3D measurement of their segment. A mask or appearance supported 742 of those, with 129 short holds on motion or at a seam. Later observations cannot verify these tails. Both missed cars and lingering predictions remain possible.
- **Offline check.** Five of 13 stationary candidates passed. On 54 observations reserved from the static pose fit, median bottom-center error fell from 5.12 to 4.02 px. The upstream tracker sees those frames. The test cannot establish parking status or resolve the front/back ambiguity of a stationary rectangle.

#### Separate timing from tracking

Running the previous tracker with the corrected camera times increased internal gaps from 217 to 227. The new tracker reduced that count to 90 on exactly the same 20,120 instance masks. The three runs produced 8,003, 7,643 and 7,793 displayed poses respectively. A shorter or missing track can itself lower the gap count.

To compare on identical inputs, rerun the previous tracker with the updated offsets. The optional [dropout test](../src/stress_hw4_tracking.py) also checks whether both normal runs reproduce their exported measurements before scoring any interruptions.

```powershell
python -B export_hw4_aligned.py --device 1 --clock "$work/clock.json" --cache "$work/drive.gz" --audit "$work/main-control.json.gz" --control
python -B audit_hw4_aligned.py --cache "$work/drive.gz" --control "$work/main-control.json.gz" --audit "$work/main.json.gz" --save "$work/matched.json"
python -B stress_hw4_tracking.py --cache "$work/drive.gz" --control "$work/main-control.json.gz" --audit "$work/main.json.gz"
```

The test forks both trackers at regular intervals. It hides all six sets of detector outputs for 1, 2, 3, 4 or 6 playback frames while leaving camera pixels available. The clean path continues separately. A test vehicle needs a unique matched mask assignment in both clean runs from the preceding frame through the first return. The test scores continuous display, the original ID and segment on the first re-observation, and both together. Repeated observations of one vehicle can qualify in several trials. Image outages and newly entering vehicles need separate tests.

With all six cameras on the same corrected exposures, the two trackers changed ID 104 and 28 times on 5,189 shared optical flow matches. Of 301 matched intervals, 74 gained continuity, 15 lost it, 174 were continuous in both and 38 had gaps in both.

The intervention test used 54 starting points at each duration. Each cell counts vehicle trials that stayed visible **and** returned under the original ID and segment. The denominator changes because a longer test requires a longer series of uninterrupted direct measurements in both reference runs.

| Missing detector frames at 30 fps | Previous tracker | Current tracker |
|---|---:|---:|
| 1 | 364 / 398 | 376 / 398 |
| 2 | 318 / 362 | 338 / 362 |
| 3 | 252 / 331 | 291 / 331 |
| 4 | 61 / 309 | 231 / 309 |
| 6 | 13 / 276 | 0 / 276 |

Six missing playback frames span seven or eight input ticks here. This exceeds the six-tick visibility limit. The current tracker stopped drawing every one of those vehicles during the gap. It still matched 259 of 276 to their original segment as soon as measurements resumed. Neither this test nor the image correspondences verify the predicted metric positions.

#### Later interval

A second 20-second interval begins at stamp 1404 in the same recording. For this check, use the same clock file and a separate mask cache. The control uses the previous association and motion logic at the same corrected exposures. Both estimates use telemetry poses for this interval. Two missing right-pillar exposures are treated as absent. This checks reuse within one drive.

```powershell
python -B export_hw4_aligned.py --device 1 --clock "$work/clock.json" --cache "$work/later.gz" --audit "$work/control.json.gz" --check-start 1404 --control
python -B export_hw4_aligned.py --device 1 --clock "$work/clock.json" --cache "$work/later.gz" --audit "$work/later.json.gz" --check-start 1404
python -B audit_hw4_aligned.py --cache "$work/later.gz" --control "$work/control.json.gz" --audit "$work/later.json.gz" --save "$work/later.json"
```

The later interval had 37 vs 18 internal gaps and 10 vs 3 ID changes on 7,960 common optical flow matches. The forward estimator processes synchronized exposures in sequence. Receiving the rear frame can require buffering 17 nominal ticks (472 ms). The main scene and camera path were built offline. The 30 fps figure describes playback only.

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
- **Occupancy architecture** — [FlashOCC](https://github.com/Yzichen/FlashOCC), [paper](https://arxiv.org/abs/2311.12058). The repository includes our inference implementation for the M0 architecture. Obtain pretrained parameters from the authors under the applicable terms.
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
