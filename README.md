# HW4 Reality View

By [Woo-Jeonghyeon](https://github.com/Woo-Jeonghyeon)

<p align="center">
  <a href="https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases/download/demo-a8ebe3a/hw4-reality-view.mp4"><img src="https://raw.githubusercontent.com/Woo-Jeonghyeon/hw4-reality-view/74eb1c065f46150c0bb18cfe635c0f4381bf1423/hw4-preview.webp" width="640" alt="Six-second chase view of the reconstructed road, a box truck, and oncoming traffic"></a>
</p>

<p align="center">
  <a href="https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases/download/demo-a8ebe3a/hw4-reality-view.mp4"><strong>Download the 20-second replay</strong></a> · 640 × 360 · 30 fps · <a href="https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases/tag/demo-a8ebe3a">Release notes</a> · <a href="https://github.com/Woo-Jeonghyeon/hw4-reality-view/releases">All versions</a>
</p>

This project turns footage from six Tesla HW4 cameras into an elevated chase view. **3D Gaussian Splatting and camera textures** reconstruct the road and static scenery. A separate tracker aligns camera exposures, estimates how vehicles move and keeps each vehicle’s dimensions fixed as it passes between cameras.

The preview loops from 4.5 to 10.5 seconds. The tracker checks each vehicle against its camera views and weighs three motion models for stopping, straight travel and turning. **On this 20-second replay**, median drift over half a second for stopped tracks fell from 33.35 to 25.83 cm. Moving vehicles’ 95th percentile lateral deviation fell from 3.73 to 3.28 cm. Image alignment got slightly worse. Across nine intervals of the same drive, median drift for stopped tracks rose from 5.80 to 7.04 cm. [See the paired measurements and limitations](docs/experiments.md#vehicle-motion-with-camera-checks).

The [local viewer](docs/experiments.md#viewer-controls) compares the previous and current tracks side by side. Open the settings for earlier tracker versions or compare a camera view with the recording. It also [compares vehicle tracks with six-camera occupancy and flow](docs/experiments.md#occupancy-and-motion). Tracking uses current and earlier observations. The video plays precomputed results at 30 fps. This independent research project has no affiliation with Tesla.

## Quick start

Check all six camera transforms on the CPU with Python 3.11 and NumPy. From the repository root in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r src/requirements.txt
.\.venv\Scripts\python.exe -B src/smoke.py
```

Look for `OK | 6 cameras`. Full playback requires [local recordings, models, and scene data](docs/experiments.md#inputs-for-the-full-experiment). Raw videos, trained scenes, and model weights stay outside the repository.

## Explore

- [Code map](docs/experiments.md#code-map) · [Calibration](src/hw4_approved_road.py) · [3DGS](src/.orbit-review/rigfit/fit.py) · [Vehicle tracking](src/hw4_live_vehicles.py) · [Viewer](src/tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/joint_fit.html)
- [Experiment guide](docs/experiments.md) · [Source files](src/) · [Publication checks](docs/experiments.md#sync-and-review-local-sources)

The demo uses [cfahlgren1’s drive recording](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min) and [RBLXSupercars’ Model 3](https://sketchfab.com/3d-models/2024-tesla-model-3-fd22be415215453693d67e33aa7812d0), both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Credits and adaptations](docs/experiments.md#sources-and-licensing).
