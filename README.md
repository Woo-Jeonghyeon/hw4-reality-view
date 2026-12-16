# HW4 Reality View

개발자 [Woo-Jeonghyeon](https://github.com/Woo-Jeonghyeon)

Tesla Reality View에서 영감을 받아 차량 카메라 6대의 영상으로 자차 주변을 후방 상공 시점에서 재구성한 독립 연구 프로젝트입니다. Tesla와 제휴 관계는 없습니다.

전방과 측면에서 서로 다른 시각에 찍힌 차선을 같은 지면 좌표에 놓고, 3D Gaussian Splatting(3DGS)으로 재구성한 정적 배경과 추적한 차량의 움직임을 분리해 살펴봅니다.

**이 저장소만으로 실행할 수 있는 부분은 카메라 6대의 노면 좌표 변환과 일관성 검사입니다.** 원본 주행 영상, 차량 모델, 학습 가중치, 학습된 장면과 프레임별 데이터는 별도로 관리합니다. 전체 영상 재생과 새 장면 학습에는 아래 설명한 추가 입력이 필요합니다. 실제 차량 제어용으로 검증되지 않았습니다.

## CPU에서 확인하기

Python 3.11과 NumPy로 확인했습니다. 저장소 루트에서 PowerShell로 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B smoke.py
```

마지막 줄에 `OK | 6 cameras`가 나오면 입력 설정의 해시와 6대의 노면 좌표 왕복 변환, 오른쪽 리피터 보정의 단조성 검사를 통과한 것입니다. 왕복 오차는 수치 계산의 일관성만 나타냅니다. 물리적 장착 위치나 차선의 절대 오차는 실제 관측으로 평가해야 합니다.

## 기준 설정

- [노면 보정 설정](tesla_hw4/calibration/road_approved_20s.json)은 640×360 후방 상공뷰와 20초 재생 구간을 정의합니다. 30 Hz 재생 시각 600개를 원본 프레임 번호 372~1090에 대응시킵니다. 카메라 원본은 36 Hz 공통 카운터로 정렬합니다.
- [물리 카메라 설정](tesla_hw4/calibration/rig_20s_models.json)과 [기존 노면 좌표계](tesla_hw4/calibration/fixed_20s.json)는 원본 바이트를 유지합니다. 기존 파일에 있는 18 fps는 과거 비교용 영상의 설정입니다. 현재 재생 시각은 별도 설정과 프레임 대응표에서 읽습니다.
- [승인된 노면 변환](hw4_approved_road.py)은 전방과 후방을 유지하고 양쪽 필러와 리피터의 지면 위치를 보정합니다. 자차 표시는 왼쪽 42 cm입니다. 오른쪽 리피터는 가로 좌표 1.5 m 안쪽의 역투영 표본을 0.4867 m 이동하고 2.9 m까지 보정량을 줄입니다. 이 값은 같은 주행에서 구했습니다. 다른 노면 경사나 차량에서 다시 검증해야 합니다.

## 코드 지도

| 단계 | 주요 파일 | 역할 |
|---|---|---|
| 카메라와 궤적 | [캘리브레이션](calibrate_hw4_road.py), [COLMAP 리그](hw4_colmap_rig.py) | 좌표계 추정과 다중 시점 궤적 처리 |
| 정적 배경 | [장면 생성](hw4_final_calibration_gs.py), [공동 학습](.orbit-review/rigfit/fit.py) | 카메라별 관측을 가우시안에 반영 |
| 노면 | [전방과 리피터](tesla_hw4/road_pixel_check/surface_geometry_20s/code/near_repeater.py), [노면 가우시안](tesla_hw4/road_pixel_check/surface_geometry_20s/code/final_ground_splats.py) | 도색 위치 대조와 노면 좌표 갱신 |
| 차량 | [검출](hw4_traffic_masks.py), [순차 추적](hw4_live_vehicles.py) | 시간 순으로 들어온 영상의 차량 위치 추정 |
| GPU 표시 | [뷰어 템플릿](tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/joint_fit.html), [노면 셰이더](tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view/registered_surface.js) | WebGL 2로 장면과 사진 노면 합성 |

## 차량 탐지 비교

같은 장면에서 YOLO26n·s·m-seg의 상자, 마스크, 검출 점수를 대조합니다. 기존 뷰어의 **검토 → 차량 탐지 비교**에서 6개 카메라 중 하나를 고르면, 원본과 세 모델이 같은 시각에 표시됩니다. 검출 결과를 미리 계산해 둔 재생 모드입니다. 추적용 모델이나 3D 궤적을 교체하지 않습니다.

이 실험에는 6개 원본 동영상, 프레임 대응표, 승인된 30 fps 재생 시각, Windows용 ONNX Runtime DirectML 및 [동일한 형식의 YOLO26 ONNX 가중치](https://huggingface.co/unileon-robotics/YOLO26-ONNX/tree/e046fc5125ee6b579f1801f0b6df68a60b949c42)가 필요합니다. 모델은 640×480 입력과 후처리 전 출력 두 개를 사용합니다. n은 `tesla_hw4/models`, s와 m은 `.orbit-review/detection_audit`에 둡니다. 각 파일의 SHA-256을 비교해 모델 버전을 확인합니다. DirectML 실행 시 일반 CPU용 onnxruntime과 패키지 경로가 겹치지 않도록 별도 환경을 사용합니다. 이 노트북의 GPU 장치 번호는 1입니다.

```powershell
python -B hw4_detection_audit.py --prepare --models nsm --device 1
python -B hw4_detection_extra.py
python -B hw4_detection_video.py --viewer
python -B hw4_detection_video.py --models nsm
python -B hw4_detection_video.py --compare
```

첫 명령은 원본을 640×416으로 축소해 약 2.88 GB의 임시 배열을 만듭니다. 두 번째 명령은 30 fps 화면에서 생략된 원본 프레임을 검사합니다. 영상 출력에는 Windows 맑은 고딕과 프로젝트의 `.gs_runtime/imageio_ffmpeg/binaries`에 배치한 FFmpeg 실행 파일이 필요합니다. 뷰어로 내보내는 `detector_inputs.mp4`와 `detection_boxes.js`는 로컬 실험 자료입니다.

추가 검증은 실험 자료가 있을 때만 실행합니다. `hw4_detection_score.py`는 카메라별 수동 표본 `sample_boxes.json`을 읽습니다. `hw4_detection_motion_check.py`는 기존 추적 파일과 센서 기록, 그리고 `hw4_detection_audit.py --models n --confidence 0.10`의 별도 출력을 사용합니다. 검출 상자 수는 고유 차량 수와 다릅니다.

## 후방 26m과 차체 고정

후방은 YOLO26m-seg, 나머지 5개 카메라는 26n-seg로 검출합니다. 초기에 여러 번 본 분류와 차량 윤곽에 따라 3D 차체를 정합니다. 추적 구간이 유지되는 동안 형태와 치수는 고정하며, 실제 물리 치수는 차종별 대표값으로 근사합니다. 차량의 상태는 자차 움직임을 보정한 위치 변화로 판정합니다. 정지는 주차 여부를 뜻하지 않습니다.

저장된 검출과 차량 센서 기록, 기존 추적 결과, 6개 원본 영상과 장면 데이터가 있는 로컬 작업 폴더에서 아래 순서로 재생 자료를 만듭니다. 이 단계는 전체 장면을 미리 준비한 재생 실험입니다. 차량 필터는 시간 순서대로 갱신됩니다. 실시간 6카메라 처리 속도를 측정하지 않습니다.

```powershell
python -B hw4_hybrid_observations.py
python -B evaluate_hw4_stability.py --rebuild --tag stable --publish
python -B compare_hw4_vehicle_replays.py
python -B -m unittest -q test_hw4_stable_vehicles
```

`--publish`는 로컬 뷰어의 `stable_vehicle_data.js`만 교체합니다. 재생 파일은 저장소에 포함하지 않습니다. 검증용 중간 파일은 로컬에서 직접 생성한 경우에만 사용합니다. `차량 추적 검토`에서 시점을 선택하면 이전 자차 동역학과 변경 후 화면을 나란히 볼 수 있습니다. 새 ID는 다시 계산되므로 비교할 때 카메라와 시각, 검출 상자를 사용합니다. 위치 2차 차분과 검출 상자 재투영 차이를 함께 확인해야 합니다.

### 차량 사진과 궤적

**단순 3D 차체**를 끄면 현재 차량에 연결된 관측 사진을 사용합니다. **18.63초 · 탑차 사진 확인**을 누르면 선택한 추정 방식을 유지한 채 전방 원본과 가상 카메라를 볼 수 있습니다. 바퀴·차체 기본 재질과 접지 그림자는 두 표현에서 유지됩니다. 카메라가 보지 못한 면에는 사진이 입혀지지 않습니다.

두 추적에서 차량 번호가 달라질 수 있으므로 저장 공간을 공유하는 사진은 같은 시각, 같은 크기, 같은 픽셀인지 검사합니다. 차체 위치와 크기는 새 추적 결과를 사용합니다. 짧은 예측 동안은 같은 추적 구간의 직전 사진만 유지합니다. 이전 스키마로 만든 자료라면 위 명령으로 로컬 뷰어 자료를 다시 생성합니다. 원본 픽셀과 차량 재생 자료는 저장소에 포함하지 않습니다.

### 근거리 위치와 방향 검증

기존 차체 고정 데이터와 같은 시각, 차량 ID, 크기를 사용합니다. 원본 크기 640×416의 카메라 좌표에서 광각 가장자리의 검출 상자와 두 축의 바퀴 접지점을 맞춥니다. 카메라 보정, 차량별 체형과 노면 렌더링은 그대로 유지합니다.

```powershell
python -B -m unittest -q test_hw4_near_vehicles
python -B evaluate_hw4_near.py --rebuild --tag nearRelease --publish
```

재생 실험에는 이전 단계의 혼합 검출 파일, 추적 데이터, 카메라별 동기화 영상과 기준 뷰어 자료가 필요합니다. 같은 입력으로 생성한 기존 차체 고정 기록과 대조한 뒤 `near_vehicle_data.js`에 반영합니다. 뷰어에서 **근거리 보정 전과 비교**를 선택하면 두 화면을 같은 시점에서 봅니다. 위치 오차는 검출 상자 하단 중앙과 3D 박스 재투영 위치 사이의 픽셀 거리입니다. 6프레임 뒤 예측은 노출 시각 차이를 사용합니다. 이 값만으로 실차의 절대 거리 정확도를 알 수 없습니다.

기본 순차 추정은 차량 관측을 시간 순으로 처리합니다. **오프라인 앞뒤 판별**은 별도의 검토용 기능으로, 한 차량의 여러 프레임에서 같은 끝에 빨간 후미등 후보가 반복되는지 확인합니다. 앞뒤가 반대라고 판정되면 해당 궤적의 방향을 일괄 반전합니다. ID 표시를 켜면 화살표로 앞머리 방향을 확인할 수 있습니다. 실제 주행 제어를 위한 판정으로 검증하지 않았습니다.

## 차량 궤적 비교

[운동 추정기](hw4_vehicle_motion.py)는 동일한 3D ID로 들어오는 차량 관측을 세계 좌표에서 처리합니다. 카메라 영상에서 잘린 박스의 변은 제외하고, 앞뒤 바퀴 윤곽을 구분할 수 있을 때 접지점도 사용합니다. 원본의 촬영 시각과 뷰어의 표시 시각을 구별합니다.

- [자차 동역학](hw4_ego_dynamics.py)은 카메라와 동기화한 36 Hz 속도, 핸들 각도, 진행 방향 변화, 종·횡가속도를 이용합니다. 조향에 따른 회전량은 구간 시작 전에 관측한 최대 10초의 센서 이력으로 추정합니다. 이력이 부족하면 기본 계수를 사용합니다. 축과 부호는 이 기록의 좌표계를 따릅니다.
- 차량 위치와 속도는 센서 기준 좌표에서 추정합니다. 관측과 속도 예측이 크게 갈릴 때는 위치 차이 중 최대 15 cm를 다음 시점으로 넘깁니다. 다른 카메라로 전환할 때 위치와 색이 모두 충돌하면 해당 차량의 운동 이력을 분리합니다. 영상에서 받은 원래 ID는 유지합니다.
- **차량 전후 비교**에서 차량을 선택하면 기존 순차 추정과 동역학 결과를 같은 시점에 표시합니다. 아래쪽 예측 검사는 6프레임 전 상태로 계산한 상자 하단 중앙과 현재 검출의 차이를 640×416 좌표의 픽셀로 보여줍니다. 현재 검출은 이 예측의 입력에 쓰지 않습니다. 이는 절대 위치 오차를 측정하는 검사가 아닙니다.
- 순차 추정은 해당 시점까지 확인된 위치와 속도, 시각별 자차 자세를 사용합니다. 짧은 공백을 예측한 차량은 별도로 표시하거나 숨길 수 있습니다.
- 전체 구간 추정은 같은 ID의 이후 관측까지 사용해 고정 구간 평활화를 수행합니다. 두 결과의 차이에 검출과 캘리브레이션이 공유하는 오차는 드러나지 않을 수 있습니다.
- 카메라 자세와 배경은 미리 계산한 자료입니다. 순차 차량 추정만으로 처음 주행하는 도로의 전체 실시간 재구성이 검증되지는 않습니다.

`python -m unittest test_hw4_vehicle_motion test_hw4_ego_dynamics`으로 영상 없이 시간 순서, 간격이 다른 관측, 공백과 ID 중복, 차체 크기 및 각도 처리를 확인할 수 있습니다. 로컬 입력이 모두 준비된 환경에서는 [내보내기](export_hw4_motion.py)에 동기화된 검출 마스크 캐시를 전달하거나 `python hw4_live_vehicles.py --dynamics`로 프레임별 추정을 실행합니다. 이전 순차 추정은 `--motion`으로 실행합니다. 동역학 모드에는 `tesla_hw4/data/telemetry.parquet`과 DuckDB도 필요합니다. 내보내기 시 `--telemetry`로 별도 경로를 지정할 수 있습니다. 마스크 캐시는 gzip JSONL 형식이며 첫 행은 검출기 정보, 이후 각 행은 원본 프레임 번호와 카메라별 관측입니다. 대용량 데이터와 실행용 뷰어 리소스는 저장소에서 제외합니다.

## 전체 주행 실험에 필요한 항목

실험 코드는 기존 디렉터리 구조를 사용합니다. 아래 항목은 로컬에서 별도로 준비해야 합니다.

| 경로 | 필요한 내용 |
|---|---|
| `tesla_hw4/videos/clip_00/` | front, back, left_pillar, right_pillar, left_repeater, right_repeater의 MP4 파일 |
| `tesla_hw4/data/` | camera_frames.parquet와 telemetry.parquet |
| `tesla_hw4/models/` | 검출·분할·깊이 모델과 별도 사용 권한이 있는 차량 메시 |
| `tesla_hw4/vehicle_tracks20_contact/` | 동기화된 추적 결과와 traffic_masks.json |
| `tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/` | trajectory.csv, sky_scene, gpu_road_view의 학습된 장면과 재생 자료 |
| `.orbit-review/road_surface_20s/` | 도색 대응점, 카메라별 관측 캐시와 검증 자료 |

`requirements-research.txt`에 주요 연구용 Python 의존성을 따로 기록했습니다. GPU 학습 코드는 Windows 환경의 CUDA 드라이버와 NVRTC 라이브러리를 사용합니다. 일부 도구는 맑은 고딕 글꼴이나 Chrome과 Node.js도 필요합니다. 전체 실험의 의존성과 실행 순서는 별도 환경에서 추가 확인이 필요합니다.

뷰어는 소스 검토용 템플릿입니다. 공개용 복사본에서 영상으로부터 생성한 `laneSupport`, `transitionLanes`, `pillarOverlay`를 비웠습니다. 재생에는 해당 자료와 `fixed_calibration/playback_30.js`, `fixed_calibration/joint_fit/scene.js`, 사진 타일, 웹용 메시, 궤적과 마스크 패키지를 다시 생성해야 합니다. 이 저장소에는 완성된 장면을 담지 않습니다.

## 공동 3DGS 배경 재최적화

[학습 코드](.orbit-review/joint_upgrade/optimize.py)는 기존 장면의 지상 배경 가우시안 886,592개를 같은 개수로 재배치합니다. 카메라의 실제 촬영 시각에 대응하는 `sourcePoses`를 사용하고 재생에는 30 Hz 궤적을 유지합니다. [여러 시점에서 관측한 가는 구조물](.orbit-review/joint_upgrade/geometry/general.py)과 [기존 렌더 오차가 큰 곳](.orbit-review/joint_upgrade/seed_residual.py)에서 새 표본을 구합니다. 가려짐과 화면에 투영되는 면적을 가중치에 반영합니다. 가우시안 중심, 두 축, 색과 불투명도를 갱신한 뒤 원본 색 오차를 한 번 더 최적화합니다. 뷰어에서 나무를 따로 그리지 않습니다.

아래는 이 장면에서 선택한 실험의 순서입니다. 전체 주행에서 얻은 COLMAP 자세와 세그멘테이션을 공유하는 오프라인 실험입니다. 같은 주행의 원본 240장으로 측정한 정적 배경의 평균 RGB 절대 오차는 19.05에서 16.95로 줄었습니다. 이 사진은 배경 색 최적화에 쓰지 않았습니다. 재생률과 처음 가는 길의 성능은 이 지표에서 알 수 없습니다.

추가 입력으로 이전 공동 학습 결과 `.orbit-review/rigfit/clean07.npy`, 분할표 `split.json`, `.orbit-review/pano-road-seq.json`, `.orbit-review/raw-camera-classes`, 차량 마스크, `playback_30.js`와 고정된 `joint_fit/scene.js` 및 `final_ground.json`이 필요합니다. [CUDA 로더](.orbit-review/rigfit/gpu.py)는 Windows의 NVIDIA 드라이버와 로컬 NVRTC 런타임을 사용합니다. 현재 실험에서 이 자료와 학습 결과는 공개 소스 목록에서 제외합니다. 저장소 루트에서 실행하고 파일 검증이 동작하도록 Python의 기본 모드를 사용합니다.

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

[내보내기 도구](.orbit-review/joint_upgrade/view/export_joint.py)는 배경만 담은 `joint_refined.js`를 저장합니다. 뷰어의 **공동 3DGS 개선본** 체크박스를 끄면 같은 시점에서 기존 배경을 볼 수 있습니다. 두 상태에서 노면과 차량 궤적은 같습니다. 선택한 체크포인트가 바뀌면 저장해 둔 검증 결과와 혼동하지 않도록 별도 실험 폴더를 사용합니다.

## 지면과 지상 구조물의 경계 공동 최적화

뷰어의 첫 번째 모델은 초기 공동 학습본, 두 번째는 지상 개선본, 세 번째는 경계까지 다시 최적화한 결과입니다. 세 번째 모델에서 지면과 지상 가우시안의 개수는 그대로 유지합니다. 사진 노면의 단계, 카메라, 모델을 독립적으로 선택할 수 있습니다.

[경계 실험](.orbit-review/joint_upgrade/edges/)은 위의 두 번째 모델과 고정 캘리브레이션의 지면을 합친 시점에서 출발합니다. 앞 단계의 원본 사진, 카메라별 마스크, 자세, 학습용 캐시 및 `joint_refined.js`, `final_ground.js`, `final_ground.json`, `scene.js`가 준비된 Windows CUDA 환경이 필요합니다. 배포 목록에 이 자료와 가중치는 포함하지 않습니다. 기존 캐시를 재사용하는 단계가 있으므로 새 입력은 별도 실험 폴더에 보관하세요.

한 카메라의 세 시각을 이용해 삼각측량하고 여러 시점에서 지면의 높이 후보를 비교합니다. 이어서 접평면과 가우시안 중심, 색, 불투명도를 두 층의 경계에서 함께 최적화합니다. 카메라에 보이는 도색을 보호하고, 근거가 적은 수직 구조물은 기존 모델에서 크게 이탈하지 않게 제한합니다. 아래는 이 주행에서 선택한 실험 순서입니다. 사진 노면은 그 뒤 기존 뷰어에서 합성합니다.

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

보류한 사진으로 평가하기 전에 선택한 모델의 해시를 기록합니다. 여기서는 가는 구조물을 보존한 `lockedpose`를 골랐습니다.

```powershell
python -B -c "from pathlib import Path; import hashlib,json; p=Path('$e/lockedpose.npy'); (p.parent/'locked.json').write_text(json.dumps(dict(tag=p.stem,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),ref='base')))"
python -B "$e/validation.py" lockedpose
python -B "$e/export.py" lockedpose
```

검증 후 `edges/lockedpose/joint_boundary.js`를 해당 기준 장면의 `fixed_calibration/joint_fit/` 아래에 놓습니다. 뷰어는 압축한 차이만 읽고 원래 장면과 복원한 버퍼의 해시를 확인합니다. 모델 3의 지면 쪽 경계 RGB 절대 오차는 보류한 240장에서 29.59에서 15.97로 줄었습니다. 삼각측량과 비교한 잔디 깊이의 중앙 오차는 4.04m에서 4.19m로 커졌습니다. 이 수치는 같은 20초를 사용한 오프라인 실험에 한정됩니다.

### 원거리 잔디 완화 실험

모델 3에서 **원거리 잔디 완화 · 실험**을 켜면 새로 배치한 도로 주변 표본 144,988개에 한해 자차와의 수평거리 12~16m에서 불투명도를 부드럽게 줄입니다. 16m 이상에서는 이 표본의 기여가 0이 됩니다. 기존 가우시안과 사진 노면은 유지합니다. 이 선택은 기본적으로 꺼져 있습니다.

```powershell
python -B "$e/export_verge.py"
python -B "$e/range_test.py"
python -B "$e/range_gate.py"
python -B "$e/range_confirm.py"
python -B "$e/ray_switch.py"
```

첫 명령은 모델 3의 해시와 연결된 `verge_alloc.js`를 같은 뷰어 폴더에 기록합니다. 나머지는 학습과 별도로 보관한 지면점과 카메라 사진으로 기여도와 깊이를 확인하는 실험입니다. 깊이는 광축 방향으로 평가하며, 뷰어에서 계산하는 수평거리와 다릅니다. 별도로 두 장면을 렌더해 지면 투영 거리 12~20m에서 전환한 경우도 평가합니다. 이쪽은 빈 곳이 늘어 기본 화면에는 사용하지 않습니다.

## 노면 장면을 갱신하는 경우

[새 장면 학습](hw4_final_calibration_gs.py)의 `train --step 4`는 640×360 설정을 사용해 별도 폴더에 저장합니다. [기존 장면 재투영](render_hw4_fixed_scene.py)과 [노면 가우시안 갱신](tesla_hw4/road_pixel_check/surface_geometry_20s/code/final_ground_splats.py)은 이미 학습한 장면을 입력으로 받습니다. 기준 자료를 보존하려면 작업용 사본에서 실행하세요.

`final_ground_splats.py`는 `tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/` 기준으로 아래 파일을 읽습니다.

- `trajectory.csv`와 `sky_scene/generation.json`
- `gpu_road_view/fixed_calibration/` 아래의 `calibration_run.json`, `full_scene_no_sky.js`, `joint_fit/scene.js`
- 이전 학습 당시의 `../hw4_final_calibration_20s_640_4px/calibration.json`

궤적과 캘리브레이션 해시, 기존 두 장면의 노면 표본이 일치하는지 확인한 후 `joint_fit/final_ground.js`에 변경분을 저장합니다. 이전 내보내기 도구 `hw4_gpu_road_export.py`의 `install_viewer()`가 참조하는 구형 HTML 두 개는 보관 대상에서 제외했습니다. 현재 뷰어용 노면 변경분을 만들 때 이 함수는 필요하지 않습니다.

## 사진 노면 합성

새 노면 캘리는 원본 픽셀을 4cm 간격의 지도에 기록할 때 적용합니다. 6개 카메라를 40개 시점에서 처리하고, 전방 사진의 관측 각도와 거리가 양호한 지점을 고정합니다. 다른 카메라의 사진은 빈 곳을 채우거나 도색 경계가 일치할 때 반영합니다. 겹친 아스팔트의 노출을 맞추고 지도 사이를 부드럽게 전환합니다.

같은 설정으로 전방 도색과 근거리 및 오른쪽 차선 사진도 다시 생성합니다. 기존 높이 추정값과 물리 카메라로 추정한 연석 및 잔디 위치는 유지합니다. 6카메라 원본을 평면으로 펼쳐 비교하는 화면은 별도로 제공합니다.

## 로컬 뷰어 검증

위 실험 자료와 6카메라 원본 투영 패키지가 있는 작업 폴더에서 실행합니다. 브라우저 검증에는 Windows의 Chrome과 Node.js 22 이상이 필요합니다.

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

`--measure`는 600개 시점에서 일정 간격으로 고른 60개의 노면 사진을 이용해 카메라별 색 차이를 구하고 `road_balance.js`를 생성합니다. 배경은 유지하고 기존 노면 표본 598,836개의 위치와 접평면 방향을 갱신합니다. 새 장면에서는 표본 수와 테스트 조건을 다시 확인해야 합니다. 두 사진 노면을 비교할 때는 두 화면에서 같은 보정 후 가우시안을 사용합니다. 화면 검증은 공간 오차의 실측이나 실시간 처리 성능을 보증하지 않습니다.

## 출처와 권리

- 주행 실험에는 [cfahlgren1의 Tesla FSD Drive](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min)를 사용했습니다.
- 초기 카메라 기하 추정에는 [DashSplat이 공개한 HW4 캘리브레이션 표](https://github.com/R44VC0RP/dashsplat/blob/56c652ff96df4667009f3e7e2bb30985e1963c2f/pipeline/calib/REPORT.md)를 참고했습니다. 표의 수치는 차량과 장착 상태에 따라 달라질 수 있습니다.
- 차량 분할 실험은 [YOLO26 ONNX](https://huggingface.co/unileon-robotics/YOLO26-ONNX)를 참조합니다. 자차 시각화는 [RBLXSupercars의 2024 Tesla Model 3](https://sketchfab.com/3d-models/2024-tesla-model-3-fd22be415215453693d67e33aa7812d0) 및 [DashSplat의 모델 처리 내역](https://github.com/R44VC0RP/dashsplat/blob/main/THIRD_PARTY.md)을 참고했습니다.
- 각 외부 자료에는 해당 제공자의 사용 조건이 적용됩니다. 이 저장소 자체에 별도의 배포 라이선스를 지정하지 않았습니다.

## 로컬 소스 동기화와 검토

원본 작업 폴더 안에 이 저장소를 둔 경우에만 저장소 루트에서 `python -B tools/sync.py --from-project ..`를 실행합니다. [명시한 파일 목록](tools/sources.txt)에 있는 복사본은 원본 기준으로 갱신되므로 로컬 편집을 먼저 확인하세요. 기존 파일 중 목록에서 빠진 항목은 자동 삭제하지 않습니다. 이 명령은 원격 저장소에 연결하지 않습니다.

```powershell
python -B tools/sync.py
python -B smoke.py
git status --short
git add -- .
python -B tools/sync.py --index
git diff --cached --stat
git diff --cached --check
```

`.gitignore`는 허용 목록에 있는 경로만 추적 대상으로 둡니다. 새 파일을 추가할 때는 내용과 사용 권한을 검토하고 목록을 갱신하세요. 준비된 변경 전체를 직접 검토한 뒤에만 커밋과 원격 공개를 결정하세요.
