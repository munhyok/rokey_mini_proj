# 🤖 turtlebot4_tracking

> **고정 웹캠 · TurtleBot4 · Nav2 기반 RC카 자율 출동·탐색·추종·도킹 시스템**  
> **인식(Vision) · 판단(State Machine) · 회피(Nav2 Costmap) · 제어(Follow & Safety)** 4계층 폐루프 아키텍처 기반 ROS 2 Jazzy 프로젝트

<p align="center">
  <img src="./assets/demo_banner.gif" alt="turtlebot4_tracking demo banner" width="760">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ROS2-Jazzy-22314E?style=flat-square&logo=ros&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TurtleBot4-Create_3-005EB8?style=flat-square" />
  <img src="https://img.shields.io/badge/YOLO26-ByteTrack-FF6F00?style=flat-square" />
  <img src="https://img.shields.io/badge/Nav2-AMCL-2E7D32?style=flat-square" />
  <img src="https://img.shields.io/badge/CUDA-FP16-76B900?style=flat-square&logo=nvidia&logoColor=white" />
  <img src="https://img.shields.io/badge/License-Apache_2.0-D22128?style=flat-square" />
</p>

| 항목 | 내용 |
| :--- | :--- |
| **하드웨어** | TurtleBot4 (`Create 3` · `OAK-D` · `RPLIDAR`) · 고정 USB 웹캠 · RC카 · 낮은 `dummy` 장애물 |
| **소프트웨어** | ROS 2 Jazzy · Python 3.12 · Nav2 (`AMCL`) · Ultralytics `YOLO26n / YOLO26s` · `ByteTrack` · OpenCV |
| **인식 대상** | `rc_car` (추종 타겟) · `dummy` (LiDAR 빔 아래의 낮은 장애물) |
| **핵심 기능** | 웹캠 출현 감지 → 호모그래피 `map` 출동 → `dummy` 이중 인식 회피 → `0.60m` 추종 → 벡터 예측 복구 → 자동 도킹 |

### 📑 참고 문서 (Deliverables)

| 자료 | 설명 | 링크 |
| :--- | :--- | :--- |
| **아키텍처 및 데이터 흐름** | 노드 구조, 토픽/서비스 설계 및 상태 전이 상세 | [`PROJECT_ARCHITECTURE_AND_FLOW.md`](./PROJECT_ARCHITECTURE_AND_FLOW.md) |
| **터미널 실행 가이드** | Terminator 7분할 레이아웃 기준 단계별 실행 명령어 | [`TERMINAL_COMMANDS.md`](./TERMINAL_COMMANDS.md) |

---

## ✨ 1. 프로젝트 개요 및 핵심 결과

고정 USB 웹캠과 TurtleBot4(`OAK-D`, `Nav2`, `AMCL`, `Create 3`)를 연동하여 **RC카 출현 감지 → 호모그래피 기반 `map` 좌표 출동 → LiDAR 빔 아래 낮은 `dummy` 장애물 회피 → 즉시 접근·추종(`0.60m`) → 소실 시 이동 벡터 예측 복구 → 복귀 및 도킹**까지 전 과정을 자동화한 ROS 2 Jazzy 프로젝트입니다.

### 1-1. 핵심 성과 및 검증 결과

- **고정 웹캠 ↔ 로봇 3D 비전 연동**:
  - 7개 YOLO 모델(`60 epochs`) 비교 학습 결과 `yolo26s`가 **`mAP@50-95 = 0.9763` (1위)**, **`F1 = 0.9936`**, **`19.4 MB`**로 최고 효율 달성
  - 고정 웹캠에는 초경량 `webcam_yolo26n.pt` (`5.1 MB`)를 분리 배치해 동시 실행 시 GPU/CPU 부하 최소화
- **낮은 `dummy` 장애물 이중 인식 & 전용 레이어 회피**:
  - 웹캠(`/dummy/obstacles`)과 OAK-D(`/dummy/obstacles_amr`)가 2 Hz `PointCloud2`로 동시 발행 (`radius: 0.20m`)
  - `scan`과 분리된 전용 **`dummy_layer`**(`clearing: false`, `observation_persistence: 5.0s`)를 적용해 LiDAR가 낮은 더미 마킹을 지우는 문제 해결
- **실시간 추종 및 안전 제어**:
  - `NAV_TO_GOAL` 도중 OAK-D 3프레임 포착 시 정지 없이 즉시 `FOLLOW` 전환
  - 20 Hz Soft-Deadband P제어 + EMA 스무딩으로 `0.60m` 유지, 후진 금지(`linear.x ≥ 0`), `0.5s` 안전 정지 워치독 적용
- **단위 테스트**: `pytest` 2개 스위트 **`7 passed (0.58 s)`**

---

## 🎨 2. 시스템 아키텍처 및 플로우 차트

### 2-1. 4계층 시스템 설계
1. **Perception (`mini_pjt`)**: `webcam_vision_node`(고정 USB 웹캠 + 4점 호모그래피)와 `amr_vision_node`(OAK-D RGB+Depth 3D 역투영 + `ByteTrack`)가 타겟(`rc_car`)과 낮은 장애물(`dummy`)을 분리 인식합니다.
2. **Decision (`mission_manager_node`)**: 5프레임 출동 트리거, 3프레임 포착 확정, 탐색 실패 한도, 타임아웃 및 `/mission/stop` 서비스를 통합 관리합니다.
3. **Navigation & Control (`amr_controller_node` + `Nav2`)**: `TurtleBot4Navigator`로 언도킹·경로 이동·도킹을 수행하며, `FOLLOW` 상태에서는 20 Hz P제어로 직접 추종합니다.
4. **Safety & Recovery**: `0.5s` 미검출 즉시 정지 워치독, `3.0s` 경과 시 직전 이동 벡터 `(vel_x, vel_z)` 방향 우선 수색, 도킹 실패 시 안전 정지(`STOP`)를 보장합니다.

### 2-2. 알고리즘 플로우 차트 (Logic Flow)

```mermaid
flowchart TD
    INIT["초기화 (amr_controller_node)<br/>TurtleBot4Navigator.setInitialPose(0,0,NORTH)<br/>waitUntilNav2Active()"] --> WAIT

    WAIT["WAIT_WEBCAM<br/>webcam_vision_node (USB 웹캠 자동 감지, 10 FPS)<br/>rc_car 5프레임 연속 → 호모그래피 map 좌표 변환<br/>dummy → /dummy/obstacles (PointCloud2, 2Hz) 발행"] -->|"rc_car 5프레임 연속 (conf ≥ 0.70)"| UNDOCK

    UNDOCK["UNDOCK & BEEP<br/>/robot4/cmd_audio 비프음<br/>navigator.undock()"] -->|"UNDOCK_OK"| NAV
    UNDOCK -->|"UNDOCK_FAIL"| DOCK

    NAV["NAV_TO_GOAL<br/>웹캠 변환 map 좌표 0.30m 앞까지 이동<br/>(dummy_layer costmap 우회, navigator.startToPose)"] -->|"이동 중 OAK-D 3프레임 포착<br/>(정지 없이 즉시 FOLLOW 전환)"| FOLLOW
    NAV -->|"도착 후 미발견 (NAV_OK)"| SEARCH
    NAV -->|"NAV_FAIL"| DOCK

    SEARCH["SEARCH (못 찾은 경우만)<br/>OBSERVE(0.8s) ↔ 30° ROTATE × 12스텝<br/>amr_vision_node (CUDA FP16 + ByteTrack + /dummy/obstacles_amr)"] -->|"OAK-D rc_car 3프레임 연속"| FOLLOW
    SEARCH -->|"360° 탐색 3회 연속 실패"| DOCK

    FOLLOW["FOLLOW<br/>20Hz Soft-Deadband P제어 + EMA 스무딩<br/>0.60m 접근·대기, BBox 센터(±0.02m) 주시 (linear.x ≥ 0)"] -->|"0.5s 이상 검출 끊김 → 즉시 정지 (0,0)<br/>3.0s 경과 → 이동 벡터 방향 예측 수색"| SEARCH
    FOLLOW -->|"/mission/stop 또는 제한시간 만료"| DOCK

    DOCK["RETURN_AND_DOCK<br/>navigator.startToPose(0, 0)<br/>→ navigator.dock()"] -->|"DOCK_OK"| WAIT
    DOCK -->|"DOCK_FAIL"| STOP["STOP (안전 정지)"]
```

---

## ⚙️ 3. 파트별 핵심 구현 기술

### 3-1. 고정 웹캠 비전 & 4점 호모그래피 (`webcam_vision_node`)
- USB 웹캠 자동 선택(`auto`, `10 FPS`) 및 `rc_car` 5프레임 연속 검출(`conf ≥ 0.70`) 출동 트리거
- RViz `Publish Point` 자동 연동 4점 호모그래피(`cv2.findHomography`)로 웹캠 픽셀 → `map (x, y)` 변환(`/rc_car/webcam_point`)
- 선택적 ROI 지정(`set_webcam_roi.py`)으로 화면 외곽 오검출 차단, 구독자가 있을 때만 `/webcam/debug_image` 발행

### 3-2. 로봇 3D 비전 & 객체인식 모델 비교 (`amr_vision_node`)
- OAK-D `CompressedImage` RGB + `stereo/image_raw` Depth 동기화(`slop=0.1`, `queue_size=3`)
- BBox 중앙 40% Depth 중앙값 + 카메라 내부 행렬 `K` 기반 3D 역투영 (`CUDA FP16` + `ByteTrack`)
- 동일 데이터셋(`60 epochs`)으로 7개 YOLO 모델을 비교 학습한 결과입니다.

<p align="center">
  <img src="./assets/yolo_model_comparison.png" width="760" alt="7 YOLO Models Training Convergence">
</p>

<p align="center">
  <img src="./assets/yolo_multiview_comparison.png" width="760" alt="7 YOLO Models Multi-Dimensional Comparison">
</p>

| 순위 | 모델 | Best Ep | F1 | mAP@50-95 | 가중치 | 비고 |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **`yolo26s`** | **`45`** | **`0.9936`** | **`0.9763`** | **`19.4 MB`** | **채택 (`amr_yolo26s_best.pt`)** |
| 2 | `yolov8s` | `58` | `0.9900` | `0.9756` | `21.5 MB` | 근소한 차이로 2위 |
| 3 | `yolo26m` | `58` | `0.9927` | `0.9718` | `42.0 MB` | 용량 2배 이상, 과적합 경향 |
| 4 | `yolov9s` | `50` | `0.9903` | `0.9689` | `14.5 MB` | 초반 수렴 진동이 큰 편 |
| 5 | `yolo11s` | `59` | `0.9877` | `0.9642` | `18.3 MB` | Recall 우수, 정밀도 낮음 |
| 6 | `yolo26l` | `50` | `0.9936` | `0.9630` | `50.5 MB` | 모델 크기 대비 이득 없음 |
| 7 | `yolo11m` | `52` | `0.9890` | `0.9628` | `38.6 MB` | 학습 곡선 변동성 존재 |

**현재 모델 조합 선정 이유**
- **AMR OAK-D (`amr_yolo26s_best.pt`, `19.4 MB`)**: `mAP@50-95` **1위(`0.9763`)**, **최저 Validation Box Loss(`0.2280`)**, **`45 epoch` 최단 최고 성능 수렴** — `yolo26m`(`42.0 MB`)·`yolo26l`(`50.5 MB`) 대비 절반 이하 크기로 실시간 `CUDA FP16 + ByteTrack` 추종에 최적
- **고정 웹캠 (`webcam_yolo26n.pt`, `5.1 MB`)**: 초경량 모델 분리 적용으로 AMR 모델과 동시 실행 시 GPU/CPU 부하를 최소화하면서 `10 FPS` 상시 감시 유지

### 3-3. 낮은 장애물 이중 인식 & Nav2 회피 (`dummy_layer`)
- **이중 소스**: 웹캠(`/dummy/obstacles`, `map` 프레임) + OAK-D(`/dummy/obstacles_amr`, 카메라 광학 프레임) 2 Hz `PointCloud2` 발행 (`radius: 0.20m`)
- **레이어 분리**: `local_costmap`·`global_costmap` 모두 `scan` 레이어와 별도 **`dummy_layer`**(`ObstacleLayer`, `clearing: false`, `observation_persistence: 5.0s`)를 두어 LiDAR 빔 통과 시 마킹 삭제 방지
- **회피 튜닝**: `inflation_radius: 0.25`, `cost_scaling_factor: 4.0`, `BaseObstacle.scale: 0.20`, `global_costmap.update_frequency: 2.0Hz`

### 3-4. 상태 머신 & 추종 제어·안전
- `SingleThreadedExecutor` 분리 기반 `TurtleBot4Navigator` 제어 (`setInitialPose`, `undock`, `startToPose`, `cancelTask`, `dock`)
- `OBSERVE(0.8s) ↔ 30° ROTATE × 12스텝` 스텝 탐색으로 모션 블러 방지
- `20 Hz` Soft-Deadband P제어 + EMA 스무딩(`0.60m` 유지, `linear.x ≥ 0`), `0.5s` 안전 정지 워치독, 소실 시 이동 벡터 방향 우선 수색

### 3-5. 트러블슈팅 (Problem → Solution)

| 문제 상황 | 원인 | 해결 방법 |
| :--- | :--- | :--- |
| **낮은 `dummy` 장애물을 회피하지 못하고 통과** | LiDAR 빔이 `dummy` 위를 통과하며 `scan` 레이어의 `clearing: true`가 2 Hz 마킹을 즉시 삭제 | `scan`과 분리된 전용 **`dummy_layer`**(`ObstacleLayer`, `clearing: false`, `observation_persistence: 5.0s`) 신설 |
| **더미 앞에서 딜레이 후 살짝 스침** | DWB `BaseObstacle.scale: 0.02`가 경로 추종(`32.0`) 대비 지나치게 낮고 전역 갱신(`1 Hz`)이 느림 | `BaseObstacle.scale: 0.20`, `global_costmap.update_frequency: 2.0 Hz`, `dummy` 링 `radius: 0.20m` 조정 |
| **Wi-Fi 환경 영상 지연 및 패킷 유실** | 원본 RGB 대역폭 과다 + `RELIABLE` 재전송 지연 + 디버그 이미지 상시 발행 | `CompressedImage` + `BEST_EFFORT` + `KEEP_LAST(1)` 적용, `/webcam/debug_image`는 구독자 있을 때만 발행 |
| **회전 탐색 중 모션 블러로 인식률 저하** | 연속 회전 중 OAK-D 프레임 흐림 | 정지 관찰(`0.8s`) ↔ `30°` 회전 × 12스텝 탐색 구조로 전환 |

---

## 🛠️ 4. 개발 환경 및 사용 장비

### 4-1. 개발 환경 및 의존성
- **OS / Middleware**: Ubuntu 24.04 · ROS 2 Jazzy
- **Python / AI**: Python 3.12 (`~/venvs/rokey_venv`) · PyTorch (CUDA FP16) · Ultralytics (`YOLO26`) · OpenCV
- **Navigation / Simulation**: `turtlebot4_ws` (`turtlebot4_navigation`, `turtlebot4_viz`) · Nav2 (`AMCL`, `DWB`, `NavFn`)

### 4-2. 사용 장비
- **모바일 로봇**: TurtleBot4 (`Create 3` 베이스 · `OAK-D` 스테레오 카메라 · `RPLIDAR`)
- **외부 센서**: 고정 USB 웹캠 (상단 전체 영역 모니터링)
- **환경 구성**: RC카 (`rc_car` 추종 타겟) · 낮은 장애물 (`dummy`)

---

## ▶️ 5. 빌드 및 실행 방법

### Step 1. 빌드 및 단위 테스트
```bash
cd <WORKSPACE_DIR>
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install && source install/setup.bash
pytest -v src/mini_pjt/test src/amr_mission/test/test_state_machine_and_control.py
```

### Step 2. Terminator 7분할 레이아웃 & 실행 순서

<p align="center">
  <img src="./assets/terminator_layout.png" width="760" alt="Terminator 7분할 레이아웃">
</p>

| 순서 | 터미널 | 역할 | 핵심 명령어 |
| :---: | :--- | :--- | :--- |
| **1** | `[6] Ping` | 로봇 연결 확인 | `ping -c 3 192.168.108.104` |
| **2** | `[5] SSH` | `/scan` 확인 (안 뜨면 서비스 재시작) | `ros2 topic hz /robot4/scan` |
| **3** | `[7] Extra` | 언도킹 (Undock) | `ros2 action send_goal /robot4/undock irobot_create_msgs/action/Undock "{}"` |
| **4** | `[2] Local` | 지도 & AMCL | `ros2 launch turtlebot4_navigation localization.launch.py namespace:=/robot4 map:=maps/map.yaml` |
| **5** | `[3] Rviz` | RViz 실행 & `2D Pose Estimate` | `ros2 launch turtlebot4_viz view_navigation.launch.py namespace:=/robot4` |
| **5-1** | `[1] TeleOps` | *(최초 1회)* 호모그래피 보정 / ROI 지정 | `calibrate_webcam_homography.py` *(선택: `set_webcam_roi.py`)* |
| **6** | `[4] Nav` | Nav2 실행 (`dummy_layer` costmap) | `ros2 launch turtlebot4_navigation nav2.launch.py namespace:=/robot4 params_file:=src/amr_mission/config/nav2_with_dummy.yaml` |
| **7** | `[7] Extra` | 미션 실행 | `ros2 launch amr_mission real_mission.launch.py robot_namespace:=/robot4 use_compressed:=true` |
| **8** | `[1] TeleOps` | 웹캠 인식 화면 확인 | `ros2 run rqt_image_view rqt_image_view /webcam/debug_image` |

> 전체 복붙용 명령어(`source` 환경 설정 및 전체 경로 포함)는 [`TERMINAL_COMMANDS.md`](./TERMINAL_COMMANDS.md)에서 확인하세요.

### Step 3. 카메라 확인 / 오프라인 데모 / 복귀·비상 조종
* **AMR(OAK-D) 카메라 확인**:
  ```bash
  ros2 run rqt_image_view rqt_image_view /robot4/oakd/rgb/image_raw --ros-args -p image_transport:=compressed
  # Depth / 수신 주기 확인
  ros2 run rqt_image_view rqt_image_view /robot4/oakd/stereo/image_raw
  ros2 topic hz /robot4/oakd/rgb/image_raw/compressed
  ```
* **오프라인 시뮬레이션 데모**: `ros2 launch amr_mission sim_demo.launch.py`
* **미션 중단 & 자동 복귀**: `ros2 service call /mission/stop std_srvs/srv/Trigger {}`
* **수동 도킹**: `ros2 action send_goal /robot4/dock irobot_create_msgs/action/Dock "{}"`
* **비상 수동 키보드 조종** (`[7]` 미션 종료 후): `ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p stamped:=true -r /cmd_vel:=/robot4/cmd_vel`

---

## 📂 6. 디렉토리 구조 및 참고 문서

### 6-1. 디렉토리 구조
```text
rokey_mini_proj/
├── assets/                          # README 배너 GIF, 모델 비교 차트, Terminator 레이아웃
├── maps/                            # SLAM 지도 (map.yaml, map.pgm)
├── src/
│   ├── mini_pjt/                    # 비전 인식 패키지 (웹캠 호모그래피, OAK-D 3D, YOLO 가중치)
│   │   ├── mini_pjt/
│   │   │   ├── webcam_vision_node.py
│   │   │   ├── amr_vision_node.py
│   │   │   ├── calibrate_webcam_homography.py
│   │   │   ├── set_webcam_roi.py
│   │   │   └── vision_utils.py
│   │   └── weights/                 # webcam_yolo26n.pt, amr_yolo26s_best.pt
│   └── amr_mission/            # 판단·제어·Nav2 설정·런치 패키지
│       ├── config/                  # mission_params.yaml, nav2_with_dummy.yaml
│       ├── launch/                  # real_mission.launch.py, sim_demo.launch.py
│       └── amr_mission/        # state_machine, follow_controller, manager, controller
├── PROJECT_ARCHITECTURE_AND_FLOW.md
├── TERMINAL_COMMANDS.md
└── README.md
```

### 6-2. 주요 인터페이스 요약

| 토픽 / 서비스 | 타입 | 발행 / 제공 | 설명 |
| :--- | :--- | :--- | :--- |
| `/webcam/detections` | `vision_msgs/Detection2DArray` | `webcam_vision_node` | 고정 웹캠 `rc_car` 2D 검출 결과 |
| `/rc_car/webcam_point` | `geometry_msgs/PointStamped` | `webcam_vision_node` | 호모그래피 변환된 `map` 좌표 |
| `/rc_car/detection_3d` | `vision_msgs/Detection3DArray` | `amr_vision_node` | OAK-D RGB+Depth 3D 역투영 타겟 좌표 |
| `/dummy/obstacles` | `sensor_msgs/PointCloud2` | `webcam_vision_node` | 웹캠 감지 `dummy` 장애물 (2 Hz) |
| `/dummy/obstacles_amr` | `sensor_msgs/PointCloud2` | `amr_vision_node` | OAK-D 감지 `dummy` 장애물 (2 Hz) |
| `/webcam/debug_image` | `sensor_msgs/Image` | `webcam_vision_node` | 디버그 시각화 이미지 (구독자 있을 때만 발행) |
| `/mission/state` | `std_msgs/String` | `mission_manager_node` | 현재 미션 상태 (`WAIT_WEBCAM` 등) |
| `/mission/stop` | `std_srvs/Trigger` | `mission_manager_node` | 미션 중단 및 자동 도킹 복귀 |
