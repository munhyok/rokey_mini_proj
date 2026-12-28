# RC카 추적 AMR 시스템 아키텍처 (`rokey_ws`)

현재 워크스페이스(`/home/ubuntu/rokey_ws/src`)에 구현된 **실제 코드 기준**의 전체 노드 구조, 토픽/액션 인터페이스, FSM 상태 전이, 회피/추적 로직 및 실행 방법 정리 문서입니다.

---

## 1. 전체 시스템 구조 (TurtleBot4 · PC1 · PC2 분산 구성)

```mermaid
flowchart LR
    subgraph TB4["TurtleBot4 (robot4)"]
        OAKD["OAK-D Camera (RGB + Depth + CameraInfo)"]
        LIDAR["RPLIDAR (/robot4/scan)"]
        CREATE3["Create3 Base (dock_status, hazard_detection, cmd_vel)"]
    end

    subgraph PC1["PC1 (Localization · Nav2 · RViz)"]
        LOC["Localization (AMCL + map_server)"]
        NAV2["Nav2 (navigate_to_pose / navigate_through_poses)"]
        RVIZ["RViz2 (시각화 · 2D Pose Estimate)"]
    end

    subgraph PC2["PC2 (프로젝트 미션 · 비전 노드)"]
        WC["webcam_detector.py (고정 웹캠 + ROI)"]
        YOLO["yolo_car_detector (온보드 YOLO + Depth)"]
        MM["mission_manager_node (FSM · 회피 · 궤적 복구)"]
        CTRL["amr_controller_node (액션 서버 + 20Hz 추적)"]
    end

    LIDAR -->|"/robot4/scan"| LOC
    LIDAR -->|"/robot4/scan"| NAV2
    LIDAR -->|"/robot4/scan (전방 벽 정지)"| CTRL
    OAKD -->|"/robot4/oakd/rgb/image_raw/compressed, stereo/image_raw"| YOLO
    CREATE3 -->|"/robot4/dock_status, hazard_detection"| MM

    LOC -->|"/robot4/amcl_pose, /robot4/map"| MM
    LOC -->|"/tf (map -> odom)"| NAV2
    LOC -.-> RVIZ
    NAV2 -.-> RVIZ
    MM -->|"/mission/state, /mission/execute"| CTRL
    CTRL -->|"/robot4/navigate_to_pose, navigate_through_poses"| NAV2
    NAV2 -->|"/robot4/cmd_vel (Nav2 이동)"| CREATE3

    WC -->|"/webcam/car_detected, /rc_car/webcam_point"| MM
    YOLO -->|"/rc_car/detection, /rc_car/dummy_detection"| MM
    YOLO -->|"/rc_car/detection, /rc_car/dummy_detection"| CTRL
    YOLO -.->|"/dummy/obstacles_amr (선택)"| NAV2
    CTRL -->|"/robot4/cmd_vel (직접 추적 · avoid_dummy · spin)"| CREATE3
    CTRL -->|"/robot4/undock, /robot4/dock"| CREATE3
```

| 장비 | 실행 노드 | 담당 역할 |
| :--- | :--- | :--- |
| **TurtleBot4** | `oakd`, `rplidar`, `create3` | 센서 데이터(`RGB`, `Depth`, `LaserScan`, `hazard_detection`, `dock_status`) 발행 및 `cmd_vel`/도킹 구동 |
| **PC1** | `localization`, `nav2`, `rviz2` | 지도(`map`) 기반 위치 추정(`amcl_pose`, `TF`), 전역/지역 경로 계획(`Nav2`), 관제 모니터링(`RViz2`) |
| **PC2** | `webcam_detector.py`, `yolo_car_detector`, `mission_manager_node`, `amr_controller_node` | 웹캠/온보드 비전 탐지, 미션 FSM, 회피 및 실시간 RC카 추적 제어 |

---

## 2. 패키지 및 핵심 노드 구성

### 핵심 실행 노드 (4개)

| 노드 / 스크립트 | 패키지 / 경로 | 핵심 역할 |
| :--- | :--- | :--- |
| **`webcam_detector`** | `src/rokey_mini_proj-feature-webcam/webcam/webcam_detector.py` | 고정 웹캠에서 `webcam_yolo26n.pt`(`car`, `dummy`)로 RC카 탐지 → 디바운스 후 `/webcam/car_detected` 및 호모그래피(`homography.json`) 기반 `map` 좌표(`/rc_car/webcam_point`) 발행 |
| **`yolo_car_detector`** | `src/car_tracker/car_tracker/yolo_car_detector.py` | 터틀봇 OAK-D RGB + Stereo Depth(`Image` / `CompressedImage`)로 `best.pt`(`rc_car`, `dummy`) 추론, BBox 중심 5×5 패치 median Depth 추출, `/rc_car/detection`, `/rc_car/dummy_detection`, 디버그 영상, `/dummy/obstacles_amr`(`PointCloud2`) 발행 (`imgsz=640`, cuDNN 활성화, `enable_rosout=False`) |
| **`mission_manager_node`** | `src/mission_manager/mission_manager/mission_manager_node.py` | 전체 미션 FSM 제어, RC카 즉시 추적 전환, 이동 중 더미/범퍼 충돌 회피 트리거, RC카 이동 궤적(Breadcrumb) 기록 및 `LOST_RECOVERY` 복구, `SPIN_SEARCH` 방향 결정 (`RLock` 동기화, `enable_rosout=False`) |
| **`amr_controller_node`** | `src/amr_controller/amr_controller/amr_controller_node.py` | `/mission/execute` 액션 서버(`navigate`, `navigate_through`, `spin`, `avoid_dummy`, `undock`, `dock`) + `TRACK_AND_APPROACH` 20Hz `cmd_vel` 비주얼 서보잉 + 3단계(ㄷ자) 더미 회피 + 전방 라이다 벽 충돌 방지 (`enable_rosout=False`) |

### 보조 / 유틸리티 패키지

| 패키지 | 경로 | 용도 |
| :--- | :--- | :--- |
| **`car_tracker_msgs`** | `src/car_tracker_msgs/` | 커스텀 메시지·서비스·액션 인터페이스 정의 |
| **`image_viewer_saver`** | `src/image_viewer_saver/image_viewer_saver/image_viewer_node.py` | ROS 2 이미지/압축 이미지 토픽 실시간 뷰어 및 저장 GUI (`ros2 run image_viewer_saver image_viewer`) |
| **`turtlebot4_beep`** | `src/turtlebot4_beep/turtlebot4_beep/beep_node.py` | `/robot4/cmd_audio` 비프음 발행 테스트 노드 |
| **`depth_node`** | `src/depth_node/depth_node/` | OAK-D Stereo Depth 거리 확인 테스트 노드 (`depth_checker.py`, `depth_checker_mouse_click.py`) |
| **`webcam_pubsub`** | `src/webcam_pubsub/webcam_pubsub/` | 웹캠 기본 Pub/Sub 테스트 노드 |
| **`car_tracker_sim`** | `src/car_tracker_sim/` | Gazebo 시뮬레이션 런치 (`sim.launch.py`) |
| *(레거시)* `car_follower` | `src/car_tracker/car_tracker/car_follower.py` | 초기 단독 추종 노드 (현재는 `amr_controller_node`로 통합됨) |

---

## 3. 커스텀 인터페이스 (`car_tracker_msgs`)

| 종류 | 이름 | 주요 필드 |
| :--- | :--- | :--- |
| **Msg** | `CarDetection` | `detected`, `class_name`, `track_id`, `confidence`, `x1..y2`, `img_width`, `img_height`, `err_x`(-1~+1), `depth_m`, `position_cam` |
| **Msg** | `TargetState` | `valid`, `position_map`, `position_odom`, `velocity`, `distance_m`, `bearing_rad` |
| **Msg** | `MissionState` | `state`, `fail_count`, `elapsed_sec` |
| **Srv** | `MissionCommand` | 요청 `command` (`start` / `restart` / `stop` / `dock`) → 응답 `success`, `message` |
| **Action** | `ExecuteMission` | Goal: `task_type` (`navigate`, `navigate_through`, `spin`, `avoid_dummy`, `undock`, `dock`), `goal_pose`, `goal_poses[]`, `spin_angle_rad` → Result: `success`, `status` (`succeeded`/`failed`/`canceled`), `message` |

---

## 4. 미션 FSM 상태 전이 (`mission_manager_node`)

```mermaid
stateDiagram-v2
    [*] --> WAIT_WEBCAM
    WAIT_WEBCAM --> UNDOCK: 웹캠 감지 & 도킹 상태
    WAIT_WEBCAM --> SEARCH: 웹캠 감지 & 언도킹 상태
    UNDOCK --> SEARCH: 언도킹 성공
    UNDOCK --> WAIT_WEBCAM: 언도킹 실패

    SEARCH --> DETOUR_CANCEL: 더미 근접 또는 범퍼 BUMP
    DETOUR_CANCEL --> SEARCH: Nav2 취소 완료 → avoid_dummy 실행
    SEARCH --> SPIN_SEARCH: 목표 도착 (RC카 미발견)
    SEARCH --> TRACK_AND_APPROACH: AMR 카메라 RC카 2프레임 포착 (즉시 전환)

    TRACK_AND_APPROACH --> SEARCH: 3프레임 미만 단기 오탐 종료
    TRACK_AND_APPROACH --> LOST_RECOVERY: 3초(회피 중 5.5초) 유실 & rc_path 존재
    TRACK_AND_APPROACH --> SPIN_SEARCH: 유실 & rc_path 없음

    LOST_RECOVERY --> DETOUR_CANCEL: 더미 근접 또는 범퍼 BUMP
    LOST_RECOVERY --> TRACK_AND_APPROACH: RC카 재포착 (즉시 전환)
    LOST_RECOVERY --> SPIN_SEARCH: 브레드크럼 경로 소진

    SPIN_SEARCH --> TRACK_AND_APPROACH: RC카 재포착 (즉시 전환)
    SPIN_SEARCH --> SEARCH: 360° 스캔 실패 (fail_count < 3)
    SPIN_SEARCH --> DOCK_APPROACH: 실패 3회 누적 (fail_count >= 3)

    DOCK_APPROACH --> DOCK: 도크 앞 도착
    DOCK --> WAIT_WEBCAM: 도킹 완료
    DOCK_APPROACH --> STOP: 도킹 접근 실패
```

> **참고**: `SEARCH` / `LOST_RECOVERY` / `SPIN_SEARCH`에서 `rc_car`가 `detect_on_frames`(2프레임) 포착되면 `CANCEL_NAV` 대기 없이 **즉시 `TRACK_AND_APPROACH`로 전환**하고, 기존 Nav2/Spin 액션은 백그라운드에서 비동기 취소합니다.

---

## 5. 노드별 상세 동작 및 핵심 파라미터

### ① `webcam_detector.py`
- **모델**: `src/rokey_mini_proj-feature-webcam/models/webcam_yolo26n.pt` (`{0: 'car', 1: 'dummy'}`)
- **발행**: `/webcam/car_detected` (`Bool`, 5Hz, `on_frames=5` / `off_frames=15`), `/rc_car/webcam_point` (`PointStamped`, `map` 좌표), `/webcam/image/compressed`
- **ROI & 시작 제어**: `STANDBY` 대기 모드로 시작하며 창에서 `r`(사각형) / `p`(다각형) 키로 `calibration/roi.json` 지정, `o` 키(또는 `-p use_roi:=false`)로 ROI ON/OFF 토글, `s` 또는 `Space` 키로 탐지 시작(`ARMED`)
- **필터링**: `calibration/homography.json`으로 픽셀 → `map` 좌표 변환 후 `maps/map.yaml` 기준 빈 바닥(`map_margin=0.15m`) 외 좌표는 제외

### ② `yolo_car_detector`
- **모델**: `src/car_tracker/car_tracker/best.pt` (`{0: 'rc_car', 1: 'dummy'}`)
- **추론 설정**: `imgsz=640`, `disable_cudnn=False` (cuDNN 가속 활성화, `~/.bashrc`에서 pip cuDNN 우선 로드), `conf_threshold=0.40` (`rc_car`), `dummy_conf_threshold=0.20` (`dummy`)
- **입력**:
  - `rgb_topic` (`/robot4/oakd/rgb/image_raw/compressed` 등 Raw/Compressed 자동 판별)
  - `depth_topic` (`/robot4/oakd/stereo/image_raw` 또는 `/compressedDepth` 지원)
  - `camera_info_topic` (`/robot4/oakd/rgb/camera_info`)
- **출력**:
  - `/rc_car/detection` (`CarDetection`, `depth_m` 포함)
  - `/rc_car/dummy_detection` (`CarDetection`, `depth_m` 포함)
  - `/dummy/obstacles_amr` (`PointCloud2`, 2Hz, 반경 0.2m 링 — `nav2_with_dummy.yaml` 사용 시 코스트맵 연동용)
  - `/car_tracker/debug_image/compressed` (구독자 있을 때만 인코딩·발행)

### ③ `mission_manager_node`
- **파라미터 파일**: `src/mission_manager/config/mission_params.yaml`
  - `use_waypoint: true` (`-2.23, -0.45`), `use_fixed_goal: true` (`-1.15, -1.51`) — 실전 웹캠 좌표 주행 시 둘 다 `false`로 변경
  - `detect_on_frames: 2`, `lost_timeout_sec: 3.0`, `max_fail_count: 3`, `use_costmap_dummy_avoid: false`
- **더미 근접 판정 (OR 조건)**:
  - Depth 근접 (`0 < depth_m < 0.95m`) **OR**
  - BBox 높이 비율 (`box_h / img_height >= 0.14`) **OR**
  - 화면 하단 잘림 (`y2 / img_height >= 0.82`)
  - 위 조건 중 하나 충족 & 정면 ROI (`|err_x| < 0.45`) 시 `avoid_dummy` 실행 (`SEARCH`, `LOST_RECOVERY` 모두 적용)
- **범퍼 충돌 회피**:
  - `/robot4/hazard_detection` (`BEST_EFFORT`)에서 `HazardDetection.BUMP` 감지 시 충돌 방향(`left` → 우회전, `right`/`center` → 좌회전)으로 `avoid_dummy` 실행 (쿨다운 `2.5초`)
- **RC카 이동 궤적(Breadcrumb) 기록**:
  - `rc_car` 감지 시 `depth_m` + `err_x` + `amcl_pose`로 `map` 좌표를 계산해 `0.30m` 간격으로 `rc_path`(최대 25점)에 기록하고, 추적 유실 시 `LOST_RECOVERY`에서 `navigate_through`로 추격
- **네트워크 블로킹 방지**:
  - `enable_rosout=False`, `/mission/state` `BEST_EFFORT(depth=1)` QoS, 정적 `/robot4/map`만 구독

### ④ `amr_controller_node`
- **액션 서버 (`/mission/execute`)**:
  - `navigate` / `navigate_through`: Nav2 `navigate_to_pose` / `navigate_through_poses` 실행
  - `spin`: Nav2 `Spin` 대신 `cmd_vel`로 직접 **45°씩 천천히 회전(`0.45 rad/s`) → `0.35초` 정지 스캔** 8회(360°) 수행 (모션 블러 제거, RC카 발견 시 20ms 내 즉시 취소)
  - `avoid_dummy`: `cmd_vel`로 직접 **더미 반대쪽 제자리 회전(`0.65 rad/s`, 최소 `1.6초` ≈ 60°) → `0.20 m/s` `2.5초`(약 0.50m) 통과 전진** (전방 LiDAR 벽 `< 0.30m` 시 조기 정지)
  - `undock` / `dock`: Create3 언도킹/도킹 액션 실행
- **실시간 추적 (`TRACK_AND_APPROACH`, 20Hz `/robot4/cmd_vel`)**:
  - **안전 규칙**: 후진 금지 (`linear.x >= 0.0`), 0.5초 이상 타겟 신호 끊기면 즉시 정지 `(0, 0)`
  - **거리 유지**: `target_distance_m = 1.0m` (`dist_tolerance_m = 0.08m`), BBox 높이 `> 125px` 또는 면적 `>= 0.06` 시 전진 정지
  - **커브 추격**: `kp_ang = 1.2`, `max_ang = 1.0`, `kp_lin = 0.75`, `max_lin = 0.30`, EMA 필터(`err_x_alpha = 0.7`) + 슬루레이트 제한(`max_ang_step = 0.30`)으로 회전·전진 동시 제어
  - **추적 중 3단계(ㄷ자) 더미 회피**:
    1. 더미 반대쪽 제자리 회전 (`0.65 rad/s`, 최소 `1.5초` ≈ 56°)
    2. 통과 전진 (`0.20 m/s`, `2.0초` ≈ 0.40m, 전방 벽 감지 시 즉시 3단계 전환)
    3. 1단계에서 돌았던 만큼 **반대 방향으로 각도 복귀** (도중 RC카 재포착 시 즉시 추적 재개)
  - **전방 벽 충돌 방지**: `/robot4/scan` (`LaserScan`) + `tf2` 정면 각도 자동 보정으로 전방 ±30° 내 `< 0.30m` 벽 감지 시 전진만 차단(`lin_vel = 0.0`, 회전 추적 유지)

---

## 6. 실행 명령어

```bash
# 공통: 각 터미널에서 환경 로드
source ~/.bashrc
source /home/ubuntu/rokey_ws/install/setup.bash

# 1) AMR 컨트롤러
ros2 run amr_controller amr_controller_node

# 2) 미션 매니저
ros2 run mission_manager mission_manager_node --ros-args \
  --params-file /home/ubuntu/rokey_ws/src/mission_manager/config/mission_params.yaml

# 3) AMR 온보드 YOLO + Depth 감지기
ros2 run car_tracker yolo_car_detector --ros-args \
  -p rgb_topic:=/robot4/oakd/rgb/image_raw/compressed

# 4) 고정 웹캠 감지기 (webcam_yolo26n.pt 기본 모델 사용)
python3 /home/ubuntu/rokey_ws/src/rokey_mini_proj-feature-webcam/webcam/webcam_detector.py --ros-args \
  -p camera:=2

# (선택) 디버그 영상 뷰어
ros2 run image_viewer_saver image_viewer
```

> **참고**: Nav2 코스트맵 기반 더미 회피로 전환하려면 `nav2.launch.py`에 `params_file:=/home/ubuntu/rokey_ws/src/mission_manager/config/nav2_with_dummy.yaml`을 지정하고 `mission_params.yaml`에서 `use_costmap_dummy_avoid: true`로 변경하면 됩니다.
