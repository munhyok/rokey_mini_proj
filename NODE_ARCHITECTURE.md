# RC카 추적 AMR 시스템 노드 설계서

[FF_flowchart (1).html](./FF_flowchart%20(1).html) 순서도와 4명 분업(A/B/C/D) 원칙을 기준으로 확정한 **5개 핵심 노드** 및 토픽·액션·서비스 인터페이스 설계입니다.

---

## 1. 전체 노드 구성 (5개 핵심 노드 + 기존 스택)

| 노드 이름 | 담당 | 핵심 역할 |
| :--- | :---: | :--- |
| **`webcam_vision_node`** | **A** | 고정 웹캠 RGB에서 YOLO(`best.pt`)로 `rc_car` / `dummy` 탐지 → 2D BBox 발행 |
| **`amr_vision_node`** | **A + B(3D)** | 터틀봇 OAK-D RGB + Depth + `camera_info` 동기화 → YOLO 추론 및 Depth 기반 3D 좌표 계산 |
| **`map_webcam_sync_node`** | **B** | 웹캠 BBox 하단 중앙 픽셀을 호모그래피(H)로 `map` 좌표 변환 + 3D 타겟 TF(`odom`/`map`)·칼만 필터 위치/속도 추정 |
| **`mission_manager_node`** | **C** | 연속 프레임 판정(5프레임/3프레임), 상태 머신(`WAIT_WEBCAM` → `SEARCH` → `TRACK_AND_APPROACH` → `LOST_RECOVERY` → `DOCK`), 실패 횟수/타이머 관리 |
| **`amr_controller_node`** | **D** | Nav2(`NavigateToPose`, `Spin`), 도킹/언도킹(`Dock`, `Undock`), 근접 추적 속도 제어(`cmd_vel_nav` `TwistStamped`, 후진 금지) 통합 실행 |
| *(기존)* `AMCL` / `Nav2` / `Create3` | - | 지도 기반 자기 위치 추정(`/amcl_pose`, TF), 전역/지역 경로 주행, 도크 제어 |

---

## 2. 노드별 입출력 상세

### ① `webcam_vision_node` (담당 A)
- **입력**: 고정 웹캠 RGB (`sensor_msgs/Image` 또는 `CompressedImage`)
- **출력**:
  - `/webcam/detections` (`vision_msgs/Detection2DArray`): 웹캠 원본 해상도 픽셀 기준 BBox (`rc_car` / `dummy`). **미검출 프레임도 빈 배열로 발행** (소실/재시작 판단용)
  - `/webcam/debug_image` (`sensor_msgs/Image`, 선택): 디버그 확인용

### ② `amr_vision_node` (담당 A + B 일부)
- **입력**:
  - `/robot4/oakd/rgb/image_raw` (또는 `/compressed`)
  - `/robot4/oakd/stereo/image_raw` (Depth)
  - `/robot4/oakd/stereo/camera_info` (K행렬)
- **내부 처리**:
  - `ApproximateTimeSynchronizer` (`slop ≈ 0.03s`)로 RGB·Depth 촬영 시각 동기화
  - YOLO 추론 + 트래커로 `rc_car` 선택 (`dummy` 무시)
  - BBox 중앙 `30~50%` 패치의 Depth 중앙값 `Z` 추출 및 K행렬 역투영으로 카메라 기준 `(X, Y, Z)` 계산
- **출력**:
  - `/rc_car/detection_3d` (`vision_msgs/Detection3DArray`, `header.stamp = RGB 촬영 시각`)
  - `/rc_car/detection_2d` (`vision_msgs/Detection2DArray` — ROI 판단 및 `h / h_D` 체크용, 미검출 시 빈 배열 발행)

### ③ `map_webcam_sync_node` (담당 B)
- **입력**:
  - `/webcam/detections` (`vision_msgs/Detection2DArray`)
  - `/rc_car/detection_3d` (`vision_msgs/Detection3DArray`)
  - `/tf`, `/tf_static`, 사전 보정 호모그래피 행렬 `H`
- **내부 처리**:
  - 웹캠 BBox 하단 중앙 픽셀 `(u, v)` → `H` 변환으로 `map(x, y)` 계산 (맵 밖/장애물 위 좌표 폐기)
  - 로봇 3D 좌표를 촬영 시각 TF로 `odom`/`map` 변환 후 칼만 필터(등속 모델)로 위치·속도 추정
- **출력**:
  - `/rc_car/webcam_point` (`geometry_msgs/PointStamped`, `frame_id="map"`, Reliable, depth 1)
  - `/rc_car/target_state` (`nav_msgs/Odometry`, 추정 위치·속도)
  - `/rc_car/target_point` (`geometry_msgs/PointStamped`, `frame_id="map"`, 소실 복구용 마지막 유효 위치)

### ④ `mission_manager_node` (담당 C)
- **입력**:
  - `/webcam/detections`, `/rc_car/detection_2d` (연속 프레임 판정용)
  - `/rc_car/webcam_point`, `/rc_car/target_point`
  - `/robot4/dock_status` (`irobot_create_msgs/DockStatus`)
  - `/mission/nav_result` (`std_msgs/String`)
  - `/mission/stop`, `/mission/restart` (`std_srvs/srv/Trigger`)
- **내부 처리**:
  - 웹캠 `rc_car` 5프레임 연속 → 출동, 로봇 `rc_car` 3프레임 연속 → `SEARCH`/`Spin` 취소 후 `TRACK_AND_APPROACH` 전환
  - 탐색 실패 3회 이상 시 도킹 복귀, 임무 타이머 및 종료 요청 관리
- **출력**:
  - `/mission/state` (`std_msgs/String`: `WAIT_WEBCAM`, `UNDOCK`, `SEARCH`, `TRACK_AND_APPROACH`, `LOST_RECOVERY`, `DOCK`, `STOP`)
  - `/mission/goal` (`geometry_msgs/PoseStamped`, `frame_id="map"`)

### ⑤ `amr_controller_node` (담당 D)
- **입력**:
  - `/mission/state` (`std_msgs/String`)
  - `/mission/goal` (`geometry_msgs/PoseStamped`)
  - `/rc_car/target_state` (`nav_msgs/Odometry`)
  - `/rc_car/detection_2d` (`vision_msgs/Detection2DArray`)
  - `/robot4/dock_status` (`dock_visible`, `is_docked`)
- **출력 / 액션**:
  - `navigate_to_pose` (`nav2_msgs/action/NavigateToPose`), `spin` (`nav2_msgs/action/Spin`)
  - `/robot4/undock` (`irobot_create_msgs/action/Undock`), `/robot4/dock` (`irobot_create_msgs/action/Dock`)
  - `/mission/nav_result` (`std_msgs/String`: 성공 / 실패 / 취소 완료)
  - `/robot4/cmd_vel_nav` (`geometry_msgs/TwistStamped`, 10Hz 이상 — `velocity_smoother` → `collision_monitor` 경유)

---

## 3. 공통 규칙 및 안전 제약

1. **판단은 `mission_manager_node`만, 움직임은 `amr_controller_node`만**: 제어권 충돌을 막기 위해 `SEARCH`/`Spin` 취소 완료(`취소 완료`) 확인 후에만 `cmd_vel_nav`를 발행합니다.
2. **안전 정지 예외**: `/rc_car/target_state`가 `0.5s` 이상 끊기면 `amr_controller_node`는 지시를 기다리지 않고 즉시 속도 `(0, 0)`을 발행합니다.
3. **후진 금지**: 주행 중 `linear.x >= 0.0`을 유지합니다. (언도킹 액션만 예외)
4. **타임스탬프 보존**: 모든 노드에서 `header.stamp`는 처리 완료 시각이 아닌 **원본 영상 촬영 시각**을 그대로 전달합니다.
