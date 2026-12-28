# `turtlebot4_tracking` 전체 정리 및 플로우차트

`TW-94-git/rokey_mini_proj` 워크스페이스에 **`TurtleBot4Navigator`** 및 **OAK-D RGB+Depth 시간 동기화** 패턴, 그리고 **웹캠 호모그래피 좌표 변환 & 즉시 접근 흐름**을 반영한 전체 정리 문서입니다.

---

## 1. 시스템 구성 요약 (4개 핵심 노드)

| 패키지 | 노드 | 핵심 역할 | 주요 입력 | 주요 출력 |
| :--- | :--- | :--- | :--- | :--- |
| `mini_pjt` | **`webcam_vision_node`** | USB 웹캠 자동 선택(`auto`, `10 FPS`) 후 `rc_car`/`dummy` 탐지 (구독자 있을 때만 디버그 이미지 발행), 호모그래피 `H`로 `map (x, y)` 변환 | USB 웹캠 / ROS 이미지, `homography_matrix` | `/webcam/detections`, `/rc_car/webcam_point` (`PointStamped`, `map`), `/webcam/debug_image` (`RELIABLE`) |
| `mini_pjt` | **`amr_vision_node`** | OAK-D `CompressedImage` RGB + `stereo/image_raw` Depth 동기화(`slop=0.1`, `queue_size=3`) + `CUDA FP16(cuDNN)` YOLO 추론 + `K`행렬 역투영 | `/robot4/oakd/rgb/image_raw/compressed`, `/robot4/oakd/stereo/image_raw`, `/robot4/oakd/rgb/camera_info` | `/rc_car/detection_2d`, `/rc_car/detection_3d` (`Detection3DArray`) |
| `amr_mission` | **`mission_manager_node`** | 5프레임/3프레임 연속 판정, 웹캠 `map` 좌표 기반 목표 전송, `NAV_TO_GOAL → FOLLOW` 즉시 전환 또는 `SEARCH` 분기 | `/webcam/detections`, `/rc_car/webcam_point`, `/rc_car/detection_2d`, `/mission/action_result`, `/mission/stop` | `/mission/state` (`String`), `/mission/goal` (`PoseStamped`) |
| `amr_mission` | **`amr_controller_node`** | **`TurtleBot4Navigator`** 기반 초기위치·Nav2·도킹/언도킹 + 스텝 회전 탐색 + 근접 추종(`cmd_vel_nav`) 통합 제어 | `/mission/state`, `/mission/goal`, `/rc_car/detection_3d` | `/mission/action_result`, `/robot4/cmd_vel_nav` (`TwistStamped`), `/robot4/cmd_audio` |

---

## 2. 핵심 설계 반영 및 안전 제약

1. **`TurtleBot4Navigator` 기반 제어 (`amr_controller_node.py`)**
   - 시작 시 `getPoseStamped([0.0, 0.0], TurtleBot4Directions.NORTH)` → `setInitialPose()` → `waitUntilNav2Active()` 수행 (전용 `SingleThreadedExecutor` 분리로 executor 충돌 방지)
   - 언도킹(`undock()`), 웹캠 좌표 이동(`startToPose()`), 도킹(`dock()`), `FOLLOW` 조기 전환 시 `cancelTask()` 호출
2. **웹캠 호모그래피 & 즉시 접근 (`webcam_vision_node.py`, `state_machine.py`)**
   - `calibrate_webcam_homography.py` 4점 보정으로 웹캠 BBox 하단 중앙 픽셀을 `map (x, y)`로 변환
   - `NAV_TO_GOAL` 이동 중에도 OAK-D가 `rc_car`를 3프레임 연속 포착하면 360° 회전 없이 즉시 `FOLLOW`로 전환
3. **안전 제약**
   - **후진 금지**: `linear.x = max(0.0, ...)` 유지
   - **부드러운 주행 & 0.5s 안전 정지**: `NAV_TO_GOAL → FOLLOW` 전환 시 정지 없이 속도를 이어받아 주행하며, 연속 가속(Soft Deadband, `kp_linear=0.75`, `kp_angular=1.80`, `lateral_deadband=0.02m`) + 20Hz EMA 스무딩(`alpha=0.45`)으로 `0.60m`에서 BBox 센터를 정밀 주시 (`/rc_car/detection_3d`가 `0.5s` 이상 끊기면 즉시 정지)
   - **벡터 예측 소실 복구**: `FOLLOW` 중 타겟 소실 시 직전 이동 벡터 `(vel_x, vel_z)` 방향으로 먼저 회전 (`1.0m` 초과 원거리에서 멀어지며 사라졌을 때만 `1.0s` 예측 전진, 근거리 소실 시 제자리 회전) 후 360° 스텝 탐색 수행

---

## 3. 전체 미션 플로우차트

```mermaid
flowchart TD
    INIT["초기화 (amr_controller_node)<br/>TurtleBot4Navigator.setInitialPose(0,0,NORTH)<br/>waitUntilNav2Active()"] --> WAIT

    WAIT["WAIT_WEBCAM<br/>webcam_vision_node (USB 웹캠 자동 감지)<br/>rc_car/dummy 감시 (ROI 미설정 시 전체 화면)"] -->|"rc_car 5프레임 연속 (conf ≥ 0.70)<br/>호모그래피 H → /rc_car/webcam_point"| UNDOCK

    UNDOCK["UNDOCK & BEEP<br/>/robot4/cmd_audio 비프음<br/>navigator.undock()"] -->|"UNDOCK_OK"| NAV
    UNDOCK -->|"UNDOCK_FAIL"| DOCK

    NAV["NAV_TO_GOAL<br/>웹캠 변환 map 좌표 0.30m 앞까지 이동<br/>navigator.startToPose()"] -->|"이동 중 OAK-D 3프레임 포착<br/>(정지 없이 즉시 FOLLOW 전환)"| FOLLOW
    NAV -->|"도착 후 미발견 (NAV_OK)"| SEARCH
    NAV -->|"NAV_FAIL"| DOCK

    SEARCH["SEARCH (못 찾은 경우만)<br/>OBSERVE(0.8s) ↔ 30° ROTATE × 12스텝<br/>amr_vision_node (amr_yolo26s_best.pt)"] -->|"OAK-D rc_car 3프레임 연속"| FOLLOW
    SEARCH -->|"360° 탐색 3회 연속 실패"| DOCK

    FOLLOW["FOLLOW<br/>중앙 40% Depth Z + K행렬 역투영 (X, Z)<br/>0.6m 부드러운 접근·대기, 이동 시 추적 (linear.x ≥ 0)"] -->|"0.5s 이상 검출 끊김 → 즉시 정지 (0,0)<br/>3.0s 경과 → 이동 벡터 방향 예측 회전·전진(1s)"| SEARCH
    FOLLOW -->|"/mission/stop 또는 제한시간 만료"| DOCK

    DOCK["RETURN_AND_DOCK<br/>navigator.startToPose(0, 0)<br/>→ navigator.dock()"] -->|"DOCK_OK"| WAIT
    DOCK -->|"DOCK_FAIL"| STOP["STOP (안전 정지)"]
```

---

## 4. 실행 방법
자세한 터미널별 실행 순서는 [TERMINAL_COMMANDS.md](./TERMINAL_COMMANDS.md)를 참고하세요.
