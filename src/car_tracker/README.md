# car_tracker

YOLO(`best.pt`)로 `rc_car`를 탐지·추적하고, RGB 오차 및 OAK-D Depth를 이용해 TurtleBot4(`/robot4/cmd_vel`)를 추종 제어하는 ROS2 패키지입니다.

---

## 1. 패키지 구성

| 노드 이름 | 파일 | 역할 |
| :--- | :--- | :--- |
| `yolo_car_detector` | `car_tracker/yolo_car_detector.py` | 이미지 구독 → YOLO 추론 및 ID 추적 → `/car_tracker/target`, 디버그 이미지 발행 |
| `car_follower` | `car_tracker/car_follower.py` | `/car_tracker/target` (+ Depth) 구독 → P 제어 → `/robot4/cmd_vel` 발행 |

- 기본 모델: `car_tracker/best.pt` (`{0: 'rc_car', 1: 'dummy'}`)

---

## 2. 빌드 방법

```bash
cd /home/ubuntu/rokey_ws
colcon build --packages-select car_tracker
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/rokey_ws/install/setup.bash
```

---

## 3. 실행 방법

### 4분할 터미널 한 번에 실행하기 (`terminator`)

```bash
# PC 웹캠 단위 테스트 (4분할)
/home/ubuntu/rokey_ws/src/car_tracker/run_4split.sh webcam

# 실제 TurtleBot4 추적 실행 (4분할)
/home/ubuntu/rokey_ws/src/car_tracker/run_4split.sh robot
```

---

### A. PC 웹캠 단위 테스트 (실제 로봇 미구동 / BBox 크기 기반)

```bash
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/rokey_ws/install/setup.bash

# 터미널 1: 웹캠 퍼블리셔
ros2 run webcam_pubsub 2_0_a_image_publisher

# 터미널 2: YOLO 탐지 (Compressed 토픽 사용)
ros2 run car_tracker yolo_car_detector --ros-args \
  -p rgb_topic:=/webcam/image_raw/compressed

# 터미널 3: 디버그 영상 확인 (/car_tracker/debug_image/compressed 선택)
ros2 run image_viewer_saver image_viewer

# 터미널 4 (선택): cmd_vel 출력 확인
ros2 run car_tracker car_follower --ros-args -p use_depth:=false
ros2 topic echo /robot4/cmd_vel
```

### B. 실제 TurtleBot4 추적 실행 (OAK-D RGB + Depth 사용)

> **주의**: `teleop` 노드가 켜져 있으면 `/robot4/cmd_vel` 명령이 충돌하므로 **반드시 `teleop`을 종료**한 뒤 실행하세요. (도킹 상태라면 언도킹 필요)

```bash
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/rokey_ws/install/setup.bash

# 터미널 1: 터틀봇 OAK-D Compressed RGB로 RC카 탐지
ros2 run car_tracker yolo_car_detector --ros-args \
  -p rgb_topic:=/robot4/oakd/rgb/image_raw/compressed

# 터미널 2: OAK-D Depth 기반 거리 제어 + TwistStamped 발행
ros2 run car_tracker car_follower --ros-args \
  -p use_depth:=true
```

---

## 4. 주요 파라미터

### `yolo_car_detector`
- `rgb_topic` (기본: `/webcam/image_raw`): 입력 이미지 토픽 (`/compressed`로 끝나면 자동으로 `CompressedImage` 구독)
- `use_compressed` (기본: `false`): 강제로 `CompressedImage` 구독 여부
- `model_path` (기본: 패키지 내 `best.pt`): YOLO `.pt` 모델 경로
- `target_class` (기본: `rc_car`): 추적할 클래스 이름 (`all` 지정 시 전체 클래스)
- `conf_threshold` (기본: `0.4`): 탐지 신뢰도 임계값
- `disable_cudnn` (기본: `true`): cuDNN 버전 충돌 회피용 설정

### `car_follower`
- `depth_topic` (기본: `/robot4/oakd/stereo/image_raw`): Depth 이미지 토픽
- `cmd_vel_topic` (기본: `/robot4/cmd_vel`): 속도 제어 출력 토픽
- `use_depth` (기본: `false`): `true`면 Depth 거리 제어, `false`면 BBox 면적 비율 제어
- `use_twist_stamped` (기본: `true`): `true`면 `TwistStamped`, `false`면 `Twist` 발행
- `target_distance_m` (기본: `0.8`): 목표 유지 거리 (m)
- `max_lin` (기본: `0.25`), `max_ang` (기본: `0.8`): 최대 선속도 / 각속도 제한
- `lost_timeout_sec` (기본: `0.6`): 타겟 미검출 시 정지 타임아웃 (초)

---

## 5. 참고 (선택 사항)

- **ByteTrack ID 추적 활성화**: `lap` 패키지가 없으면 내장 IoU 폴백 트래커로 동작합니다. 공식 ByteTrack을 사용하려면 아래 명령으로 유저 경로에 `lap`을 설치하세요.
  ```bash
  /usr/bin/python3 -m pip install --user --break-system-packages "lap>=0.5.12"
  ```
