# RC카 추적 AMR (TurtleBot4 + 고정 웹캠)

고정 웹캠이 RC카를 찾으면 TurtleBot4가 도크에서 나와 다가가고, **60 cm 거리를 유지하며 따라갑니다.** 차를 놓치면 예상 위치로 가서 찾고, 3번 실패하면 도크로 돌아갑니다. 길에 있는 더미(상자)는 피해 갑니다.

이 문서는 새 PC에서 같은 시스템을 다시 만드는 순서입니다.

| 하려는 것 | 볼 곳 | 로봇·웹캠 |
|---|---|---|
| 코드가 같은 결과를 내는지 확인 | 1~3장 | 필요 없음 |
| 실제 로봇으로 실행 | 1~6장 | 필요 |
| 장소나 로봇이 다를 때 | 7장 | 필요 |

알고리즘과 변수 값의 근거는 [FF_algorithms_v2.html](FF_algorithms_v2.html), 노드별 토픽은 [NODE_ARCHITECTURE.md](NODE_ARCHITECTURE.md), 통합 패키지의 세부 설명은 [src/rc_car_system/README.md](src/rc_car_system/README.md)에 있습니다.

## 1. 기준 환경

아래 조합에서 확인했습니다(2026-12-27).

| 항목 | 값 |
|---|---|
| OS / ROS | Ubuntu 24.04 / ROS 2 Jazzy (`rmw_fastrtps_cpp`) |
| Python | 3.12.3 |
| GPU / 드라이버 | RTX 4070 Laptop / 580.196.07 |
| ultralytics / torch / torchvision | 8.4.253 / 2.16.0 / 0.29.2 |
| numpy / opencv-python / setuptools | 1.26.4 / 4.9.0.80 / 79.0.1 |
| Nav2 | 1.3.14 |
| 로봇 | TurtleBot4, 네임스페이스 `/robot4`, OAK-D |
| 웹캠 | USB 웹캠 (USB ID `32e6:d112`), 1280x720 MJPG 고정 |

모델 파일은 저장소에 들어 있습니다. 따로 받지 않습니다.

| 카메라 | 모델 | 입력 크기 | 파일 |
|---|---|---|---|
| 웹캠 | YOLO11n | 1280 | `src/rc_car_system/rc_car_system/webcam_11n.pt` |
| 로봇 | YOLO26s | 640 | `src/amr_vision/weights/amr_yolo26s_best.pt` |

## 2. 설치

### 2-1. ROS 패키지

ROS 2 Jazzy를 먼저 설치한 뒤 실행합니다.

```bash
sudo apt update
sudo apt install -y git python3-venv python3-rosdep v4l-utils \
  ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-nav2-mppi-controller \
  ros-jazzy-irobot-create-msgs ros-jazzy-vision-msgs ros-jazzy-cv-bridge \
  ros-jazzy-message-filters ros-jazzy-tf2-geometry-msgs ros-jazzy-rqt-image-view
```

### 2-2. Python 가상환경

ROS의 파이썬 패키지를 함께 써야 하므로 `--system-site-packages`가 필요합니다.

```bash
python3 -m venv --system-site-packages ~/venvs/rokey_venv
source ~/venvs/rokey_venv/bin/activate
pip install numpy==1.26.4 opencv-python==4.9.0.80 setuptools==79.0.1 \
  torch==2.16.0 torchvision==0.29.2 ultralytics==8.4.253 \
  colcon-common-extensions==0.3.0 pytest==9.2.0
```

### 2-3. TurtleBot4 패키지 (수정 필요)

`turtlebot4_navigation`은 원본에서 두 파일을 고쳐 씁니다. 원본 launch는 `config/nav2.yaml`의 `bond_timeout: 10.0`을 읽지 않아서, 네트워크가 느리면 Nav2가 켜지다 멈출 수 있습니다.

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/turtlebot4_ws/src && cd ~/turtlebot4_ws/src
git clone -b jazzy https://github.com/turtlebot/turtlebot4.git
git clone -b jazzy https://github.com/turtlebot/turtlebot4_desktop.git
git -C turtlebot4 checkout 7fd29fb
git -C turtlebot4_desktop checkout d831a5a

cd turtlebot4/turtlebot4_navigation/launch
cp /opt/ros/jazzy/share/nav2_bringup/launch/navigation_launch.py .
sed -i "0,/parameters=\[{'autostart'/s//parameters=[configured_params, {'autostart'/" navigation_launch.py
sed -i "s/get_package_share_directory('nav2_bringup')/get_package_share_directory('turtlebot4_navigation')/" nav2.launch.py
grep -c "configured_params, {'autostart'" navigation_launch.py   # 1 이 나와야 함

cd ~/turtlebot4_ws
sudo rosdep init 2>/dev/null; rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-up-to turtlebot4_navigation turtlebot4_viz
```

### 2-4. 이 저장소

**가상환경을 켠 상태에서 빌드해야 합니다.** 빌드할 때의 파이썬이 실행 파일에 기록되기 때문에, 켜지 않고 빌드하면 실행할 때 `ultralytics`를 찾지 못합니다.

```bash
git clone https://github.com/munhyok/rokey_mini_proj.git ~/rokey_mini_proj
cd ~/rokey_mini_proj
source ~/venvs/rokey_venv/bin/activate
source ~/turtlebot4_ws/install/setup.bash
colcon build --symlink-install --packages-up-to rc_car_system
source install/setup.bash
```

`4 packages finished`가 나와야 합니다. 나머지 패키지(`car_tracker`, `depth_node` 등)는 예전 실험용이라 필요 없습니다.

## 3. 로봇 없이 확인

**모델 파일이 같은지**

```bash
sha256sum -c <<'SUM'
8e7b438ebb70e8933df1de673574074ef1e9f1ce63855af91c52d38836d2d216  src/rc_car_system/rc_car_system/webcam_11n.pt
bf903eefa967361b76cdffaa26345670304e55e63b7977bcf50f78bbf8c235cd  src/amr_vision/weights/amr_yolo26s_best.pt
SUM
```

**시험이 같은 결과를 내는지** (1분 안팎. `ROS_DISCOVERY_SERVER`를 지워 실제 로봇과 통신하지 않게 합니다.)

```bash
(
  unset ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT
  export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=58
  python3 -m pytest -q src/rc_car_system/test
  python3 -m pytest -q src/mission_manager/test
  python3 -m pytest -q src/amr_vision/test
)
```

| 패키지 | 기대 결과 |
|---|---|
| `rc_car_system` | 30 passed |
| `mission_manager` | 11 passed |
| `amr_vision` | 16 passed, **1 failed** (알려진 실패) |

알려진 실패는 `test_amr_vision_node_sync_and_timestamp_preservation` 하나입니다. 통합 전 코드에서도 실패합니다. 다른 시험이 실패하면 환경이 다른 것입니다.

## 4. 로봇과 현장 준비

### 4-1. 네트워크

로봇의 Fast DDS 디스커버리 서버를 씁니다. `~/.bashrc`에 넣고 새 터미널을 엽니다. `<로봇 IP>`는 바꿔 적습니다.

```bash
source ~/venvs/rokey_venv/bin/activate
source ~/turtlebot4_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=122                              # 로봇과 같은 값
export ROS_DISCOVERY_SERVER=";;;;<로봇 IP>:11811;"    # 앞의 ; 4개 = 서버 번호 4 (robot4)
[ -t 0 ] && export ROS_SUPER_CLIENT=True || export ROS_SUPER_CLIENT=False
```

PC와 로봇의 시계 차이는 0.5초보다 작아야 합니다(NTP/chrony). 더 벌어지면 추적하지 못합니다.

### 4-2. 로봇 카메라 설정

초점거리와 인식 영역은 아래 설정에서 잰 값입니다. 다르면 거리와 좌표가 틀어집니다. `ros2 param get /robot4/oakd <이름>`으로 확인합니다.

| 이름 | 값 |
|---|---|
| `camera.i_pipeline_type` | `RGBD` |
| `rgb.i_resolution` | `1080P` |
| `rgb.i_width`, `rgb.i_height` | 704, 704 |
| `rgb.i_fps` | 10.0 |
| `stereo.i_width`, `stereo.i_height` | 704, 704 |
| `stereo.i_align_depth` | `True` |
| `stereo.i_depth_preset` | `HIGH_ACCURACY` |

### 4-3. 웹캠과 바닥 테이프

웹캠 좌표는 바닥 테이프 모서리 7점으로 지도와 맞춥니다. 지도(`maps/map.yaml`)와 테이프 위치가 그대로라면 웹캠 보정만 하면 됩니다.

```bash
v4l2-ctl --list-devices                                      # 웹캠 번호 확인. 아래의 2 를 이 번호로
ros2 run rc_car_system auto_calibrate --camera 2 --dry-run   # 확인만
ros2 run rc_car_system auto_calibrate --camera 2             # 저장
```

- 결과 사진 `~/.ros/rc_car_homography.jpg`에서 초록 십자가 테이프 바깥 모서리에 있어야 합니다.
- **보정값은 저장소가 아니라 각 PC의 `~/.ros/rc_car_homography.json`에 저장됩니다.** PC를 바꾸거나 웹캠을 건드리면 다시 보정합니다.
- 테이프 7점의 지도 좌표와 자동 보정이 실패했을 때의 방법은 [세부 설명](src/rc_car_system/README.md#웹캠-보정)에 있습니다.

## 5. 실행

> ⚠️ ⑧을 실행하면 웹캠에 RC카가 보이는 즉시 로봇이 움직입니다. 주변을 비우고 정지 명령을 준비한 뒤 실행하세요.

터미널 6칸을 열고 **모든 칸에서** 먼저 실행합니다.

```bash
cd ~/rokey_mini_proj && source install/setup.bash
```

| 순서 | 칸 | 할 일 |
|---|---|---|
| ① | 1 | 언도킹 (도킹 중에는 라이다와 카메라가 꺼짐) |
| ② | 2 | 위치 추정 |
| ③ | 3 | Nav2 |
| ④ | 4 | RViz. **2D Pose Estimate**로 로봇의 실제 위치와 방향 지정 |
| ⑤ | 1 | Nav2 활성화와 중복 확인 |
| ⑥ | 5 | 웹캠, 좌표 변환, 임무 판단 |
| ⑦ | 1 | 정지 명령을 입력만 해 두기 |
| ⑧ | 6 | 로봇 인식과 주행 |

```bash
# ① 언도킹
ros2 action send_goal /robot4/undock irobot_create_msgs/action/Undock "{}"

# ② 위치 추정
ros2 launch turtlebot4_navigation localization.launch.py namespace:=/robot4 map:=$PWD/maps/map.yaml

# ③ Nav2
ros2 launch turtlebot4_navigation nav2.launch.py namespace:=/robot4 params_file:=$PWD/src/rc_car_system/config/nav2.yaml

# ④ RViz: 라이다 점이 지도의 벽과 겹치면 초기 위치가 맞은 것
#    지도가 안 보이면 1번 칸에서 ros2 run rc_car_system nav_activate map
ros2 launch turtlebot4_viz view_navigation.launch.py namespace:=/robot4

# ⑤ "모두 active" 와 "Action servers: 1" 이 나와야 함
ros2 run rc_car_system nav_activate
ros2 action info /robot4/navigate_to_pose

# ⑥ 웹캠 번호는 4-3 에서 확인한 값
ros2 launch rc_car_system pc.launch.py device_id:=2 map_yaml:=$PWD/maps/map.yaml

# ⑦ 급할 때 Enter
ros2 service call /mission/stop std_srvs/srv/Trigger

# ⑧ 로봇이 움직임
ros2 launch rc_car_system robot.launch.py
```

- ⑥을 켜기 전에는 Nav2가 경로를 만들지 못합니다. 더미를 그려 넣은 지도(`/robot4/dummy_map`)를 ⑥이 보내기 때문입니다.
- 정지한 뒤 다시 시작: `ros2 service call /mission/restart std_srvs/srv/Trigger`
- 끌 때는 6 → 5 → 4 → 3 → 2번 칸 순서로 `Ctrl+C`를 누릅니다.
- `car_follower`와 키보드 조종은 함께 켜지 않습니다. 속도 명령이 충돌합니다.

## 6. 동작 확인

```bash
ros2 run rc_car_system webcam_view                           # 웹캠 인식 화면 (q = 끝내기)
ros2 run rc_car_system map_view                              # 지도 위의 로봇, RC카, 더미, 확률 맵 (q = 끝내기)
ros2 run rqt_image_view rqt_image_view /rc_car/debug_image   # 로봇 카메라 인식 화면
ros2 topic echo /mission/state                               # 현재 상태
```

정상이면 상태가 `WAIT_WEBCAM → UNDOCK → SEARCH → TRACK_AND_APPROACH`로 바뀝니다. 이미 도크 밖이면 `UNDOCK`은 건너뜁니다. 차를 놓치면 `LOST_RECOVERY`, 3번 찾지 못하면 `DOCK`이 됩니다.

확률 맵의 빨간 구름은 웹캠과 로봇이 모두 1초 넘게 차를 놓쳤을 때만 보입니다.

| 증상 | 확인할 것 |
|---|---|
| `Cannot open webcam device` | 웹캠 연결, `device_id` 번호 |
| `No module named 'ultralytics'` | 가상환경을 켜고 `rm -rf build install` 뒤 다시 빌드 |
| "모두 active"가 안 나옴 | 초기 위치를 지정했는지 확인하고 `nav_activate`를 한 번 더 실행 |
| `Action servers`가 2 이상 | 다른 PC에서 같은 로봇의 Nav2가 켜져 있음. 하나만 남김 |
| Nav2가 active인데 안 움직임 | ⑥을 켰는지, 지도가 `maps/map.yaml`인지 |
| `target_state 가 0.5초 지남` | `ros2 topic hz /robot4/oakd/stereo/image_raw`와 시계 차이 |

## 7. 바뀌면 다시 재야 하는 값

`params.yaml`은 `src/rc_car_system/config/params.yaml`입니다. `[임시]`라고 적힌 값은 아직 실측하지 않은 값입니다.

| 바뀐 것 | 다시 할 일 |
|---|---|
| PC, 웹캠 위치 | 웹캠 보정 (4-3) |
| 지도, 테이프 위치 | `config/webcam_homography.json`의 지도 좌표를 바꾸고 웹캠 보정 |
| 지도, 도크 위치 | `params.yaml`의 `dock_front_x`, `dock_front_y`, `dock_front_yaw` |
| 로봇 카메라 해상도 | `focal_length_px`(970), `roi`, `size_px_m` |
| RC카 | `size_px_m`(67.5). 겉모습이 많이 다르면 모델도 다시 학습 |
| 더미 크기 | `dummy_radius`(0.17 m) |
| 로봇 번호 | launch에 `robot:=robotN`, `config/nav2.yaml`의 `/robot4/dummy_map` 두 곳, `map_view.py`의 `NS`, `nav_activate`에 `--ros-args -p robot_ns:=/robotN`, 5장 명령의 `/robot4` |

## 8. 알려진 한계

- **웹캠이 TurtleBot을 RC카로 잘못 인식할 때가 있습니다.** 신뢰도 0.85까지 나왔고, 이때 로봇이 엉뚱한 곳으로 갈 수 있습니다.
- **로봇 카메라 영상이 끊길 수 있습니다.** 실제 로봇에서 초당 0.1~8장으로 흔들렸고, 추적이 2~8초 만에 끊긴 적이 있습니다. 원인은 아직 모릅니다.
- 실제 로봇에서 차를 발견해 추적을 시작하는 것까지는 확인했습니다. 60 cm 거리 유지, 더미 회피, 확률 맵 탐색은 시험 코드와 시뮬레이션에서만 확인했습니다.
- 학습 데이터와 학습 설정은 저장소에 없어서 모델을 처음부터 다시 만들 수는 없습니다.
- 현장 결과는 조명, 네트워크, 초기 위치에 따라 달라집니다. 비교할 때는 `/mission/state`와 인식 토픽을 `ros2 bag record`로 남깁니다.
