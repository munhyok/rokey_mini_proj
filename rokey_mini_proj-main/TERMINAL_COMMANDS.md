# `robot4` 권장 실행 순서별 명령어 가이드

현재 Terminator 7분할 레이아웃(`[1]`~`[7]`) 기준으로 **1단계부터 순서대로** 그대로 실행하시면 됩니다.

![Terminator 7분할 레이아웃](assets/terminator_layout.png)

---

### 1단계. `[6] Ping / Network` — 로봇 연결 확인
```bash
ping -c 3 192.168.108.104
```

### 2단계. `[5] Robot4 SSH` — LiDAR(`/scan`) 정상 여부 확인
```bash
source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
export ROS_SUPER_CLIENT=False
ros2 daemon stop && ros2 daemon start
ros2 topic hz /robot4/scan
```
* 약 10Hz가 정상 출력되면 `Ctrl+C`로 종료 후 다음 단계 진행
* `/scan`이 안 뜨면 로봇 SSH 접속 후 서비스 재시작:
  ```bash
  ssh ubuntu@192.168.108.104
  # 접속 후 실행:
  turtlebot4-service-restart
  ```

### 3단계. `[7] Extra` — 언도킹 (Undock)
```bash
source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
export ROS_SUPER_CLIENT=False
ros2 action send_goal /robot4/undock irobot_create_msgs/action/Undock "{}"
```

### 4단계. `[2] Local (Localization)` — 지도 & AMCL 실행
```bash
source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
export ROS_SUPER_CLIENT=False
ros2 launch turtlebot4_navigation localization.launch.py \
  namespace:=/robot4 \
  map:=/home/hv-04/Desktop/Mini_project/my_part/solo_project/rokey_solo_mini_proj/maps/map.yaml
```

### 5단계. `[3] Rviz` — RViz 실행 및 초기 위치 지정
```bash
source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
export ROS_SUPER_CLIENT=False
ros2 launch turtlebot4_viz view_navigation.launch.py namespace:=/robot4
```
* RViz 상단 **`2D Pose Estimate`** 클릭 → 맵 위 로봇 실제 위치·방향 드래그 (`[2] Local`에 `initialPoseReceived` 확인)

### 5-1단계. (최초 1회) 웹캠 4점 호모그래피 & ROI 보정
* **4단계(`[2] Local`)와 5단계(`[3] Rviz`)만 켜진 상태**에서 진행합니다. (`rqt_image_view`는 켤 필요 없으며, 미션 노드는 꺼둔 상태)
* **호모그래피 4점 보정** (웹캠 픽셀 → `map (x, y)` 변환):
  ```bash
  source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
  export ROS_SUPER_CLIENT=False
  python3 /home/hv-04/Desktop/Mini_project/my_part/solo_project/rokey_solo_mini_proj/src/mini_pjt/mini_pjt/calibrate_webcam_homography.py
  ```
  1. 스크립트가 띄우는 **웹캠 창**에서 맵 바닥 기준점 4곳 이상 왼쪽 클릭 → `Space` 또는 `Enter`
  2. 터미널에 `Point #1~#4 대기 중...`이 뜨면 **RViz 상단 `Publish Point`를 누르고 각 위치를 순서대로 클릭만 하면 자동 입력**되어 `mission_params.yaml`에 저장됩니다 *(직접 `x y` 타이핑도 가능)*
* **웹캠 맵 영역(ROI) 지정** *(선택: 웹캠에 지도 밖이 보일 때만 실행, 미설정 시 웹캠 화면 전체 사용)*:
  ```bash
  source ~/venvs/rokey_venv/bin/activate
  python3 /home/hv-04/Desktop/Mini_project/my_part/solo_project/rokey_solo_mini_proj/src/mini_pjt/mini_pjt/set_webcam_roi.py
  ```
  1. 웹캠 창에서 맵 바닥 모서리 4개 이상 왼쪽 클릭 (`r` 초기화) → **`s`** 키 저장
* *(한 번 `mission_params.yaml`에 저장되면 다음 실행부터는 5-1단계를 건너뛰고 바로 6단계로 진행합니다.)*

### 6단계. `[4] Nav (Nav2)` — Nav2 실행 (`dummy` 장애물 costmap 반영)
```bash
source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
export ROS_SUPER_CLIENT=False
ros2 launch turtlebot4_navigation nav2.launch.py \
  namespace:=/robot4 \
  params_file:=/home/hv-04/Desktop/Mini_project/my_part/solo_project/rokey_solo_mini_proj/src/amr_mission/config/nav2_with_dummy.yaml
```

### 7단계. `[7] Extra` — 미션 실행 (USB 웹캠 자동 감지)
```bash
source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
source ~/turtlebot4_ws/install/setup.bash
source /home/hv-04/Desktop/Mini_project/my_part/solo_project/rokey_solo_mini_proj/install/setup.bash
export ROS_SUPER_CLIENT=False
ros2 launch amr_mission real_mission.launch.py robot_namespace:=/robot4 use_compressed:=true
```
* `Nav2 is active.` 및 `Auto-detected USB webcam: ...` 로그 확인

### 8단계. `[1] TeleOps` (또는 새 창) — 웹캠 객체 인식 화면 보기
```bash
source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
export ROS_SUPER_CLIENT=False
ros2 run rqt_image_view rqt_image_view /webcam/debug_image
```
* *(미션 재시작 시 상단 새로고침 버튼(`⟳`) 클릭)*

### 8-1단계. AMR(OAK-D) 카메라 화면 / 수신 확인 (필요 시)
```bash
source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
export ROS_SUPER_CLIENT=False

# RGB 화면 확인 (압축 전송 사용: 토픽 뒤에 /compressed를 붙이지 말고 파라미터로 지정)
ros2 run rqt_image_view rqt_image_view /robot4/oakd/rgb/image_raw --ros-args -p image_transport:=compressed

# (선택) 원본 RGB / Depth / 수신 주기 확인
# ros2 run rqt_image_view rqt_image_view /robot4/oakd/rgb/image_raw
# ros2 run rqt_image_view rqt_image_view /robot4/oakd/stereo/image_raw
# ros2 topic hz /robot4/oakd/rgb/image_raw/compressed
```

---

## 종료 / 복귀 / 수동 조종 (필요 시)

* **미션 중단 및 자동 도킹 복귀** (`[7]` 또는 새 창):
  ```bash
  ros2 service call /mission/stop std_srvs/srv/Trigger {}
  ```
* **수동 도킹 명령** (`[7]`):
  ```bash
  export ROS_SUPER_CLIENT=False
  ros2 action send_goal /robot4/dock irobot_create_msgs/action/Dock "{}"
  ```
* **비상 수동 키보드 조종** (`[7]` 미션 `Ctrl+C` 종료 후 `[1]`에서 실행):
  ```bash
  source ~/.bashrc && source ~/venvs/rokey_venv/bin/activate
  ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p stamped:=true -r /cmd_vel:=/robot4/cmd_vel
  ```
