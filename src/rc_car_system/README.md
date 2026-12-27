# rc_car_system

[FF_flowchart_node.html](../../FF_flowchart_node.html)의 5개 노드를 한 번에 실행하는 임시 통합 패키지입니다.
판단 노드(C)는 `mission_manager`를 씁니다.
모든 알고리즘의 순서도와 변수 값의 근거는 [FF_algorithms_v2.html](../../FF_algorithms_v2.html)에 있습니다.

YOLO 모델은 웹캠이 YOLO11n(`webcam_11n.pt`, 입력 1280), 로봇이 YOLO26s(`amr_vision` 패키지, 입력 640)입니다.
다른 모델은 각 노드의 `model_path` 파라미터로 지정합니다.

| 노드 | 담당 | 실행 파일 |
|---|---|---|
| `webcam_vision_node`, `map_webcam_sync_node`, `mission_manager_node` | A, B, C | `pc.launch.py` |
| `amr_vision_node`(`amr_vision` 패키지), `amr_controller_node` | A+B, D | `robot.launch.py` |

`robot.launch.py`는 시험 중에는 PC에서 실행해도 됩니다. ultralytics가 설치된 환경이 필요합니다.

## 실행

AMCL과 Nav2가 `/robot4` 네임스페이스에서 켜져 있고 초기 위치가 설정돼 있어야 합니다.

```bash
# 저장소 루트에서
colcon build --symlink-install && source install/setup.bash

# 1. 웹캠 보정 (pc.launch.py 를 끈 상태에서, 로봇 연결 필요 없음)
ros2 run rc_car_system auto_calibrate --camera 2

# 2. 위치 추정과 Nav2 (각각 다른 터미널). RViz 에서 초기 위치를 지정한 뒤 nav_activate 실행
ros2 launch turtlebot4_navigation localization.launch.py namespace:=/robot4 map:=$PWD/maps/map.yaml
ros2 launch turtlebot4_navigation nav2.launch.py namespace:=/robot4 params_file:=$PWD/src/rc_car_system/config/nav2.yaml
ros2 run rc_car_system nav_activate      # "모두 active" 가 나와야 함

# 3. PC
ros2 launch rc_car_system pc.launch.py device_id:=2 map_yaml:=$PWD/maps/map.yaml

# 4. 로봇 (실제로 움직임)
ros2 launch rc_car_system robot.launch.py

# 정지 / 재시작
ros2 service call /mission/stop std_srvs/srv/Trigger
ros2 service call /mission/restart std_srvs/srv/Trigger
```

## 웹캠 보정

웹캠을 건드렸으면 `pc.launch.py`를 끄고 자동 보정을 실행합니다. 로봇 연결은 필요 없습니다.

```bash
ros2 run rc_car_system auto_calibrate --camera 2            # 테이프 7점을 찾아 저장
ros2 run rc_car_system auto_calibrate --camera 2 --dry-run  # 저장하지 않고 확인만
```

- 테이프는 1점까지 가려져도 됩니다. 결과가 믿을 만하지 않으면(점 부족, 오차 3cm 초과) 저장하지 않습니다.
- 찾은 위치는 `~/.ros/rc_car_homography.jpg`에서 볼 수 있습니다. 초록 십자가 테이프 바깥 모서리에 있어야 합니다.
- 화면에서 약 45px 넘게 움직였으면 실패할 수 있습니다. 이때는 `calibrate_homography --camera 2 --new`로 직접 찍고 아래 좌표를 입력합니다.
- 테이프를 옮겼거나 지도를 새로 만들었으면 `config/webcam_homography.json`의 지도 좌표부터 바꿔야 합니다.

보정값은 `~/.ros/rc_car_homography.json`에 저장되고(이전 값은 `.json.bak`), 없으면 패키지에 든 값을 씁니다. 패키지의 값은 `feature/webcam` 브랜치의 테이프 7점을 지금 지도에 맞게 옮긴 것입니다(두 지도가 16도 돌아가 있음).

| 점 | 지금 지도 좌표 (입력할 값) | 예전 지도 좌표 |
|---|---|---|
| P1 | `-1.06 -0.17` | -0.90, -0.38 |
| P2 | `-0.90 0.41` | -0.90, 0.22 |
| P3 | `-1.64 -0.00` | -1.50, -0.38 |
| P4 | `-1.47 0.57` | -1.50, 0.22 |
| P5 | `-2.14 -1.73` | -1.50, -2.18 |
| P6 | `-1.56 -1.90` | -0.90, -2.18 |
| P7 | `-0.98 -2.06` | -0.30, -2.18 |

## 로봇에서 움직이기 전에 확인

- **웹캠 보정**: 웹캠이나 지도가 바뀌었으면 다시 보정합니다.
- **속도 명령 경로**: `/robot4/cmd_vel_nav`가 `velocity_smoother → collision_monitor`로 이어지고 형식이 `TwistStamped`인지 `ros2 topic info -v`로 확인합니다.
- **Depth**: RGB 시점에 정렬돼 있고 RGB와 가로세로 비율이 같아야 합니다. 다르면 3D 좌표가 틀어집니다. 프레임이 오지 않으면 `ros2 topic info -v`로 발행자가 RELIABLE인지 확인합니다.
- **언도킹 직후**: 도킹 중에는 라이다와 카메라가 꺼집니다. 컨트롤러는 지도와 새 로봇 위치가 올 때까지 최대 `ready_timeout_sec`(30초) 기다린 뒤 이동합니다.
- **시계**: PC와 로봇 시각이 0.5초 이상 어긋나면 추적하지 않고 정지합니다 (NTP/chrony).
- **`car_follower`, teleop을 함께 켜지 않습니다.** 속도 명령이 충돌합니다.
- 첫 시험은 바퀴를 띄우고 합니다.

## 임시로 정한 것

- `config/params.yaml`의 `[임시]` 값은 실측 전입니다.
- 유지 거리 D는 0.6 m입니다. RC카를 0.6 m 앞에 놓고 Depth가 나오는지 먼저 확인합니다. 너무 가까워 Depth가 비면 추적이 끊깁니다.
- 로봇 카메라의 `camera_info` 초점거리(570)가 틀려서 `focal_length_px`(970)로 바꿔 씁니다. 카메라 해상도를 바꾸면 다시 잽니다.
- 로봇 카메라의 최대 인식거리는 `max_distance_m`(2.5 m), 인식 ROI는 `roi`(화면 아래 39%)입니다. ROI 밖이나 2.5 m보다 먼 검출은 못 본 것으로 처리합니다. 차가 가운데 30%(`roi_ratio`)에 들어와야 전진합니다. `/rc_car/debug_image`에서 인식 ROI를 볼 수 있습니다.
- 추적 속도는 1.12 m보다 멀면 0.26 m/s이고, 가까워질수록 줄어 0.65 m에서 멈춥니다. 회전도 목표 거리에서 60%로 느려집니다. 후진은 하지 않으므로 차가 다가오면 거리가 줄어듭니다.
- 거리는 Depth 85%와 bbox 크기 15%로 계산합니다. Depth가 끊기면 크기만으로 따라갑니다. RC카나 카메라를 바꾸면 `size_px_m`(bbox 높이 px × 거리 m)을 다시 재야 합니다.
- 거리 D는 카메라가 아니라 로봇 중심(`base_link`)에서 잰 거리입니다.
- RC카는 1대이므로 추적 ID 없이 신뢰도가 가장 높은 `rc_car`를 고릅니다.
- 웹캠은 1280x720으로 고정합니다. 카메라가 이 크기를 지원하지 않으면 웹캠 노드가 오류를 내고 종료합니다.
- 웹캠 렌즈 왜곡은 `ros2 run rc_car_system calibrate_lens --camera 2 --board 9x6`으로 체커보드를 찍으면 보정됩니다(`~/.ros/webcam_lens.json`). 파일이 없으면 보정하지 않습니다.
- `config/nav2.yaml`은 TurtleBot4 기본 설정에서 회전 속도(1.0 → 0.5 rad/s), 후진 금지, 지도 이름(`/robot4/dummy_map`)만 바꾼 것입니다. **이 지도는 `pc.launch.py`가 보내므로, 켜기 전에는 Nav2가 활성화돼도 경로를 만들지 못합니다.** `nav2_mppi.yaml`은 더 부드럽지만 느린 MPPI 설정입니다. 영상이 흐리면 `max_rotational_vel`을 더 낮춥니다.
- 추적 중 RC카가 로봇 시야를 벗어나면 `/rc_car/predicted_point`로 갑니다. 웹캠이 보고 있으면 실제 위치, 둘 다 못 보면 처음 1초는 IMM 필터의 예측, 그 뒤는 확률 지도(이미 본 곳은 제외)입니다. 도착해도 안 보이면 한 바퀴 돌며 찾습니다.
- 로봇 카메라가 3번 이상 본 더미는 기억해 두고 피합니다. 추적 중 더미나 장애물이 길을 막으면 Nav2로 돌아갑니다. 기억한 위치는 `ros2 topic echo /dummy/positions`로 봅니다.
- 탐색하러 이동하는 중에 RC카를 보면 바로 추적합니다. 원래 순서도와 다른 규칙이며 `detect_while_moving: false`로 끕니다.
- 탐색·복구 때는 RC카 위치로 바로 가지 않고 `search_standoff`(1 m)만큼 떨어져 차가 보이는 자리로 갑니다.
- `dock_front_*`는 언도킹 직후 자세로 정한 값입니다. 도크나 지도가 바뀌면 다시 잽니다.

## 시험

```bash
python3 -m pytest src/rc_car_system/test   # 로봇 없이 실행. 실제 로봇과 통신하지 않음
```
