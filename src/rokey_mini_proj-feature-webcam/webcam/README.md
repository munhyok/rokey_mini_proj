# webcam

고정 웹캠으로 RC카를 감지하고, 감지 상태와 지도 좌표를 ROS 2 토픽으로 내보낸다.
출동할지 판단하고 로봇을 움직이는 일은 미션 노드(TurtleBot 쪽)가 한다.

- ROS 2 Jazzy, Python 3.12, Ubuntu 24.04에서 만들었다.
- ROS 2 패키지가 아니라 파일 하나를 `python`으로 바로 실행한다.
- 아래 명령은 모두 저장소 맨 위 폴더(`rokey_mini_proj/`)에서 실행하는 것으로 적었다.

## 1. 준비

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv ~/yolo
source ~/yolo/bin/activate
pip install -r requirements.txt
```

가상환경은 ROS 2와 같은 시스템 Python(3.12)으로 만든다. ROS 2를 먼저 `source`하면 가상환경 안에서도 `rclpy`가 보인다.

## 2. 감지 노드 실행

```bash
source /opt/ros/jazzy/setup.bash
source ~/yolo/bin/activate
python webcam/webcam_detector.py
```

값을 바꿀 때는 `--ros-args -p 이름:=값`을 붙인다.

```bash
python webcam/webcam_detector.py --ros-args -p camera:=0 -p conf:=0.4 -p show:=false
```

창에서 `q`를 누르거나 터미널에서 Ctrl+C로 끝낸다.

### 카메라 번호

기본값은 `2`다(만든 사람의 PC 기준). 노트북 내장 카메라가 없으면 보통 `0`이다.
어느 번호인지 모르면 `v4l2-ctl --list-devices`로 확인하고 `-p camera:=번호`로 준다.

### 발행 토픽

| 토픽 | 형식 | 내용 |
|---|---|---|
| `/webcam/car_detected` | `std_msgs/Bool` | 감지 상태. 약 5 Hz로 계속 발행하고, 상태가 바뀌면 즉시 발행한다. |
| `/rc_car/webcam_point` | `geometry_msgs/PointStamped` | RC카의 지도 좌표. `header.frame_id`는 `map`, 단위는 미터, `z`는 0. Reliable, depth 1. |
| `/webcam/image/compressed` | `sensor_msgs/CompressedImage` | 상자와 좌표가 그려진 확인용 영상(JPEG, 가로 640). 구독자가 있을 때만 보낸다. |

**감지 상태**는 5프레임 연속으로 보이면 `True`, 15프레임 연속으로 안 보이면 `False`가 된다.
카메라가 끊기면 `False`를 내고 1초마다 다시 연다.

**지도 좌표**는 다음을 알고 써야 한다.

- 감지 상태가 `True`이고 그 프레임에 차가 보일 때만 나온다. 주기는 카메라 프레임 속도와 같다.
- 좌표는 차의 중심이 아니라 **차의 웹캠 쪽 끝**이다. 감지 상자의 아랫변 가운데(바닥에 닿은 쪽)를 지도로 옮긴 값이라, 차 중심보다 웹캠 쪽으로 차 길이의 절반쯤 가깝게 나온다. `box_anchor`로 바꿀 수 있다.
- 차가 여러 대 보이면 신뢰도가 가장 높은 한 대의 좌표만 나온다.
- `calibration/homography.json`이 없으면 좌표만 안 나가고 나머지는 그대로 동작한다.
- `maps/map.yaml`이 있으면, 지도 밖이거나 주변 `map_margin`(0.15 m) 안에 빈 바닥이 없는 좌표는 버린다. 확인용 영상에는 `OUT`으로 표시된다.
- 렌즈 왜곡은 보정하지 않는다.

토픽 이름은 팀과 확정하기 전의 이름이다. 좌표 토픽은 `point_topic` 파라미터로 바꿀 수 있다.

### 파라미터

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `model` | `models/yolo26n.pt` | 감지 모델 |
| `camera` | `2` | 카메라 번호 |
| `width`, `height` | `1280`, `720` | 카메라 해상도 |
| `conf` | `0.25` | 최소 신뢰도 |
| `imgsz` | `0` | 추론 크기. 0이면 모델 기본값 |
| `class_name` | `Car` | 감지할 클래스(대소문자 무시) |
| `on_frames`, `off_frames` | `5`, `15` | True, False로 바꾸는 데 필요한 연속 프레임 수 |
| `publish_hz` | `5.0` | 감지 상태와 확인용 영상의 발행 주기 |
| `publish_image` | `true` | 확인용 영상 발행 |
| `image_width` | `640` | 확인용 영상 가로 크기 |
| `show` | `true` | PC 화면에 창 띄우기 |
| `calibration` | `webcam/calibration/homography.json` | 보정 파일 |
| `box_anchor` | `1.0` | 상자의 어느 높이를 차 위치로 볼지. 1.0은 아랫변, 0.5는 가운데 |
| `point_topic` | `/rc_car/webcam_point` | 좌표 토픽 이름 |
| `map_yaml` | `maps/map.yaml` | 좌표를 거를 때 쓰는 지도 |
| `map_margin` | `0.15` | 빈 바닥에서 이 거리(m) 안까지는 허용 |

경로 기본값은 파일 위치를 기준으로 잡으므로 저장소를 어디에 받아도 된다.

### 확인

다른 터미널에서 본다.

```bash
ros2 topic echo /webcam/car_detected
ros2 topic echo /rc_car/webcam_point
ros2 run rqt_image_view rqt_image_view /webcam/image/compressed
```

## 3. 보정 (웹캠 픽셀을 지도 좌표로)

`calibration/homography.json`은 **웹캠이 지금 자리에 있을 때만 맞다.** 웹캠이 조금이라도 움직이면 다시 해야 한다.
지금 파일은 2026-12-24에 바닥 테이프 7점으로 만든 것이다.

```bash
python webcam/calibrate_webcam_map.py                    # 저장된 점에 이어서
python webcam/calibrate_webcam_map.py --new              # 처음부터 다시
python webcam/calibrate_webcam_map.py --camera 0
python webcam/calibrate_webcam_map.py --image shot.jpg   # 저장해 둔 사진으로
```

ROS는 필요 없다. 카메라는 한 프로그램만 열 수 있으니 `webcam_detector.py`를 먼저 끈다.

1. 지도 좌표를 아는 바닥 점(테이프 꼭짓점 등)을 화면에서 왼쪽 클릭한다.
2. 그 점의 지도 좌표를 `x y`로 치고 Enter를 누른다(예: `-0.9 0.22`). Esc는 취소다.
3. 4점 이상이면 변환이 만들어져 `calibration/homography.json`에 자동 저장된다.

| 키 | 동작 |
|---|---|
| `u` | 마지막 점 지우기 |
| `g` | 지도 격자(0.5 m) 겹쳐 보기 |
| `p` | 지금 화면을 사진으로 저장 |
| `q` | 끝내기 |

점은 반드시 바닥에 있어야 하고, 차가 다니는 영역 전체에 넓게 퍼져 있을수록 정확하다.
한쪽에 몰린 4점만으로는 반대쪽에서 10 cm 넘게 어긋날 수 있다. 5점 이상이면 점별 오차가 표시된다.

## 4. 토픽이 안 보일 때

노드는 도는데 다른 PC나 로봇에서 `ros2 topic list`에 토픽이 안 나오면 아래를 차례로 본다.

1. **`ROS_DOMAIN_ID`** 가 양쪽에서 같은지 본다. `echo $ROS_DOMAIN_ID`
2. **디스커버리 서버**를 쓰는 설정(`ROS_DISCOVERY_SERVER`, `ROS_SUPER_CLIENT`)이면 그 서버(로봇)에 연결되어 있어야 한다. 연결이 안 되면 같은 PC 안에서도 토픽이 안 보인다.
3. **`FASTRTPS_DEFAULT_PROFILES_FILE`** 이 가리키는 xml의 허용 주소 목록에 **지금 이 PC의 IP**가 있는지 본다. Wi-Fi로 바꿨는데 목록에 유선 주소만 있으면 토픽이 나가지 않는다. `ip -4 addr`로 지금 주소를 확인한다.
4. 설정을 바꾼 뒤에는 `ros2 daemon stop`을 하고 터미널을 새로 연다.

로봇 없이 PC 한 대에서만 시험할 때는, 노드를 켜는 터미널과 확인하는 터미널 **양쪽**에서 아래를 실행한다.

```bash
unset ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT FASTRTPS_DEFAULT_PROFILES_FILE
ros2 daemon stop
```

## 5. tools (화면 확인용)

ROS 없이 돈다. RC카의 앞(빨강 F), 뒤(파랑 B) 점과 방향을 화면에 그린다. 토픽은 내보내지 않는다.

```bash
python webcam/tools/live_pose.py --camera 0        # pose 모델만 사용
python webcam/tools/live_pose_seg.py --camera 0    # 윤곽으로 기울기, pose로 앞뒤
```

기본 모델은 `models/yolo11n_pose.pt`, `models/yolo11s_seg.pt`다. `--model`, `--seg`, `--pose`로 바꾼다.
`s` 키로 저장하는 화면 사진은 실행한 폴더에 생긴다.

## 6. training (다시 학습할 때만)

| 파일 | 하는 일 |
|---|---|
| `capture_timed.py`, `capture_manual.py` | 학습 사진 촬영 |
| `autolabel.py` | 사람이 라벨링한 일부로 학습해 나머지 사진에 상자를 자동으로 그린다 |
| `make_datasets.py` | 상자 데이터셋에서 detect, seg, obb, pose, track 데이터셋을 만든다 |
| `exclude.txt`, `drop_boxes.txt` | 데이터셋에서 뺄 사진과 틀린 상자 목록 |

사용법은 각 파일 맨 위 설명에 있다. 사진, 데이터셋, 학습 중간 결과는 이 폴더 안(`dataset/`, `datasets_*/`, `autolabel_work/`)에 만들어지며 Git에는 올리지 않는다.
`make_datasets.py`의 윤곽 만들기는 `sam2.1_b.pt`(약 160 MB)가 필요하고, 없으면 처음 실행할 때 자동으로 받는다.

## 주의

- 클래스 이름은 `Car`, `dummy` 두 가지다. 노드는 `Car`만 본다.
