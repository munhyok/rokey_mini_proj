# webcam_vision

고정 웹캠으로 RC카를 감지하고, 상자와 감지 상태와 지도 좌표를 ROS 2 토픽으로 내보낸다.
출동할지 판단하고 로봇을 움직이는 일은 미션 노드(TurtleBot 쪽)가 한다.

- ROS 2 Jazzy, Python 3.12, Ubuntu 24.04에서 만들었다.
- ROS 2 패키지(ament_python)다. 패키지 이름은 `webcam_vision`, 노드 이름은 팀 설계서와 같은 `webcam_vision_node`다.
- 아래 명령은 모두 저장소 맨 위 폴더(워크스페이스)에서 실행하는 것으로 적었다.

| 폴더 | 내용 |
|---|---|
| `webcam_vision/` | 노드 `webcam_vision_node.py`, 보정 도구 `calibrate_webcam_map.py`, 경로 찾기 `paths.py` |
| `weights/` | 학습된 모델. `webcam_detect.pt`(노드), `webcam_seg.pt`, `webcam_pose.pt`(tools) |
| `calibration/` | 지금 쓰는 보정 값 `homography.json` |
| `tools/` | 화면 확인용. 설치되지 않고 `python`으로 바로 실행한다 |
| `training/` | 사진 촬영, 라벨링, 데이터셋 만들기. 다시 학습할 때만 쓴다 |

## 1. 준비

```bash
sudo apt install ros-jazzy-usb-cam ros-jazzy-vision-msgs
source /opt/ros/jazzy/setup.bash
python3 -m venv ~/yolo
source ~/yolo/bin/activate
pip install ultralytics opencv-python numpy pyyaml lap

colcon build --packages-select webcam_vision
source install/setup.bash
```

가상환경은 ROS 2와 같은 시스템 Python(3.12)으로 만든다. ROS 2를 먼저 `source`하면 가상환경 안에서도 `rclpy`가 보인다.
`ultralytics`를 시스템 Python에 이미 설치했다면 가상환경은 건너뛰어도 된다.
`training/`의 학습 도구를 쓸 때는 `pip install pillow requests`도 필요하다.

**`--symlink-install`은 쓰지 않는다.** `ros2 run`이 가상환경의 Python을 쓰게 하는 설정(`setup.cfg`의 `[build_scripts]`)이 보통 빌드에서만 적용된다. `--symlink-install`로 빌드하면 시스템 Python으로 실행되어 `No module named 'ultralytics'`가 난다. 그때는 아래처럼 모듈로 실행한다.

```bash
python -m webcam_vision.webcam_vision_node
```
`vision_msgs`가 없으면 `/webcam/detections`만 안 나가고 나머지는 동작한다.

## 2. 감지 노드 실행

감지 노드는 카메라를 직접 열지 않는다. 카메라 드라이버(`usb_cam`)가 내보내는 영상 토픽을 구독한다.
그래서 터미널 두 개가 필요하다.

**터미널 1: 카메라 드라이버**

```bash
source /opt/ros/jazzy/setup.bash
ros2 run usb_cam usb_cam_node_exe --ros-args -r __ns:=/webcam \
    -p video_device:=/dev/video2 -p image_width:=1280 -p image_height:=720 \
    -p pixel_format:=mjpeg2rgb -p framerate:=30.0
```

- `-r __ns:=/webcam`을 붙여야 영상이 `/webcam/image_raw`로 나온다.
- 해상도는 보정 파일과 같은 1280x720으로 맞춘다. 다르면 노드가 비율로 맞추고 경고한다.
- 카메라 장치는 PC마다 다르다. `v4l2-ctl --list-devices`로 확인한다. 노트북 내장 카메라가 없으면 보통 `/dev/video0`이다.

**터미널 2: 감지 노드**

```bash
source /opt/ros/jazzy/setup.bash
source ~/yolo/bin/activate
source install/setup.bash
ros2 run webcam_vision webcam_vision_node
```

값을 바꿀 때는 `--ros-args -p 이름:=값`을 붙인다.

```bash
ros2 run webcam_vision webcam_vision_node --ros-args -p conf:=0.4 -p show:=false
```

창에서 `q`를 누르거나 터미널에서 Ctrl+C로 끝낸다.

### 구독 토픽

| 토픽 | 형식 | 내용 |
|---|---|---|
| `/webcam/image_raw` | `sensor_msgs/Image` | 웹캠 RGB 영상. `image_topic`으로 바꾼다. 최신 1장만 받는다. |

`rgb8`, `bgr8`, `mono8`, `yuv422_yuy2`, `uyvy` 형식을 읽는다. 원본 영상이 느리면 `-p compressed:=true`로 `/webcam/image_raw/compressed`를 구독할 수 있다.

### 발행 토픽

| 토픽 | 형식 | 내용 |
|---|---|---|
| `/webcam/detections` | `vision_msgs/Detection2DArray` | 영상 한 장마다 모든 상자. 클래스(`rc_car`, `dummy`), bbox(픽셀), 신뢰도. 없으면 빈 배열. Reliable, depth 1. |
| `/webcam/car_detected` | `std_msgs/Bool` | RC카 감지 상태. 약 5 Hz로 계속 발행하고, 상태가 바뀌면 즉시 발행한다. |
| `/rc_car/webcam_point` | `geometry_msgs/PointStamped` | RC카의 지도 좌표. `header.frame_id`는 `map`, 단위는 미터, `z`는 0. Reliable, depth 1. |
| `/webcam/detection_image/compressed` | `sensor_msgs/CompressedImage` | 상자와 좌표가 그려진 확인용 영상(JPEG, 가로 640). **기본은 꺼져 있다.** `-p publish_image:=true`로 켠다. |

**`/webcam/detections`** 는 이렇게 읽는다.

- `detections[i].results[0].hypothesis.class_id`가 `"rc_car"` 또는 `"dummy"`, `score`가 신뢰도다. 모델 안의 이름은 `Car`지만 내보낼 때 `rc_car`로 바꾼다.
- `bbox.center.position.x, y`와 `bbox.size_x, size_y`는 영상 픽셀 단위다.
- `header.stamp`는 그 영상의 촬영 시각이다.
- 5프레임 확인을 거치지 않은, 영상 한 장의 결과다. 확인된 상태는 `/webcam/car_detected`를 본다.
- agnostic NMS를 써서 한 물체에 `rc_car`와 `dummy` 상자가 겹쳐 나오지 않는다.

**감지 상태**는 `rc_car`가 5프레임 연속으로 보이면 `True`, 15프레임 연속으로 안 보이면 `False`가 된다. `dummy`는 판정에 쓰지 않는다.

**영상 끊김**: 영상이 1초(`stale_sec`) 넘게 안 오면 감지 횟수를 초기화하고 상태를 `False`로 내리며 경고한다. 영상이 다시 오면 처음부터 5프레임을 다시 센다. 영상이 없어도 `/webcam/car_detected`는 `False`로 계속 나간다.

**지도 좌표**는 다음을 알고 써야 한다.

- 감지 상태가 `True`이고 그 프레임에 차가 보일 때만 나온다. 주기는 영상 처리 속도와 같다.
- 좌표는 차의 중심이 아니라 **차의 웹캠 쪽 끝**이다. 감지 상자의 아랫변 가운데(바닥에 닿은 쪽)를 지도로 옮긴 값이라, 차 중심보다 웹캠 쪽으로 차 길이의 절반쯤 가깝게 나온다. `box_anchor`로 바꿀 수 있다.
- 차가 여러 대 보이면 신뢰도가 가장 높은 한 대의 좌표만 나온다.
- `calibration/homography.json`이 없으면 좌표만 안 나가고 나머지는 그대로 동작한다.
- `maps/map.yaml`이 있으면, 지도 밖이거나 주변 `map_margin`(0.15 m) 안에 빈 바닥이 없는 좌표는 버린다. 확인용 영상에는 `OUT`으로 표시된다.
- 렌즈 왜곡은 보정하지 않는다.

토픽 이름은 팀 순서도의 이름을 따랐다. `image_topic`, `detections_topic`, `point_topic` 파라미터로 바꿀 수 있다.

### 파라미터

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `model` | `weights/webcam_detect.pt` | 감지 모델 |
| `image_topic` | `/webcam/image_raw` | 구독할 영상 토픽 |
| `compressed` | `false` | true면 `<image_topic>/compressed`를 구독 |
| `conf` | `0.25` | 최소 신뢰도 |
| `imgsz` | `0` | 추론 크기. 0이면 모델 기본값 |
| `agnostic_nms` | `true` | 클래스를 가리지 않고 겹친 상자를 하나로 |
| `class_name` | `Car` | 판정에 쓰는 클래스의 모델 안 이름(대소문자 무시) |
| `out_class_name` | `rc_car` | 그 클래스를 내보낼 때의 이름 |
| `on_frames`, `off_frames` | `5`, `15` | True, False로 바꾸는 데 필요한 연속 프레임 수 |
| `stale_sec` | `1.0` | 영상이 이 시간 넘게 안 오면 끊김으로 본다 |
| `publish_hz` | `5.0` | 감지 상태와 확인용 영상의 발행 주기 |
| `publish_image` | `false` | 확인용 영상 발행 |
| `image_width` | `640` | 확인용 영상 가로 크기 |
| `show` | `true` | PC 화면에 창 띄우기 |
| `calibration` | `calibration/homography.json` | 보정 파일 |
| `box_anchor` | `1.0` | 상자의 어느 높이를 차 위치로 볼지. 1.0은 아랫변, 0.5는 가운데 |
| `detections_topic` | `/webcam/detections` | 상자 토픽 이름 |
| `point_topic` | `/rc_car/webcam_point` | 좌표 토픽 이름 |
| `publish_point` | `true` | false면 좌표를 내지 않는다. 다른 노드(`map_webcam_sync_node`)가 같은 토픽을 낼 때 끈다 |
| `image_out_topic` | `/webcam/detection_image/compressed` | 확인용 영상 토픽 이름 |
| `map_yaml` | 저장소의 `maps/map.yaml` | 좌표를 거를 때 쓰는 지도. 못 찾으면 거르지 않는다 |
| `map_margin` | `0.15` | 빈 바닥에서 이 거리(m) 안까지는 허용 |

경로 기본값은 `webcam_vision/paths.py`가 찾는다. 모델과 보정 파일은 소스 폴더(`src/webcam_vision/`), 설치 폴더(`install/.../share/webcam_vision/`) 순서로 찾는다. 지도는 실행한 폴더와 패키지 폴더에서 위로 올라가며 `maps/map.yaml`을 찾는다. 다른 지도를 쓰려면 `-p map_yaml:=<경로>`를 준다.

### 확인

다른 터미널에서 본다.

```bash
ros2 topic hz /webcam/image_raw            # 카메라 드라이버가 영상을 내는지
ros2 topic hz /webcam/detections           # 처리 속도 (목표 10 FPS 이상)
ros2 topic echo /webcam/detections
ros2 topic echo /webcam/car_detected
ros2 topic echo /rc_car/webcam_point
```

노드가 `영상이 N초째 안 와요`라고 하면 카메라 드라이버가 꺼졌거나 토픽 이름이 다른 것이다.

### 평가 목표 (아직 재지 않음)

조건 문서의 초기 목표는 rc_car Precision 0.95 이상, Recall 0.90 이상, 처리 속도 10 FPS 이상이다.
Precision과 Recall은 사람이 확인한 test 사진으로 재야 하고, `conf` 기본값 0.25도 그 결과로 정해야 한다.

## 3. 보정 (웹캠 픽셀을 지도 좌표로)

> 지금 `homography.json`은 2026-12-24에 만든 지도(143x333, origin -5.556, -9.854) 좌표로 맞춘 것이다. 저장소의 `maps/map.yaml`이 다른 지도라면 좌표 기준이 같은지 확인하고, 다르면 보정을 다시 한다.

`calibration/homography.json`은 **웹캠이 지금 자리에 있을 때만 맞다.** 웹캠이 조금이라도 움직이면 다시 해야 한다.
지금 파일은 2026-12-24에 바닥 테이프 7점으로 만든 것이다.

```bash
ros2 run webcam_vision calibrate_webcam_map                    # 저장된 점에 이어서
ros2 run webcam_vision calibrate_webcam_map --new              # 처음부터 다시
ros2 run webcam_vision calibrate_webcam_map --camera 0
ros2 run webcam_vision calibrate_webcam_map --image shot.jpg   # 저장해 둔 사진으로
```

ROS 토픽은 쓰지 않는다. 이 도구는 카메라를 직접 연다. 새 값은 소스 폴더 `src/webcam_vision/calibration/homography.json`에 저장되고, 다시 빌드하지 않아도 노드가 그 파일을 읽는다. 카메라는 한 프로그램만 열 수 있으니 카메라 드라이버(`usb_cam`)를 먼저 끈다.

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
python src/webcam_vision/tools/live_pose.py --camera 0        # pose 모델만 사용
python src/webcam_vision/tools/live_pose_seg.py --camera 0    # 윤곽으로 기울기, pose로 앞뒤
```

기본 모델은 `weights/webcam_pose.pt`, `weights/webcam_seg.pt`다. `--model`, `--seg`, `--pose`로 바꾼다.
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

## 모델

| 파일 | 종류 | 원래 이름 |
|---|---|---|
| `weights/webcam_detect.pt` | yolo11n detect | `yolo11n_detect.pt` |
| `weights/webcam_seg.pt` | yolo11n segment | `yolo11n_seg.pt` |
| `weights/webcam_pose.pt` | yolo11n pose (앞, 뒤 2점) | `yolo11n_pose.pt` |

모두 웹캠에서 내려다본 사진으로 학습했다(클래스 `Car`, `dummy`, imgsz 1280, 25 epoch, ultralytics 8.4.253). 저장소 `.gitignore`가 `yolo*.pt`를 막아서 이름을 `webcam_`으로 시작하게 바꿨다.

## 주의

- 모델의 클래스 이름은 `Car`, `dummy` 두 가지다. 노드는 `Car`를 `rc_car`라는 이름으로 내보내고, 판정에는 `rc_car`만 쓴다.
