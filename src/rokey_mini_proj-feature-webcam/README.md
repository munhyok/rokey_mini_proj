# rokey_mini_proj

ROKEY 미니 프로젝트. 고정 웹캠이 RC카를 감지하면 TurtleBot 4가 출동해 추종하는 시스템이다.
이 폴더에는 지금 **웹캠 쪽 코드**와 팀이 함께 쓰는 지도가 들어 있다. TurtleBot 쪽(미션 노드 등)은 팀원 코드를 합칠 때 추가한다.

## 폴더 구조

```
rokey_mini_proj/
├── README.md
├── requirements.txt          Python 패키지 목록
├── maps/                     로봇으로 만든 지도 (팀 공용)
│   ├── map.pgm
│   └── map.yaml
├── models/                   학습된 YOLO 모델
│   ├── yolo26n.pt            감지 (webcam_detector.py)
│   ├── yolo11s_seg.pt        윤곽 (tools/live_pose_seg.py)
│   └── yolo11n_pose.pt       앞뒤 점 (tools/live_pose*.py)
├── webcam/                   웹캠 쪽 코드. 자세한 설명은 webcam/README.md
│   ├── webcam_detector.py    ROS 2 노드: RC카 감지와 지도 좌표 발행
│   ├── calibrate_webcam_map.py   웹캠 픽셀과 지도 좌표를 맞추는 도구
│   ├── calibration/homography.json   지금 쓰는 보정 값
│   ├── tools/                화면 확인용 (ROS 필요 없음)
│   └── training/             사진 촬영, 라벨링, 데이터셋 만들기
└── docs/                     설계 문서, 웹캠 사양
```

## 빠른 시작

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv ~/yolo                           # 처음 한 번
source ~/yolo/bin/activate
pip install -r requirements.txt                  # 처음 한 번

python webcam/webcam_detector.py --ros-args -p camera:=0
```

카메라 번호는 PC마다 다르다. 토픽, 파라미터, 보정 방법, 토픽이 안 보일 때 확인할 것은 [webcam/README.md](webcam/README.md)에 있다.

## 웹캠 노드가 내보내는 토픽

| 토픽 | 형식 | 내용 |
|---|---|---|
| `/webcam/car_detected` | `std_msgs/Bool` | RC카가 보이는지. 약 5 Hz로 계속, 바뀌면 즉시 |
| `/rc_car/webcam_point` | `geometry_msgs/PointStamped` | RC카의 지도 좌표 (frame_id `map`, 미터) |
| `/webcam/image/compressed` | `sensor_msgs/CompressedImage` | 상자와 좌표가 그려진 확인용 영상 |
