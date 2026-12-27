# `amr_vision` Package

OAK-D RGB + Stereo Depth 동기화 기반 YOLO(`yolo26s`) `rc_car` 탐지 및 3D 좌표 산출 ROS 2 패키지입니다.
[NODE_ARCHITECTURE.md](../../NODE_ARCHITECTURE.md)의 **② `amr_vision_node`** 명세에 맞춰 구현되었습니다.

---

## 1. 환경 및 실행 방법

- **ROS 2**: Jazzy / Humble (`ROS_DOMAIN_ID=122`)
- **TurtleBot4 IP**: `192.168.108.104`
- **기본 가중치**: `weights/best.pt` (`yolo26s`, 클래스: `rc_car`, `dummy`)

```bash
export ROS_DOMAIN_ID=122
cd ~/rokey_mini_proj
colcon build --packages-select amr_vision
source install/setup.bash

# 기본 실행 (/robot4 네임스페이스)
ros2 launch amr_vision amr_vision.launch.py

# Wi-Fi 지연 개선용 CompressedImage 모드 실행
ros2 launch amr_vision amr_vision.launch.py robot_namespace:=/robot4 use_compressed:=true
```

---

## 2. 입출력 인터페이스

| 구분 | 토픽 | 타입 | 비고 |
|---|---|---|---|
| **Sub** | `/robot4/oakd/rgb/image_raw` (또는 `/compressed`) | `Image` / `CompressedImage` | `BEST_EFFORT`, `KEEP_LAST(1)` |
| **Sub** | `/robot4/oakd/stereo/image_raw` | `sensor_msgs/Image` | `16UC1` (mm) / `32FC1` (m) 모두 지원 |
| **Sub** | `/robot4/oakd/stereo/camera_info` | `sensor_msgs/CameraInfo` | K행렬 및 `frame_id` 수신 |
| **Pub** | `/rc_car/detection_2d` | `vision_msgs/Detection2DArray` | `dummy` 제외, 미검출 시에도 빈 배열 발행 |
| **Pub** | `/rc_car/detection_3d` | `vision_msgs/Detection3DArray` | 카메라 광학 좌표계 `(X, Y, Z)` [m] |
| **Pub** | `/amr_vision/debug_image` | `sensor_msgs/Image` | BBox + Track ID + 3D 거리 시각화 |

---

## 3. 팀원(A / B / C / D)과 내일 맞춰봐야 할 협의 사항

1. **로봇 네임스페이스 & 도메인**:
   - 현재 기본값은 `robot_namespace:=/robot4`, `ROS_DOMAIN_ID=122`로 설정했습니다. 실제 연결되는 TurtleBot4 네임스페이스(`/robot2`, `/robot4` 등)를 팀 전체가 통일해야 합니다.
2. **RGB 토픽 방식 (`raw` vs `compressed`)**:
   - Wi-Fi 대역폭 병목이 발생하면 `use_compressed:=true`로 켜는 것을 권장합니다. (터틀봇 브릿지가 `/compressed`를 발행하는지 내일 확인 필요)
3. **Depth ↔ RGB 해상도 및 정렬(Aligned Depth)**:
   - 본 노드는 RGB와 Depth 해상도가 다를 경우 비율 스케일링으로 보정하도록 구현되어 있으나, OAK-D 드라이버가 RGB-aligned depth를 발행하는지 여부에 따라 `depth_topic`을 `/oakd/stereo/image_raw`로 둘지 aligned 토픽으로 둘지 B 담당자와 확인이 필요합니다.
4. **TF `frame_id` 정합성 (B 담당 `map_webcam_sync_node`)**:
   - `/rc_car/detection_3d`의 `header.frame_id`는 `camera_info.header.frame_id` (없을 시 `oakd_rgb_camera_optical_frame`)를 사용하며, `header.stamp`는 **원본 RGB 촬영 시각**을 보존합니다. B 노드의 `tf2` 조회 프레임명과 일치하는지 확인하세요.
5. **클래스명 (`rc_car` vs `car`)**:
   - `yolo26s` 가중치는 `rc_car`, `dummy` 클래스를 사용합니다. 웹캠 담당(A)이나 상태 머신(C)이 `car` 문자열을 기대하고 있다면 `target_class` 파라미터 또는 문자열을 맞춰야 합니다.
