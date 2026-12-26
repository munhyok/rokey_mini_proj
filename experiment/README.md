# mission_manager 파라미터 실험

`docs/PARAMETERS_AND_DOE.md` 3장의 실험 1~5를 실행하는 코드입니다. 환경은 Ubuntu 24.04, ROS 2 Jazzy, NVIDIA GPU입니다.

| 폴더 | 정하는 값 | 방식 | GPU 사용 |
|---|---|---|---|
| `exp1_webcam_dispatch` | `webcam_confirm_frames`, `webcam_absent_frames` | 녹화 재생 | `detect.py`의 YOLO 추론 |
| `exp2_robot_lock` | `robot_confirm_frames`, `target_lost_timeout_sec` | 녹화 재생 | `detect.py`의 YOLO 추론 |
| `exp3_lost_recovery` | `lost_recovery_timeout_sec` | 실로봇 | 실시간 검출 노드 |
| `exp4_search_retry` | `max_search_failures`, `mission_timeout_sec` | 실로봇 | 실시간 검출 노드 |
| `exp5_dock_front` | `dock_front_x/y/yaw` | 실로봇 | 없음 (카메라 검출을 쓰지 않음) |

권장 순서는 1 → 2 → 5 → 3 → 4입니다.

## 준비

```bash
source /opt/ros/jazzy/setup.bash
source ~/rokey_ws/install/setup.bash      # 각자의 워크스페이스
source ~/yolo/bin/activate                # ultralytics를 설치한 가상환경
python3 -c "import torch; print(torch.cuda.is_available())"   # True여야 함
cd <저장소>/experiment
python3 common/test_logic.py              # 로봇 없이 계산 로직 확인
```

`--track`을 쓰려면 `lap`도 필요합니다. `detect.py`는 GPU를 쓸 수 없으면 멈춥니다. CPU로 돌리려면 `--device cpu`를 붙입니다.

## 실험 1: 웹캠 출동 판정

1. 장면마다 녹화합니다. (다른 터미널에서 `ros2 run webcam_pubsub 2_0_a_image_publisher`)
   ```bash
   ros2 bag record -o exp1_webcam_dispatch/data/bright_empty_1 /webcam/image_raw/compressed
   ```
2. GPU로 검출합니다. `--video`는 시각이 적힌 `<녹화>.mp4`를 함께 만듭니다. 웹캠 노드가 다른 모델을 쓰면 `--model`, `--target-class`, `--conf`를 그 노드와 같게 맞춥니다.
   ```bash
   python3 common/detect.py exp1_webcam_dispatch/data/* --topic /webcam/image_raw/compressed --video
   ```
3. mp4를 보고 `exp1_webcam_dispatch/trials.csv`를 채웁니다.

   | 열 | 값 |
   |---|---|
   | `name` | 녹화 폴더 이름 |
   | `kind` | `no_car`(RC카 없음, 조명별 30분), `enter`(등장, 조명별 20회), `exit`(퇴장, 20회) |
   | `light`, `dummy` | 조명, 더미 유무 |
   | `event_sec` | 등장 또는 퇴장한 순간(영상에 적힌 초). `no_car`는 비움 |

4. `python3 exp1_webcam_dispatch/analyze.py` → 조건별 결과는 `results.csv`에 저장됩니다.

## 실험 2: 로봇 고정·소실 판정

1. RC카 속도 {0.1, 0.2, 0.4} × 가림 {없음, 1초, 3초}마다 20회 녹화합니다. 더미만 있는 녹화도 넣어야 오고정을 제대로 볼 수 있습니다.
   ```bash
   ros2 bag record -o exp2_robot_lock/data/v02_occ1_01 /robot4/oakd/rgb/image_raw/compressed
   python3 common/detect.py exp2_robot_lock/data/* --topic /robot4/oakd/rgb/image_raw/compressed --track --video
   ```
2. `exp2_robot_lock/trials.csv`를 채웁니다. `hidden`은 차가 **실제로** 안 보인 구간입니다. 예: `3.2-4.2;10-11`. 계속 보였으면 비우고, RC카가 없는 녹화는 `all`로 적습니다.
3. `python3 exp2_robot_lock/analyze.py`

재생은 촬영 시각을 기준으로 하므로 추론·통신 지연은 결과에 들어 있지 않습니다.

## 실험 3, 4: 실로봇 통합 시험

전체 노드가 모두 떠 있어야 합니다. `amr_controller_node`와 `/webcam/detections`를 발행하는 노드가 준비되기 전에는 할 수 없습니다. 로봇 쪽 GPU 검출은 이렇게 켭니다.

```bash
ros2 run amr_vision amr_vision_node --ros-args -p device:=cuda:0
```

**실험 3**: 추적 중에 Enter를 누르고 화면에 나온 조건대로 가립니다. (3 × 2 조건 × 20회)

```bash
ros2 run mission_manager mission_manager_node --ros-args \
  -p lost_recovery_timeout_sec:=30.0 -p max_search_failures:=100 -p mission_timeout_sec:=3600.0
python3 exp3_lost_recovery/record.py
python3 exp3_lost_recovery/analyze.py
```

시간은 `LOST_RECOVERY`에 들어간 때부터 잽니다. 제한시간도 이때부터 세기 때문입니다.

**실험 4**: 화면에 나온 구역에 로봇과 RC카를 두고 임무를 30회 합니다. FSM에는 "임무 성공" 상태가 없어 사람이 `y`/`n`으로 판정하고, 그 순간까지를 임무 시간으로 잽니다. 성공 기준을 팀이 먼저 정하세요.

```bash
ros2 run mission_manager mission_manager_node --ros-args \
  -p max_search_failures:=10 -p mission_timeout_sec:=600.0
python3 exp4_search_retry/record.py
python3 exp4_search_retry/analyze.py
```

## 실험 5: 도크 앞 위치

**스크립트가 로봇을 직접 움직입니다.** 주변을 비우고, `mission_manager_node`와 `amr_controller_node`는 끄고, AMCL과 Nav2만 켭니다. Ctrl+C를 누르면 진행 중인 동작을 취소합니다.

```bash
python3 exp5_dock_front/record.py stage1     # 언도킹 자세 10회
python3 exp5_dock_front/record.py stage2     # 거리 3 x yaw 3 x 10회 (무작위 순서)
python3 exp5_dock_front/analyze.py
```

- 네임스페이스가 `/robot4`가 아니면 `--ns`, `--nav-ns`, `--tf-ns`로 바꿉니다. 없으면 `""`입니다.
- 거리는 **도킹된 로봇 중심에서 목표 지점의 로봇 중심까지**입니다. 도킹 자세는 1단계에서 잰 값을 씁니다.
- 자세는 `/amcl_pose` 대신 `map → base_link` TF로 읽습니다. `/amcl_pose`는 로봇이 일정량 움직여야 갱신되기 때문입니다.
- Nav2 도착 허용오차(기본 0.25m)가 거리 간격(0.2m)보다 큽니다. 결과의 `실제거리(m)`가 조건끼리 겹치면 허용오차를 줄인 뒤 다시 하세요.
- 최종 후보만 60회 반복하려면 다음과 같이 합니다.
  ```bash
  python3 exp5_dock_front/record.py stage2 --distances 0.5 --yaw-errs 0 --reps 60 --out final.csv
  python3 exp5_dock_front/analyze.py final.csv
  ```

## 공통

- 실로봇 시험은 한 번 끝날 때마다 저장됩니다. `q`로 멈추고 다시 실행하면 이어서 합니다.
- 처음부터 다시 하려면 해당 csv를 다른 곳으로 옮깁니다.
- 녹화와 검출 결과(`data/`)는 git에 올리지 않습니다.
