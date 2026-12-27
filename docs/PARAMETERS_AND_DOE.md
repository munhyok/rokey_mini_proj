# mission_manager_node — 변수·알고리즘 근거와 실험계획

출처 표기
- **[웹]** 공식 문서·원저자 코드·논문·표준 핸드북 (아래 링크)
- **[팀]** NODE_ARCHITECTURE.md / FF_flowchart_node.html (팀 설계 문서. 웹 근거는 없음)
- **[결정]** 구현 중 사용자 결정
- **[임의]** 근거 없음 → 실험으로 정함

---

## 1. 알고리즘을 쓴 이유

| 알고리즘 | 쓴 이유 | 출처 |
| :--- | :--- | :--- |
| 유한 상태 머신(FSM) | 순서도가 상태·분기로 되어 있고 상태가 8개뿐이라 if/elif로 다 드러남. Nav2는 같은 역할을 Behavior Tree로 하지만 이 규모에선 구조만 늘어남 | [팀], Nav2 BT 비교: [Nav2 Behavior Server](https://navigation.ros.org/configuration/packages/configuring-behavior-server.html) |
| N프레임 연속 확인 | 다중 객체 추적의 **track confirmation**과 같은 방식. 새 트랙을 tentative로 두고 연속 N번 검출되면 confirmed로 바꿈. 레이더에서는 M-of-N 확인 논리라고 함. 독립 오검출 확률이 p면 거짓 확인 확률은 약 pᴺ | [SORT 원저자 코드 (min_hits)](https://github.com/abewley/sort), [DeepSORT track.py (n_init)](https://huggingface.co/spaces/ECCV2022/bytetrack/blob/main/yolox/deepsort_tracker/track.py), [MATLAB DeepSORT (M-of-N 확인)](https://www.mathworks.com/help/fusion/ref/fusion.tracker.deepsortvideotracker-system-object.html), [MATLAB binaryintloss (M-of-N 이론)](https://kr.mathworks.com/help/radar/ref/binaryintloss.html), [NATO STO M-of-N 트랙 확인](https://www.sto.nato.int/publications/STO%20Meeting%20Proceedings/RTO-MP-SET-079/MP-SET-079-37.pdf) |
| 시간 기반 끊김 판정 | FPS가 흔들려도 판정 시간이 일정함. Nav2도 입력이 끊기면 **시간(timeout)** 으로 멈추는 방식을 씀 | [Nav2 Velocity Smoother (velocity_timeout)](https://docs.nav2.org/configuration/packages/configuring-velocity-smoother.html), [Nav2 Collision Monitor (source_timeout)](https://docs.nav2.org/configuration/packages/collision_monitor/configuring-collision-monitor-node.html) |
| 실패 횟수 제한 → 도킹 | 끝없는 재시도를 막고 배터리를 지킴 | [팀] |
| `CANCEL` 중간 상태 | Nav2 액션은 goal/feedback/result/cancel 구조라 취소도 결과가 돌아올 때까지 기다려야 끝남. 취소가 끝난 뒤에만 cmd_vel을 내야 두 명령이 섞이지 않음 | [결정], [Nav2 Spin Action 인터페이스](https://api.nav2.org/actions/jazzy/spin.html) |
| state·goal latched(TRANSIENT_LOCAL) 발행 | 바뀔 때만 발행하므로 늦게 뜬 구독자도 마지막 값을 받아야 함. ROS 2 공식 문서에서 transient local은 "publisher가 늦게 붙은 subscription을 위해 샘플을 보관"함 | [ROS 2 Jazzy QoS](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html) |
| 판단 로직을 ROS와 분리 | 로봇 없이 모든 상태 전환을 시험하고, rosbag 재생 실험(3장)에도 같은 코드를 씀 | [팀] C 완료 기준 |

---

## 2. 변수와 값의 출처

| 변수 | 값 | 출처 | 근거 수준 |
| :--- | :---: | :--- | :--- |
| `robot_confirm_frames` | 3 | SORT `min_hits=3` ([abewley/sort](https://github.com/abewley/sort)), DeepSORT `n_init=3` ([track.py](https://huggingface.co/spaces/ECCV2022/bytetrack/blob/main/yolox/deepsort_tracker/track.py)) | **[웹]** 널리 쓰는 추적기 기본값과 같음. 우리 FPS·검출기에서의 최적값은 실험 2 |
| `webcam_confirm_frames` | 5 | 방법은 위 track confirmation과 같음. 5라는 값은 [팀] | 방법 [웹], 값 [팀] → 실험 1 |
| `webcam_absent_frames` | 5 | 출동 기준과 대칭 | [임의] → 실험 1 |
| `target_lost_timeout_sec` | 0.5 | [팀] (D 안전 정지 기준과 같게). 비교 값: Nav2 `velocity_timeout` 기본 1.0s, Collision Monitor `source_timeout` 기본 2.0s ([Nav2 소스](https://api.nav2.org/nav2-jazzy/html/source_8cpp_source.html)) | 값 [팀]. 웹에 같은 용도의 표준값은 없음 → 실험 2 |
| `lost_recovery_timeout_sec` | 10.0 | Nav2 Spin BT 노드 `time_allowance` 기본 **10.0s** (복구 동작 1회의 제한시간) ([Nav2 Spin BT](https://docs.nav2.org/configuration/packages/bt-plugins/actions/Spin.html)), [팀] "10초 내 재포착률 ≥ 80%" | **[웹]** 복구 동작 제한시간 기본값과 같음 → 실험 3으로 확인 |
| `webcam_stale_sec` | 1.0 | Nav2 Velocity Smoother `velocity_timeout` 기본 **1.0s** (입력이 이 시간 끊기면 0 속도) ([Nav2 문서](https://docs.nav2.org/configuration/packages/configuring-velocity-smoother.html)), [팀] "영상 끊김 1초" | **[웹]** 같은 "입력 끊김" 기준 |
| `max_search_failures` | 3 | [팀] | [팀] → 실험 4 |
| `max_dock_tries` | 3 | [팀] | [팀] → 실험 5에서 확인 |
| `max_undock_tries` | 2 | [팀] "1회 재시도". 단, Create 3 공식 문서: **이미 언도킹 상태면 Undock 액션은 실패함** ([Create 3 Docking](https://iroboteducation.github.io/create3_docs/api/docking)) | [팀] + 주의사항 (아래 4장) |
| `dock_front_x`, `dock_front_y` | 0.0, 0.0 | [팀] 언도킹 위치 = map (0,0). Create 3 문서: **도크에서 너무 멀면 Dock 액션 실패** ([Create 3 Docking](https://iroboteducation.github.io/create3_docs/api/docking)) | [팀] + [웹] 제약 → 실험 5 |
| `dock_front_yaw` | π | Create 3 문서: **언도킹 = 뒤로 빠진 뒤 180° 회전** ([Create 3 Docking](https://iroboteducation.github.io/create3_docs/api/docking)). 언도킹 직후 자세를 map (0,0, yaw=0)으로 두면 도크 방향은 yaw = π | **[웹]** 근거 확보 (기존 [임의]에서 변경). 실험 5 1단계로 확인 |
| `is_docked` 입력 | – | `DockStatus.msg` = `header`, `bool dock_visible`, `bool is_docked` ([irobot_create_msgs](https://raw.githubusercontent.com/iRobotEducation/irobot_create_msgs/rolling/msg/DockStatus.msg)) | **[웹]** 필드 이름 확인 |
| `mission_timeout_sec` | 180.0 | 없음 | [임의] → 실험 4 |
| SEARCH/LOST goal yaw | 0 | 도착 후 360° Spin을 하니 방향 무관 | [임의] → 실험 4에서 시간 손실 확인 |
| `tick_hz` | 10 | 인식 10 FPS·제어 10Hz와 맞춤 ([팀]) | [팀] |
| nav_result 문자열 | SUCCEEDED / FAILED / CANCELED | Nav2/ROS 2 액션 결과 상태 이름과 같게 ([Nav2 Spin Action](https://api.nav2.org/actions/jazzy/spin.html)) | [결정] |

### D(amr_controller_node)와 맞춰야 할 약속
1. `CANCEL`을 받으면 Nav2/Spin을 취소하고 `CANCELED`를 보냄. **취소할 것이 없어도** 보냄
2. `SEARCH`에서 이동에 성공하면 바로 360° Spin을 시작하고, 끝나면 `SUCCEEDED`
3. 같은 상태 문자열을 다시 받아도 새 지시로 처리 (`UNDOCK`, `DOCK` 재시도)
4. goal은 state보다 먼저 발행됨
5. **`/mission/state`, `/mission/goal` 구독도 TRANSIENT_LOCAL로 해야 함.** ROS 2 문서상 transient local publisher + volatile subscriber 조합이면 새 메시지만 받으므로, 늦게 뜬 D는 마지막 지시를 못 받음 ([ROS 2 QoS 호환표](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html))

---

## 3. 실험계획 (DOE)

### 3.0 공통 방법과 출처
| 원칙 | 내용 | 출처 |
| :--- | :--- | :--- |
| 완전요인 설계 | 요인의 모든 수준 조합을 시험해 주효과와 교호작용을 혼동 없이 구함 | [NIST e-Handbook 5.3.3](https://itl.nist.gov/div898/handbook/pri/section3/pri3.htm) |
| 블록화·무작위화 | "막을 수 있는 건 블록으로, 못 막는 건 무작위로". 배터리 잔량·시간대(조명)는 블록, 실험 순서는 무작위 | [NIST 5.3.3.2](https://itl.nist.gov/div898/handbook/pri/section3/pri332.htm), [NIST 블록화](https://itl.nist.gov/div898/handbook/pri/section3/pri3333.htm) |
| 성공률 반복 수 | 실패 0회 / n회면 실패율 95% 상한 ≈ 3/n ("3의 법칙"). 성공률 ≥ 90% 주장 → 실패 0회로 30회 | [Rule of three (Hanley & Lippman-Hand, JAMA 1983)](https://en.wikipedia.org/wiki/Rule_of_three_(statistics)), [Eypasch et al., BMJ 1995](https://pmc.ncbi.nlm.nih.gov/articles/PMC2550668) |
| 시간 분포 분석 | 재포착 실패는 중도절단 데이터 → Kaplan-Meier로 생존곡선 추정 | [Kaplan-Meier 입문 (PMC5045282)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5045282/) |
| 오프라인 재생 | `mission_fsm.py`가 ROS와 분리되어 녹화한 검출 토픽을 시각 순서대로 넣으면 조합별 결과를 바로 얻음 *(재생 스크립트는 아직 없음)* | [팀] |

판정 목표값 중 [팀] 문서에 없는 것은 **[임의]** 초기 목표이며 팀이 확정해야 함.

### 실험 1 — 웹캠 출동 판정 (`webcam_confirm_frames`, `webcam_absent_frames`)
| 항목 | 내용 |
| :--- | :--- |
| 요인 | N ∈ {1, 2, 3, 5, 7, 10} |
| 잡음 요인 | 조명 {밝음, 보통, 어두움, 역광} × 더미 {있음, 없음} |
| 데이터 | ① RC카 없이 더미만 있는 녹화, 조명별 30분 → 헛출동 ② RC카 등장 장면 조명별 20회 → 지연 ③ RC카가 나가는 장면 20회 → 재대기 |
| 설계 | 6 × 4 × 2 완전요인, 재생 실험 |
| 반응변수 | 시간당 헛출동 수, 출동 지연(초), 재대기 지연, 잘못된 재대기 수 |
| 판정 | 헛출동 ≤ 1회/시간 **[임의]**을 만족하는 최소 N. 지연 = N / FPS |
| 참고 | pᴺ은 독립 가정. 실제 오검출은 연속으로 몰려 계산보다 나쁨 (NATO 자료는 이를 Markov 사슬로 모델링) → 실측이 필요한 이유 |

### 실험 2 — 로봇 고정·소실 판정 (`robot_confirm_frames` × `target_lost_timeout_sec`)
| 항목 | 내용 |
| :--- | :--- |
| 요인 A | N_robot ∈ {1, 2, 3, 5} (3 = SORT/DeepSORT 기본값) |
| 요인 B | 소실 시간 ∈ {0.3, 0.5, 0.8, 1.2} s |
| 잡음 요인 | RC카 속도 {0.1, 0.2, 0.4} m/s, 가림 {없음, 1초, 3초} |
| 데이터 | 추적 중 `/rc_car/detection_2d` 녹화, 조건당 20회. 실제 소실 순간은 영상으로 수동 표시 |
| 설계 | 4 × 4 완전요인 (교호작용 확인), 재생 실험 |
| 반응변수 | 더미 오고정 수, 차가 보이는데 LOST에 들어간 횟수/분, 실제 소실→LOST 지연 |
| 제약 | D의 안전 정지(0.5초)와 값이 달라지면 D와 합의 후 채택 |
| 판정 | 오고정 0회 중 불필요 LOST가 가장 적은 조합 |

### 실험 3 — 소실 복구 제한시간 (`lost_recovery_timeout_sec`)
| 항목 | 내용 |
| :--- | :--- |
| 방법 | 제한시간을 30초로 넉넉히 두고, 가림 {1, 3, 5초} × 방향 {정면, 측면} 조건마다 20회 실로봇 시험 |
| 반응변수 | 소실→재포착 시간 (실패는 중도절단) |
| 분석 | Kaplan-Meier 곡선에서 재포착 확률 90% 지점을 제한시간으로 |
| 판정 | [팀] 목표 "10초 내 재포착률 ≥ 80%"와 Nav2 기본 10초와 비교해 늘리거나 줄임 |

### 실험 4 — 재시도 횟수·임무 제한시간 (`max_search_failures`, `mission_timeout_sec`)
| 항목 | 내용 |
| :--- | :--- |
| 방법 | 제한을 풀고(실패 10회, 600초) 통합 시험 30회. 출발·RC카 위치는 맵 3×3 구역에서 무작위 |
| 측정 | 1회 탐색 성공 확률 q, 성공 임무 소요 시간 분포, goal yaw=0 때문에 쓴 회전 시간 |
| 분석 | k회 안 성공 확률 = 1 − (1 − q)ᵏ ≥ 95% **[임의]**인 최소 k. 제한시간 = 성공 임무 시간의 95 백분위 + 20% **[임의]** |
| 예 | q = 0.7 → k = 3에서 97.3% (팀 값 유지). q = 0.5 → k = 5 |

### 실험 5 — 도크 앞 위치 (`dock_front_x/y/yaw`)
| 항목 | 내용 |
| :--- | :--- |
| 1단계 | 언도킹 직후 `/amcl_pose` 10회 기록 → 180° 회전 후 자세가 yaw=0인지 확인 (Create 3 문서 기준이면 도크 방향 = π) |
| 요인 | 도크 앞 거리 {0.3, 0.5, 0.7} m × yaw 오차 {−10°, 0°, +10°} |
| 설계 | 3 × 3 완전요인, 조건당 10회, 무작위 순서 |
| 반응변수 | `dock_visible` 비율, 도킹 성공률, 소요 시간 |
| 판정 | [팀] "도킹 성공률 ≥ 95%" + yaw 오차에 가장 둔감한 거리. 95%를 주장하려면 3의 법칙상 실패 0회로 약 60회 필요 → 최종 후보만 추가 반복 |

### 실험 순서
1 → 2 (녹화만 있으면 가능) → 5 → 3 → 4

---

## 4. 웹 확인 중 발견한 문제 (팀 문서·코드와 다름)

| 항목 | 팀 문서/코드 | 공식 자료 | 영향 |
| :--- | :--- | :--- | :--- |
| TurtleBot4 최고 속도 | HTML 0.306 m/s | 공식 매뉴얼 **0.31 m/s** (safety 켬), 0.46 m/s (override) ([TB4 매뉴얼](https://turtlebot.github.io/turtlebot4-user-manual/mechanical/payloads.html)). 0.306은 언론 기사 수치 ([The Robot Report](https://www.therobotreport.com/turtlebot-4-re-designed-ground-up-ros-2/)) | D 담당. 사실상 같은 값 |
| OAK-D Pro 최소 Depth | HTML "D > Depth 최소 거리" (값 없음) | 기본 **약 80cm** (800P), extended disparity 시 약 40cm (400P 약 20cm) ([Luxonis OAK-D Pro](https://docs.luxonis.com/hardware/products/OAK-D%20Pro), [Configuring Stereo Depth](https://docs.luxonis.com/hardware/platform/depth/configuring-stereo-depth)) | B·D 담당. 유지 거리 D를 1.0m 이하로 잡으면 extended disparity가 필요함 |
| 언도킹 재시도 | 코드: 실패하면 `UNDOCK` 재발행 | Create 3: 이미 언도킹 상태면 Undock 실패 | 언도킹이 실제로는 됐는데 FAILED가 오면 재시도도 실패 → STOP. 코드 수정 필요 여부 결정 대기 |
| Nav2 도착 허용오차 | HTML 0.25m | Nav2 예제 기본값 0.25m. 단 TurtleBot4 설정은 버전마다 다를 수 있음 (예제 중 0.9m도 있음) | D 담당. 로봇의 `nav2.yaml`에서 직접 확인 |
