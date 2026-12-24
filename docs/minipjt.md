# ROKEY 미니프로젝트 최적 통합 설계 (사전 지도 + YOLO 트래킹 + 벡터 예측)

4개 팀(`a2_mini`, `b-1_mini_project`, `rokey_c3_mini`, `Intel1_mini_proj`)의 코드를 비교했을 때, **사전 지도 + YOLO 트래킹(`model.track()`) + `map` 이동 벡터 예측** 조건에서 각 팀의 장점만 결합한 가장 안정적인 설계 구조입니다.

---

## 1. 각 프로젝트에서 가져올 핵심 장점

- **`sungyu-sung/a2_mini`**
  - **네트워크 지연 제거 3종 세트**: `CompressedImage` + `QoS depth=1` + UDP 수신 버퍼 확대
  - **스텝 회전 탐색**: 움직이며 찍지 않고 `정지 관찰 ↔ 30° 회전`으로 흔들림·오탐 방지
- **`lhm3185/b-1_mini_project`**
  - **완결된 미션 상태 머신**: `출동 → 탐색 → 추종 → 종료/타임아웃 시 자동 복귀 및 Dock`
  - `interface_pkg`로 메시지/서비스 정의를 깔끔하게 분리
- **`seokhwan01/rokey_c3_mini`**
  - **YOLO `.track(persist=True)`**: `car`와 `dummy`/배경이 겹칠 때 고유 ID(`track_id`) 유지
  - **카메라 행렬(`K`) + Depth 역투영 + `tf2` `map` 변환 → Nav2 추종**: 장애물을 회피하면서 차량 앞 `0.7m` 지점으로 접근

---

## 2. 최적의 통합 파이프라인 (다중 웨이포인트 + 벡터 예측 포함)

```text
[1. WAIT_WEBCAM] (고정 웹캠 - a2_mini / b-1 방식)
   고정 웹캠 YOLO(.track 또는 5프레임 연속 hit)로 RC카 감지
   → 알림음 + Undock + 사전 지도(map.yaml) 위 1번 감시포인트(WP1)로 Nav2 이동

[2. STEP_SEARCH] (감시포인트 도착 후 - a2_mini 방식)
   Nav2 정지 → OAK-D 카메라로 '정지 관찰 ↔ 30° 스텝 회전' 360° 탐색
   ├─ 발견 시: Target ID 고정 → [3. TRACK_&_APPROACH]
   └─ 360° 실패 시:
        ├─ 남은 웨이포인트(WP2, WP3...) 있음 → [NEXT_WAYPOINT] 다음 지점으로 Nav2 이동
        │    (※ 이동 중에도 OAK-D YOLO 상시 감시 → 발견 시 즉시 Nav2 취소 후 TRACK_&_APPROACH)
        └─ 모든 지점 탐색 완료(또는 시간 초과) → 실패 비프음 → [5. RETURN_&_DOCK]

[3. TRACK_&_APPROACH] (YOLO 트래킹 + 벡터 기록 + Nav2 추종 - c3_mini 확장)
   - 인식: OAK-D + model.track(persist=True)로 동일 타겟 track_id 유지
   - 좌표 & 벡터: Depth + camera_info(K) 역투영 → tf2로 map 좌표 (x, y) 변환
                  최근 0.5~1초간 (x, y, t) 이력 저장 및 속도 벡터 (vx, vy) 계산
   - 주행: RC카 앞 0.6~0.7m 지점을 Nav2 목표(NavigateToPose)로 전송 (장애물 회피)
   - 스팸 방지: 타겟 위치가 0.2m 이상 변했을 때만 목표 갱신

[4. LOST_RECOVERY] (트래킹 이탈 시 - 벡터 기반 예측 복구)
   - 예측 이동(Vector Coasting):
     유효 속력(|v| >= 0.1 m/s)이면 (x_pred, y_pred) = (x_last + vx*ΔT, y_last + vy*ΔT)
     + 목표 시선 방향 yaw = atan2(vy, vx) 계산 (정지 중 가림이면 직전 좌표 사용)
   - 벽/장애물 보정: 사전 지도(Costmap) 확인 후 벽 안쪽이면 직전 위치~예측 선분 위 Free 셀로 Clamp
   - 분기: 이동 중 track_id 재포착 시 → [3. TRACK_&_APPROACH] 복귀
           예측 지점 도착 후에도 미발견 시 → [2. STEP_SEARCH] 복귀 (없으면 다음 웨이포인트 순회)

[5. RETURN_&_DOCK] (미션 완료 / 타임아웃 / 전 구역 탐색 실패 - b-1 방식)
   목표 거리(0.5m) 도달 유지, 종료 서비스(/stop_follow), 시간 초과 또는 전 구역 미발견 시
   → 비프음 후 Nav2로 충전 독 앞 복귀 → Dock
```

---

## 3. 전체 플로우차트

```mermaid
flowchart TD
    START(["시작 (도킹 상태 + 사전 지도 Localization/Nav2 활성)"]) --> WAIT["1. WAIT_WEBCAM: 고정 웹캠 YOLO 감시"]
    WAIT --> W_CHK{"RC카 5프레임 연속 감지?"}
    W_CHK -- "아니오" --> WAIT
    W_CHK -- "예" --> UNDOCK["알림음 + Undock → 1번 감시포인트(WP1) Nav2 이동"]

    UNDOCK --> SEARCH["2. STEP_SEARCH: 제자리 정지 관찰 ↔ 30도 스텝 회전"]
    SEARCH --> S_CHK{"OAK-D YOLO .track()으로 RC카 발견?"}
    S_CHK -- "예 (Target ID 고정)" --> TRACK["3. TRACK_AND_APPROACH: YOLO .track(persist=True)"]
    S_CHK -- "아니오 (360도 실패)" --> WP_CHK{"남은 감시포인트(WP) 있음?"}

    WP_CHK -- "예" --> NEXT_WP["NEXT_WAYPOINT: 다음 감시포인트 Nav2 이동 (이동 중 YOLO 상시 감지)"]
    NEXT_WP -- "도착 (미발견)" --> SEARCH
    NEXT_WP -- "이동 중 발견!" --> TRACK
    WP_CHK -- "아니오 (전 구역 탐색 실패)" --> FAIL["실패 비프음 출력"] --> DOCK

    TRACK --> CALC["Depth + K행렬 역투영 → tf2 map 좌표 (x, y) & 속도 벡터 (vx, vy) 갱신"]
    CALC --> LOST_CHK{"타겟 소실 (Occlusion)?"}

    LOST_CHK -- "아니오" --> DIST_CHK{"거리 0.5m 이내 도달?"}
    DIST_CHK -- "아니오" --> NAV["RC카 앞 0.7m 지점 Nav2 목표 전송 (0.2m 이상 변화 시 갱신)"]
    NAV --> END_CHK{"종료 요청 또는 제한시간 초과?"}
    DIST_CHK -- "예 (정지 유지)" --> END_CHK

    LOST_CHK -- "예" --> COAST["4. LOST_RECOVERY: (vx, vy) 벡터로 ΔT초 뒤 예측 좌표 + yaw 계산 (Costmap 벽 보정) 후 이동"]
    COAST --> RE_CHK{"재포착 성공?"}
    RE_CHK -- "예" --> TRACK
    RE_CHK -- "아니오" --> SEARCH

    END_CHK -- "아니오" --> TRACK
    END_CHK -- "예" --> DOCK["5. RETURN_AND_DOCK: 충전 독 앞 Nav2 복귀 → Dock"] --> FINISH(["대기 상태 복귀"])
```

- **draw.io 파일**: `minipjt.drawio`

---

## 4. 합칠 때 꼭 챙겨야 할 실전 포인트 4가지

1. **YOLO 트래킹과 벡터 예측의 역할 분리**
   - `YOLO .track(persist=True)`는 **화면 안**에서 동일 타겟(`track_id`)을 유지해 다른 물체와 섞이지 않게 해줍니다.
   - `ROS 노드`는 그 `track_id`의 **`map` 좌표 이력**을 쌓아 `(vx, vy)`를 계산함으로써, **화면 밖(벽 뒤)**으로 사라졌을 때 도주 방향을 예측합니다.
2. **QoS와 이미지 타입 통일**
   - `rokey_c3_mini`처럼 Nav2 추종을 돌릴 때도, 카메라 구독은 반드시 `a2_mini`처럼 **`CompressedImage` + `KEEP_LAST(depth=1)`**로 받아야 영상 지연 때문에 로봇이 헛도는 현상이 사라집니다.
3. **`cmd_vel` 충돌 방지**
   - `STEP_SEARCH`에서는 로봇이 직접 `cmd_vel`을 쏴서 `30°`씩 돌고, `NEXT_WAYPOINT`·`TRACK_&_APPROACH`·`LOST_RECOVERY`에서는 Nav2가 `cmd_vel`을 제어합니다. 상태 전환 시 Nav2 goal 취소 / 회전 정지를 명확히 끊어줘야 합니다.
4. **Costmap 장애물 예외 처리 & 예측 좌표 보정**
   - 추종 시 RC카 자체가 장애물로 잡혀 목표가 거부될 수 있으므로 `inflation_radius`를 약간 줄이거나 `goal_tolerance`를 여유 있게(예: `0.25~0.3m`) 둡니다.
   - 벡터 예측 좌표 `(x_pred, y_pred)`가 벽 안쪽을 가리키면 반드시 Costmap 기준 가장 가까운 Free 셀로 보정(Clamp)한 뒤 Nav2에 넘겨야 합니다.
