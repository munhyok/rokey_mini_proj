"""mission_manager_node의 판단 로직 (ROS 없이 시험 가능하도록 분리).

흐름 요약 (FF_flowchart_node.html 순서도 기준)
    WAIT_WEBCAM ─(웹캠 rc_car 5프레임 연속)─┬─ 도킹 중 → UNDOCK ─(성공)─┐
                                             └─ 도킹 아님 ─────────────────┴→ SEARCH
    SEARCH: Nav2 이동(NAV) → 성공 시 D가 360° Spin(SPIN)
            └ 이동·회전 중 로봇 rc_car 3프레임 연속 → CANCEL ─(D가 취소 완료)→ TRACK_AND_APPROACH
    TRACK_AND_APPROACH ─(0.5초 미검출)→ LOST_RECOVERY ─(3프레임 재포착)→ CANCEL → TRACK...
    LOST_RECOVERY: 칼만 예측 위치로 이동, 예측이 0.5m 넘게 바뀌면 목표 갱신
    실패(이동 실패 / 한 바퀴 못 찾음 / 복구 10초 초과) → 실패 +1 → 3회 이상이면 DOCK, 아니면 SEARCH 재시도
    DOCK 완료 또는 STOP → 재대기(rearm): 웹캠에서 차가 사라지거나 재시작 요청 → WAIT_WEBCAM

이 클래스는 시각(now)을 인자로 받기만 하고 ROS 시계·토픽을 모른다.
노드(mission_manager_node.py)가 메시지를 받아 on_* 메서드를 부르고,
바뀐 state / goal 을 읽어서 발행한다.
"""

import math

# ---------- /mission/state 로 발행하는 상태 이름 (MD 문서 + CANCEL 추가) ----------
WAIT_WEBCAM = 'WAIT_WEBCAM'                # 고정 웹캠으로 RC카 출현 감시
UNDOCK = 'UNDOCK'                          # D에게 언도킹 지시
SEARCH = 'SEARCH'                          # 웹캠 좌표로 Nav2 이동 후 제자리 360° 탐색
CANCEL = 'CANCEL'                          # D에게 Nav2/Spin 취소 요청 (취소 완료를 기다림)
TRACK_AND_APPROACH = 'TRACK_AND_APPROACH'  # D가 cmd_vel 로 직접 추적
LOST_RECOVERY = 'LOST_RECOVERY'            # 예측 위치(없으면 마지막 위치)로 이동하며 재포착 시도
DOCK = 'DOCK'                              # 도크 앞 이동 → 도킹
STOP = 'STOP'                              # 종료 요청·제한시간 초과·반복 실패 → 그 자리 정지

# ---------- /mission/nav_result 로 D가 보내는 결과 ----------
SUCCEEDED = 'SUCCEEDED'
FAILED = 'FAILED'
CANCELED = 'CANCELED'

# 노드가 같은 이름의 ROS 파라미터로 선언함. 값의 출처는 PARAMETERS_AND_DOE.md 참고
DEFAULTS = {
    'webcam_confirm_frames': 5,        # 웹캠 rc_car 연속 프레임 수 → 출동
    'webcam_absent_frames': 5,         # 웹캠 미검출 연속 프레임 수 → 재대기
    'detect_while_moving': True,       # SEARCH 의 Nav2 이동 중에 발견해도 바로 추적 (False = 회전 중에만)
    'robot_confirm_frames': 3,         # 로봇 rc_car 연속 프레임 수 → 추적 고정 / 재포착
    'max_search_failures': 3,          # 탐색 실패 누적 몇 회면 도킹 복귀
    'mission_timeout_sec': 180.0,      # 출동부터 임무 전체 제한시간
    'target_lost_timeout_sec': 0.5,    # 추적 중 이 시간 동안 못 보면 소실
    'lost_recovery_timeout_sec': 10.0, # LOST_RECOVERY 시간 제한
    'chase_update_m': 0.5,             # 복구 중 예측 위치가 이만큼 바뀌면 이동 목표 갱신
    'chase_update_sec': 2.0,           # 목표 갱신 최소 간격 (너무 잦으면 이동이 계속 취소됨)
    'webcam_stale_sec': 1.0,           # 웹캠 메시지가 이 시간 끊기면 연속 카운트 초기화
    'max_undock_tries': 2,             # 언도킹 시도 총횟수 (1회 재시도)
    'max_dock_tries': 3,               # 도킹 시도 총횟수
    'dock_front_x': 0.0,               # 도킹 1단계 Nav2 목표 (map)
    'dock_front_y': 0.0,
    'dock_front_yaw': math.pi,         # 도크를 바라보는 방향 (Create 3 언도킹 = 후진 후 180° 회전)
}

# 임무 제한시간을 검사하는 상태 (UNDOCK·DOCK 은 D의 액션이 끝날 때까지 기다림)
MISSION_STATES = (SEARCH, CANCEL, TRACK_AND_APPROACH, LOST_RECOVERY)


class MissionFsm:
    """순서도(FF_flowchart_node.html)의 C 담당 판단을 그대로 옮긴 상태 머신."""

    def __init__(self, **params):
        self.p = {**DEFAULTS, **params}  # 넘겨준 값만 기본값을 덮어씀
        self.state = WAIT_WEBCAM
        self.state_dirty = True  # 같은 상태라도 다시 지시해야 할 때 재발행
        self.goal = None  # 발행할 (x, y, yaw), 발행 후 노드가 None으로 비움

        # 외부에서 받은 최신 값
        self.is_docked = None      # None = 아직 dock_status를 못 받음 → 출동 보류
        self.webcam_point = None   # 웹캠 bbox → map 좌표 (B가 유효한 것만 보냄)
        self.target_point = None   # 추적 중 마지막 유효 map 좌표 (소실 복구용)
        self.predicted = None      # (x, y, 받은 시각): 칼만 필터가 예측한 현재 위치
        self.goal_time = 0.0       # 소실 복구 목표를 마지막으로 준 시각
        self.chase_goal = None     # 소실 복구에서 마지막으로 준 목표

        # 연속 프레임 카운터
        self.webcam_hits = 0       # 웹캠 rc_car 연속 검출 수
        self.webcam_misses = 0     # 웹캠 연속 미검출 수 (재대기 판정)
        self.last_webcam_time = None
        self.robot_hits = 0        # 로봇 카메라 rc_car 연속 검출 수
        self.last_robot_seen = 0.0 # 로봇이 마지막으로 rc_car를 본 시각 (소실 판정)

        # 임무 진행 정보
        self.search_phase = 'NAV'  # SEARCH 안의 단계: 'NAV' 이동 중 / 'SPIN' 360° 회전 중
        self.fail_count = 0        # 탐색 실패 누적 횟수
        self.mission_start = 0.0   # 임무 타이머 시작 시각
        self.lost_start = 0.0      # LOST_RECOVERY 진입 시각
        self.undock_tries = 0
        self.dock_tries = 0
        self.rearm = False  # 도킹 완료 또는 정지 후 재대기 조건 확인 중

    def _set(self, state):
        """상태를 바꾸고 노드가 /mission/state 를 다시 발행하게 표시."""
        self.state = state
        self.state_dirty = True

    # ---------- 입력: 노드의 구독 콜백이 부름 ----------
    def on_webcam(self, has_rc_car, now):
        """/webcam/detections 한 프레임. 미검출 프레임도 빈 배열로 들어옴."""
        self.last_webcam_time = now
        # 연속 카운트: 한 번이라도 끊기면 0부터 다시
        self.webcam_hits = self.webcam_hits + 1 if has_rc_car else 0
        self.webcam_misses = 0 if has_rc_car else self.webcam_misses + 1
        if self.rearm:
            # 순서도 rearm: RC카가 웹캠에서 사라지면 다시 감시 시작
            if self.webcam_misses >= self.p['webcam_absent_frames']:
                self._wait()
            return
        if self.state == WAIT_WEBCAM:
            self._try_start(now)

    def on_robot(self, has_rc_car, now):
        """/rc_car/detection_2d 한 프레임 (로봇 OAK-D)."""
        if has_rc_car:
            self.last_robot_seen = now
        self.robot_hits = self.robot_hits + 1 if has_rc_car else 0
        if self.robot_hits < self.p['robot_confirm_frames']:
            return
        # 3프레임 연속: 탐색 중 발견 또는 소실 복구 중 재포착 → 먼저 D에게 취소 요청
        searching = self.state == SEARCH and (
            self.search_phase == 'SPIN' or self.p['detect_while_moving'])
        if searching or self.state == LOST_RECOVERY:
            self._set(CANCEL)

    def on_dock_status(self, is_docked, now):
        """/robot4/dock_status 의 is_docked."""
        self.is_docked = is_docked
        if self.state == WAIT_WEBCAM:
            self._try_start(now)  # 5프레임을 채운 뒤 도킹 상태가 늦게 와도 출발
        elif self.state == DOCK and not self.rearm and is_docked:
            self.rearm = True  # D의 결과보다 도킹 상태가 먼저 와도 완료로 봄

    def on_webcam_point(self, x, y):
        self.webcam_point = (x, y)

    def on_target_point(self, x, y):
        self.target_point = (x, y)

    def on_predicted_point(self, x, y, now):
        """RC카의 현재 예상 위치. 복구 중에 크게 바뀌면 그쪽으로 다시 보낸다."""
        self.predicted = (x, y, now)
        if (self.state == LOST_RECOVERY
                and now - self.goal_time >= self.p['chase_update_sec']
                and math.dist((x, y), self.chase_goal) >= self.p['chase_update_m']):
            self._chase((x, y), now)

    def on_nav_result(self, result, now):
        """/mission/nav_result: 지금 상태에서 D가 실행한 동작의 결과로 해석."""
        s = self.state
        if s == UNDOCK:
            if result == SUCCEEDED:
                self._start_mission(now)
            elif result == FAILED:
                if self.undock_tries < self.p['max_undock_tries']:
                    self.undock_tries += 1
                    self._set(UNDOCK)  # 같은 상태 재발행 = 재시도 지시
                else:
                    self._set(STOP)
                    self.rearm = True
        elif s == SEARCH:
            if result == FAILED:
                self._retry()  # 이동 또는 Spin 실패
            elif result == SUCCEEDED:
                if self.search_phase == 'NAV':
                    self.search_phase = 'SPIN'  # D가 이동 성공 후 자동으로 360° Spin
                    self.robot_hits = 0  # 회전을 시작하면 새로 셈
                else:
                    self._retry()  # 한 바퀴 다 돌았는데 못 찾음
            # CANCELED: 새 goal로 바꿀 때 D가 이전 목표를 취소한 결과 → 무시
        elif s == CANCEL:
            # 어떤 결과든 Nav2/Spin이 끝났다는 뜻 → 직접 속도 제어로 넘김
            self.last_robot_seen = now  # 소실 판정은 추적 시작 시점부터 셈
            self._set(TRACK_AND_APPROACH)
        elif s == LOST_RECOVERY:
            if result == FAILED:
                self._retry()
            # SUCCEEDED: 예상 위치에 도착(D가 이어서 360° 회전) → 제한시간 안에 재포착을 계속 기다림
        elif s == DOCK and not self.rearm:
            if result == SUCCEEDED:
                self.rearm = True
            elif result == FAILED:
                if self.dock_tries < self.p['max_dock_tries']:
                    self.dock_tries += 1
                    self._go_dock_front()  # 도크 앞 이동부터 다시
                else:
                    self._set(STOP)
                    self.rearm = True

    def stop(self):
        """/mission/stop: 어느 상태에서든 즉시 정지."""
        self._set(STOP)
        self.rearm = True

    def restart(self):
        """/mission/restart: 도킹 완료·정지 후 재대기 중일 때만 받음 (임무 중 거부)."""
        if not self.rearm:
            return False
        self._wait()
        return True

    def tick(self, now):
        """노드 타이머(기본 10Hz)가 부름: 시간으로 판단하는 조건만 검사."""
        s = self.state
        # 웹캠이 끊기면 이전 연속 카운트를 믿지 않음
        if s == WAIT_WEBCAM and self.last_webcam_time is not None:
            if now - self.last_webcam_time > self.p['webcam_stale_sec']:
                self.webcam_hits = 0
        # 순서도 dend: 제한시간 초과 → 정지
        if s in MISSION_STATES and now - self.mission_start > self.p['mission_timeout_sec']:
            self.stop()
            return
        if s == TRACK_AND_APPROACH:
            # 순서도 dlost: 일정 시간 못 보면 소실 → 마지막 유효 위치로 복구
            if now - self.last_robot_seen > self.p['target_lost_timeout_sec']:
                self.lost_start = now
                self.robot_hits = 0
                # 예측 위치가 우선, 없으면 마지막으로 본 위치
                point = self._fresh_prediction(now) or self.target_point
                if point is None:
                    self._retry()  # 돌아갈 위치가 없으면 실패로 처리
                    return
                self._chase(point, now)
        elif s == LOST_RECOVERY:
            # 순서도 dre 아니오: 제한시간 안에 재포착 못 함
            if now - self.lost_start > self.p['lost_recovery_timeout_sec']:
                self._retry()

    # ---------- 내부 전환 ----------
    def _fresh_prediction(self, now):
        """1초 안에 받은 예측 위치. 없으면 None."""
        if self.predicted is None or now - self.predicted[2] > 1.0:
            return None
        return self.predicted[:2]

    def _chase(self, point, now):
        """놓친 RC카의 (예상) 위치로 이동 지시. 복구 제한시간은 처음 놓친 때부터 센다."""
        self.goal_time = now
        self.chase_goal = point
        self.goal = (*point, 0.0)
        self._set(LOST_RECOVERY)

    def _wait(self):
        """재대기: 카운터를 비우고 WAIT_WEBCAM."""
        self.rearm = False
        self.webcam_hits = 0
        self.webcam_misses = 0
        self._set(WAIT_WEBCAM)

    def _try_start(self, now):
        """순서도 d1 + ddock: 5프레임 연속이고 도킹 상태를 알 때만 출발."""
        if self.webcam_hits < self.p['webcam_confirm_frames'] or self.is_docked is None:
            return
        if self.is_docked:
            self.undock_tries = 1
            self._set(UNDOCK)
        else:
            self._start_mission(now)

    def _start_mission(self, now):
        """순서도 reset: 임무 타이머 시작, 실패 횟수 0."""
        self.mission_start = now
        self.fail_count = 0
        self._search()

    def _search(self):
        """순서도 coord → move: 웹캠 최신 좌표(없으면 마지막 추적 위치)로 이동 지시."""
        point = self.webcam_point or self.target_point
        if point is None:
            self._wait()  # 갈 곳이 없으면 다시 감시
            return
        self.goal = (*point, 0.0)  # yaw 0: 도착 후 360° 돌기 때문에 방향은 무관
        self.search_phase = 'NAV'
        self.robot_hits = 0
        self._set(SEARCH)

    def _retry(self):
        """순서도 retry → dretry: 실패 +1, 3회 이상이면 도킹, 아니면 다시 탐색."""
        self.fail_count += 1
        if self.fail_count >= self.p['max_search_failures']:
            self.dock_tries = 1
            self._go_dock_front()
        else:
            self._search()

    def _go_dock_front(self):
        """도킹 1단계 목표(도크 앞)를 주고 DOCK. 도크 확인·도킹 2단계는 D가 함."""
        self.goal = (self.p['dock_front_x'], self.p['dock_front_y'], self.p['dock_front_yaw'])
        self._set(DOCK)
