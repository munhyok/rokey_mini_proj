"""Pure-Python mission state machine implementing the solo TurtleBot4 flowchart."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class MissionState(str, Enum):
    WAIT_WEBCAM = 'WAIT_WEBCAM'
    UNDOCK = 'UNDOCK'
    NAV_TO_GOAL = 'NAV_TO_GOAL'
    SEARCH = 'SEARCH'
    FOLLOW = 'FOLLOW'
    RETURN_AND_DOCK = 'RETURN_AND_DOCK'
    STOP = 'STOP'


@dataclass
class MissionConfig:
    webcam_trigger_frames: int = 5
    amr_confirm_frames: int = 3
    max_search_failures: int = 3
    follow_timeout_sec: float = 600.0
    lost_timeout_sec: float = 3.0


class MissionStateMachine:
    """Deterministic FSM for WAIT_WEBCAM -> UNDOCK -> NAV_TO_GOAL -> SEARCH -> FOLLOW -> RETURN_AND_DOCK."""

    def __init__(self, config: Optional[MissionConfig] = None) -> None:
        self.cfg = config or MissionConfig()
        self.state: MissionState = MissionState.WAIT_WEBCAM
        self.webcam_streak: int = 0
        self.amr_streak: int = 0
        self.search_failures: int = 0
        self.follow_start_sec: Optional[float] = None
        self.last_amr_seen_sec: Optional[float] = None

    def on_webcam_detection(self, detected: bool) -> MissionState:
        if self.state != MissionState.WAIT_WEBCAM:
            return self.state
        self.webcam_streak = self.webcam_streak + 1 if detected else 0
        if self.webcam_streak >= self.cfg.webcam_trigger_frames:
            self.webcam_streak = 0
            self.search_failures = 0
            self.amr_streak = 0
            self.state = MissionState.UNDOCK
        return self.state

    def on_undock_result(self, success: bool) -> MissionState:
        if self.state != MissionState.UNDOCK:
            return self.state
        if success:
            self.state = MissionState.NAV_TO_GOAL
        else:
            self.state = MissionState.RETURN_AND_DOCK
        return self.state

    def on_nav_result(self, success: bool) -> MissionState:
        if self.state == MissionState.NAV_TO_GOAL:
            if success:
                self.amr_streak = 0
                self.state = MissionState.SEARCH
            else:
                self.state = MissionState.RETURN_AND_DOCK
        return self.state

    def on_amr_detection(self, detected: bool, now_sec: float) -> MissionState:
        if self.state in (MissionState.NAV_TO_GOAL, MissionState.SEARCH):
            self.amr_streak = self.amr_streak + 1 if detected else 0
            if self.amr_streak >= self.cfg.amr_confirm_frames:
                self.amr_streak = 0
                self.search_failures = 0
                self.follow_start_sec = now_sec
                self.last_amr_seen_sec = now_sec
                self.state = MissionState.FOLLOW
        elif self.state == MissionState.FOLLOW:
            if detected:
                self.last_amr_seen_sec = now_sec
        return self.state

    def on_search_cycle_failed(self) -> MissionState:
        if self.state != MissionState.SEARCH:
            return self.state
        self.search_failures += 1
        self.amr_streak = 0
        if self.search_failures >= self.cfg.max_search_failures:
            self.state = MissionState.RETURN_AND_DOCK
        return self.state

    def on_dock_result(self, success: bool) -> MissionState:
        if self.state != MissionState.RETURN_AND_DOCK:
            return self.state
        if success:
            self.webcam_streak = 0
            self.amr_streak = 0
            self.search_failures = 0
            self.follow_start_sec = None
            self.last_amr_seen_sec = None
            self.state = MissionState.WAIT_WEBCAM
        else:
            self.state = MissionState.STOP
        return self.state

    def tick(self, now_sec: float) -> MissionState:
        if self.state == MissionState.FOLLOW:
            if (
                self.follow_start_sec is not None
                and (now_sec - self.follow_start_sec) >= self.cfg.follow_timeout_sec
            ):
                self.state = MissionState.RETURN_AND_DOCK
            elif (
                self.last_amr_seen_sec is not None
                and (now_sec - self.last_amr_seen_sec) >= self.cfg.lost_timeout_sec
            ):
                self.amr_streak = 0
                self.state = MissionState.SEARCH
        return self.state

    def request_stop(self) -> MissionState:
        if self.state in (
            MissionState.UNDOCK,
            MissionState.NAV_TO_GOAL,
            MissionState.SEARCH,
            MissionState.FOLLOW,
        ):
            self.state = MissionState.RETURN_AND_DOCK
        elif self.state == MissionState.WAIT_WEBCAM:
            self.state = MissionState.STOP
        return self.state

    def request_restart(self) -> MissionState:
        self.webcam_streak = 0
        self.amr_streak = 0
        self.search_failures = 0
        self.follow_start_sec = None
        self.last_amr_seen_sec = None
        self.state = MissionState.WAIT_WEBCAM
        return self.state
