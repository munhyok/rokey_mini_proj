"""Pure-Python following velocity controller and anti-blur step-rotate search controller."""

import math
from typing import Tuple


def compute_follow_cmd(
    target_x_m: float,
    target_z_m: float,
    desired_distance_m: float = 0.60,
    distance_deadband_m: float = 0.06,
    lateral_deadband_m: float = 0.02,
    kp_linear: float = 0.75,
    kp_angular: float = 1.80,
    max_linear_x: float = 0.30,
    max_angular_z: float = 1.10,
) -> Tuple[float, float]:
    """Compute (linear_x, angular_z) from camera-frame (X right, Z forward).

    Enforces no-reverse safety rule: linear_x >= 0.0 always.
    """
    dist_err = float(target_z_m) - float(desired_distance_m)
    eff_dist_err = max(0.0, dist_err - float(distance_deadband_m))
    linear_x = min(max_linear_x, kp_linear * eff_dist_err)

    # In camera optical frame, +X is right -> robot must turn right (negative angular.z).
    z_safe = max(0.25, float(target_z_m))
    angle_err = math.atan2(float(target_x_m), z_safe)
    deadband_rad = math.atan2(float(lateral_deadband_m), z_safe)
    eff_angle = max(0.0, abs(angle_err) - deadband_rad)
    if eff_angle == 0.0:
        angular_z = 0.0
    else:
        signed_eff = eff_angle if angle_err > 0.0 else -eff_angle
        raw_w = -kp_angular * signed_eff
        angular_z = max(-max_angular_z, min(max_angular_z, raw_w))

    return (float(linear_x), float(angular_z))


def smooth_velocity(
    target_vx: float,
    target_wz: float,
    prev_vx: float,
    prev_wz: float,
    alpha: float = 0.25,
) -> Tuple[float, float]:
    """Exponential moving average filter for jerk-free velocity transitions."""
    a = max(0.0, min(1.0, float(alpha)))
    vx = a * float(target_vx) + (1.0 - a) * float(prev_vx)
    wz = a * float(target_wz) + (1.0 - a) * float(prev_wz)
    return (max(0.0, vx), wz)


class StepSearchController:
    """Anti-blur OBSERVE <-> 30-degree ROTATE controller (inspired by a2_mini dori_search_car)."""

    def __init__(
        self,
        step_angle_deg: float = 30.0,
        spin_speed_rad_s: float = 0.60,
        observe_sec: float = 0.80,
        max_steps: int = 12,
    ) -> None:
        self.step_angle_rad = math.radians(step_angle_deg)
        self.spin_speed = abs(float(spin_speed_rad_s))
        self.rotate_duration = self.step_angle_rad / max(0.1, self.spin_speed)
        self.observe_sec = float(observe_sec)
        self.max_steps = int(max_steps)
        self.reset()

    def reset(self, spin_dir: int = -1) -> None:
        self.phase = 'OBSERVE'
        self.phase_elapsed = 0.0
        self.steps_done = 0
        self.spin_dir = 1 if spin_dir > 0 else -1

    def step(self, dt: float) -> Tuple[float, bool]:
        """Advance search controller by dt seconds.

        Returns:
            (angular_z_cmd, cycle_failed)
        """
        self.phase_elapsed += max(0.0, float(dt))

        if self.phase == 'OBSERVE':
            if self.phase_elapsed >= self.observe_sec:
                if self.steps_done >= self.max_steps:
                    self.reset()
                    return (0.0, True)
                self.phase = 'ROTATE'
                self.phase_elapsed = 0.0
            return (0.0, False)

        # ROTATE phase
        if self.phase_elapsed >= self.rotate_duration:
            self.steps_done += 1
            self.phase = 'OBSERVE'
            self.phase_elapsed = 0.0
            return (0.0, False)

        return (self.spin_dir * self.spin_speed, False)
