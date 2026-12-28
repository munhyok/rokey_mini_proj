#!/usr/bin/env bash
set -e

WS_DIR="/home/ubuntu/rokey_ws"
BAG_ROOT="${WS_DIR}/bags"
mkdir -p "${BAG_ROOT}"

# Load ROS 2 & workspace environment (required for car_tracker_msgs)
if [ -f /opt/ros/jazzy/setup.bash ]; then
  set +u
  source /opt/ros/jazzy/setup.bash
  set -u
fi
if [ -f /etc/turtlebot4_discovery/setup.bash ]; then
  set +u
  source /etc/turtlebot4_discovery/setup.bash
  set -u
fi
if [ -f "${WS_DIR}/install/setup.bash" ]; then
  set +u
  source "${WS_DIR}/install/setup.bash"
  set -u
fi

MODE="light"
if [ "${1:-}" = "--cam" ]; then
  MODE="cam"
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${BAG_ROOT}/mission_${MODE}_${STAMP}"

TOPICS=(
  /mission/state
  /webcam/car_detected
  /rc_car/webcam_point
  /rc_car/detection
  /rc_car/dummy_detection
  /robot4/amcl_pose
  /robot4/cmd_vel
  /robot4/hazard_detection
  /robot4/dock_status
  /robot4/scan
)

if [ "${MODE}" = "cam" ]; then
  TOPICS+=(
    /car_tracker/debug_image/compressed
    /webcam/image/compressed
    /robot4/oakd/rgb/image_raw/compressed
  )
fi

echo "Recording (${MODE} mode) -> ${OUT_DIR}"
echo "Press Ctrl+C to stop recording."
exec ros2 bag record -o "${OUT_DIR}" "${TOPICS[@]}"
