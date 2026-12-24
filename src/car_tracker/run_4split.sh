#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-webcam}"
WS_SETUP="source /opt/ros/jazzy/setup.bash && source /home/ubuntu/rokey_ws/install/setup.bash"

if ! command -v terminator >/dev/null 2>&1; then
  echo "Error: terminator is not installed. Install with: sudo apt install terminator"
  exit 1
fi

case "$MODE" in
  webcam)
    CMD1="${WS_SETUP} && ros2 run webcam_pubsub 2_0_a_image_publisher"
    CMD2="${WS_SETUP} && sleep 1 && ros2 run car_tracker yolo_car_detector --ros-args -p rgb_topic:=/webcam/image_raw/compressed"
    CMD3="${WS_SETUP} && sleep 2 && ros2 run image_viewer_saver image_viewer"
    CMD4="${WS_SETUP} && sleep 2 && ros2 run car_tracker car_follower --ros-args -p use_depth:=false"
    ;;
  robot)
    CMD1="${WS_SETUP} && ros2 run car_tracker yolo_car_detector --ros-args -p rgb_topic:=/robot4/oakd/rgb/image_raw/compressed"
    CMD2="${WS_SETUP} && sleep 1 && ros2 run car_tracker car_follower --ros-args -p use_depth:=true"
    CMD3="${WS_SETUP} && sleep 2 && ros2 run image_viewer_saver image_viewer"
    CMD4="${WS_SETUP} && sleep 2 && ros2 topic echo /robot4/cmd_vel"
    ;;
  *)
    echo "Usage: $0 [webcam|robot]"
    exit 1
    ;;
esac

CFG_FILE="$(mktemp /tmp/car_tracker_terminator_XXXXXX.conf)"
cat > "$CFG_FILE" <<EOF
[global_config]
  suppress_multiple_term_dialog = True
[keybindings]
[profiles]
  [[default]]
[layouts]
  [[car_tracker_4split]]
    [[[window0]]]
      type = Window
      parent = ""
      size = 1400, 900
      title = car_tracker (${MODE})
    [[[vpane]]]
      type = VPaned
      parent = window0
    [[[hpane_top]]]
      type = HPaned
      parent = vpane
    [[[hpane_bot]]]
      type = HPaned
      parent = vpane
    [[[term1]]]
      type = Terminal
      parent = hpane_top
      profile = default
      command = bash -ic '${CMD1}; exec bash'
    [[[term2]]]
      type = Terminal
      parent = hpane_top
      profile = default
      command = bash -ic '${CMD2}; exec bash'
    [[[term3]]]
      type = Terminal
      parent = hpane_bot
      profile = default
      command = bash -ic '${CMD3}; exec bash'
    [[[term4]]]
      type = Terminal
      parent = hpane_bot
      profile = default
      command = bash -ic '${CMD4}; exec bash'
[plugins]
EOF

terminator -u -g "$CFG_FILE" -l car_tracker_4split >/dev/null 2>&1 &
echo "Launched 4-split terminator (${MODE} mode) using config: $CFG_FILE"
