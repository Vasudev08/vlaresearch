#!/usr/bin/env bash
# Save training samples (RGB, depth, pose, command, IMU) while you drive.
# Run it in its own terminal while the sim is running; stop with Ctrl+C.
#
# Usage:
#   scripts/log_dataset.sh               # writes datasets/<date>_<time>/ at 2 Hz
#   scripts/log_dataset.sh my_run 5      # writes datasets/my_run/ at 5 Hz
set -e
cd "$(dirname "$0")/.."
set +u  # ROS's setup.bash reads variables it never defines
source /opt/ros/jazzy/setup.bash
source install/setup.bash

NAME="${1:-$(date +%Y%m%d_%H%M%S)}"
RATE="${2:-2.0}"
[[ "$RATE" == *.* ]] || RATE="$RATE.0"  # ROS params are typed: "5" would be an int

# use_sim_time: follow Gazebo's clock, so the rate stays right even if the
# sim runs slower than real time.
exec ros2 run ugv_nodes dataset_logger --ros-args \
  -p use_sim_time:=true -p output_dir:="datasets/$NAME" -p rate_hz:="$RATE"
