#!/usr/bin/env bash
# Drive the robot with the arrow keys (run in a second terminal, click it to focus).
set -e
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
source install/setup.bash
exec ros2 run ugv_nodes teleop_arrows
