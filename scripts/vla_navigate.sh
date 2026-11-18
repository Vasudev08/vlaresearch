#!/usr/bin/env bash
# Drive the robot to a goal with the VLA planner, in a live loop.
# Needs the sim (scripts/run.sh) and the planning server (vla/serve.sh) running.
#
# Usage:
#   scripts/vla_navigate.sh X Y ["language instruction"]
#   scripts/vla_navigate.sh 9 0                        # past the rock, ahead of the start
#   scripts/vla_navigate.sh -7 -1 "Keep the wall on your right."
# World coordinates: the robot starts at (0, 2) facing +x.
set -e
cd "$(dirname "$0")/.."
if [ $# -lt 2 ]; then
  sed -n '2,9p' "$0"; exit 1
fi
set +u  # ROS's setup.bash reads variables it never defines
source /opt/ros/jazzy/setup.bash
source install/setup.bash

float() { [[ "$1" == *.* ]] && echo "$1" || echo "$1.0"; }  # ROS params are typed
ARGS=(-p use_sim_time:=true -p goal_x:="$(float "$1")" -p goal_y:="$(float "$2")")
# Only pass an instruction if one was given: ROS can't parse an empty "instruction:="
if [ -n "${3:-}" ]; then ARGS+=(-p instruction:="$3"); fi
exec ros2 run ugv_nodes vla_navigator --ros-args "${ARGS[@]}"
