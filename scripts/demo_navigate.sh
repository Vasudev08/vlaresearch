#!/usr/bin/env bash
# Drive a demo world's course: from the start, along its route waypoints, to its goal,
# with an optional language instruction. Route + goal: src/ugv_sim/worlds/<world>_route.txt
# (written by the world's generator in src/ugv_sim/tools/; the last point is the goal).
# Needs: scripts/run.sh world:=<world>  and  vla/serve.sh [--affordance ...]
#
# Usage:
#   scripts/demo_navigate.sh                                  # trail world, "Follow the dirt trail."
#   scripts/demo_navigate.sh "Stay on the left side of the trail."
#   WORLD=offroad scripts/demo_navigate.sh "Follow the track and avoid the obstacles."
set -e
cd "$(dirname "$0")/.."
set +u
source /opt/ros/jazzy/setup.bash
source install/setup.bash
set -u
WORLD=${WORLD:-demo}
DEFAULT_INSTRUCTION="Follow the dirt trail."
[ "$WORLD" = offroad ] && DEFAULT_INSTRUCTION="Follow the track and avoid the obstacles."
INSTRUCTION=${1:-$DEFAULT_INSTRUCTION}
ROUTE_FILE=src/ugv_sim/worlds/${WORLD}_route.txt
ROUTE=$(tr -d '\n' < "$ROUTE_FILE")
GOAL=${ROUTE##*;}                 # last point
WAYPOINTS=${ROUTE%;*}             # all the others
GX=$(echo "$GOAL" | cut -d, -f1 | tr -d ' ')
GY=$(echo "$GOAL" | cut -d, -f2 | tr -d ' ')
echo "World $WORLD: goal ($GX, $GY), route $(echo "$WAYPOINTS" | tr ';' '\n' | wc -l) waypoints, instruction \"$INSTRUCTION\""
exec ros2 run ugv_nodes vla_navigator --ros-args -p use_sim_time:=true \
  -p goal_x:="$GX" -p goal_y:="$GY" -p "waypoints:=$WAYPOINTS" -p "instruction:=$INSTRUCTION" \
  -p server:=${SERVER:-http://127.0.0.1:8765}
