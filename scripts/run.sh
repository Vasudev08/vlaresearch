#!/usr/bin/env bash
# Start the simulation (Gazebo + bridge + RViz).
#
# Usage:
#   scripts/run.sh                 # default (CPU) renderer
#   USE_GPU=1 scripts/run.sh       # try the GPU renderer (see scripts/check_gpu.sh first)
#   scripts/run.sh rviz:=false     # extra args go to `ros2 launch`
set -e
cd "$(dirname "$0")/.."

source /opt/ros/jazzy/setup.bash
if [ ! -f install/setup.bash ]; then
  echo "Not built yet. Run scripts/setup_wsl.sh (or: colcon build --symlink-install)"; exit 1
fi
source install/setup.bash

if pgrep -f "gz sim" >/dev/null; then
  echo "WARNING: a Gazebo is already running (see: pgrep -a gz)."
  echo "Two simulations at once are slow and confusing. Stop the old one with Ctrl+C"
  echo "in its terminal first."
fi

if [ "${USE_GPU:-0}" = 1 ]; then
  export GALLIUM_DRIVER=d3d12
  echo "Using GPU renderer (GALLIUM_DRIVER=d3d12)"
fi

exec ros2 launch ugv_sim sim.launch.py "$@"
