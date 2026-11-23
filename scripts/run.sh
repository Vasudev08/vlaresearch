#!/usr/bin/env bash
# Start the simulation (Gazebo + bridge + RViz).
#
# Usage:
#   scripts/run.sh                 # default (CPU) renderer
#   USE_GPU=1 scripts/run.sh       # GPU renderer, NVIDIA adapter (GPU_NAME=Intel to change)
#   scripts/run.sh world:=demo     # the demo world (trail, creek, trees)
#   scripts/run.sh rviz:=false     # extra args go to `ros2 launch`
#   EVENT=1 scripts/run.sh world:=demo   # + event camera (event_sim.launch.py, demo_event_world.sdf)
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
  # Laptops often have an Intel iGPU plus an NVIDIA dGPU; Mesa picks the Intel one by
  # default. Choose the adapter by name (override with e.g. GPU_NAME=Intel).
  export MESA_D3D12_DEFAULT_ADAPTER_NAME="${GPU_NAME:-NVIDIA}"
  echo "Using GPU renderer (d3d12, adapter: $MESA_D3D12_DEFAULT_ADAPTER_NAME)"
fi

# world:=NAME (no slash) means src/ugv_sim/worlds/NAME_world.sdf, e.g. world:=demo
# (with EVENT=1: NAME_event_world.sdf, made by src/ugv_sim/tools/add_event_camera.py)
LAUNCH=sim.launch.py
SUFFIX=_world.sdf
if [ "${EVENT:-0}" = 1 ]; then
  LAUNCH=event_sim.launch.py
  SUFFIX=_event_world.sdf
fi
args=()
for a in "$@"; do
  if [[ "$a" == world:=* && "$a" != */* ]]; then
    a="world:=$(ros2 pkg prefix ugv_sim)/share/ugv_sim/worlds/${a#world:=}$SUFFIX"
  fi
  args+=("$a")
done
exec ros2 launch ugv_sim $LAUNCH "${args[@]}"
