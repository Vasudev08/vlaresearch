#!/usr/bin/env bash
# Offline test of the planner + path checker on a dataset folder (see check_paths.py).
#   vla/check_paths.sh datasets/run1 [--frames 20 25] [--goal X Y] [--no-vamos]
#
# Works from any terminal, even one where ROS 2 is sourced: the ROS variables
# below are cleared for this command only, so ROS's Python packages and
# libraries can't mix with this environment.
set -e
VLA_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x "$VLA_DIR/.venv/bin/python" ]; then
  echo "Not set up yet: run vla/setup_vamos.sh first" >&2; exit 1
fi
exec env -u PYTHONPATH -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH \
  "$VLA_DIR/.venv/bin/python" "$VLA_DIR/check_paths.py" "$@"
