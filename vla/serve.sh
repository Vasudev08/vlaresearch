#!/usr/bin/env bash
# Start the planning server that the ROS 2 node vla_navigator talks to (see vamos_server.py).
#   vla/serve.sh             VAMOS + path checker  (vla/serve.sh --no-vamos: checker + arcs only)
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
  "$VLA_DIR/.venv/bin/python" "$VLA_DIR/vamos_server.py" "$@"
