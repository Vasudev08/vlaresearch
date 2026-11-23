#!/usr/bin/env bash
# Train the affordance model in the VLA environment (torch + CUDA), see train.py.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec env -u PYTHONPATH -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH \
  "$ROOT/vla/.venv/bin/python" "$ROOT/affordance/train.py" "$@"
