#!/usr/bin/env bash
# One-time setup for VAMOS, fully contained in this vla/ folder:
#   vla/.uv/       uv tool + Python 3.11 + download cache
#   vla/.venv/     Python environment with torch, transformers, ...
#   vla/upstream/  VAMOS source code (github.com/vamos-vla/vamos)
#   vla/models/    model weights from Hugging Face
# Nothing is installed system-wide, no sudo is needed, and ROS 2 is not touched.
# Safe to re-run: finished steps are skipped.
#
# Usage:  vla/setup_vamos.sh [model]     model: vamos (default, steerable) or vamos_navigation_only
set -euo pipefail
cd "$(dirname "$0")"
VLA_DIR="$PWD"
MODEL="${1:-vamos}"
UV_VERSION=0.13.5

# Keep uv's cache and Python installs inside vla/ too (not in ~/.cache, ~/.local)
export UV_CACHE_DIR="$VLA_DIR/.uv/cache"
export UV_PYTHON_INSTALL_DIR="$VLA_DIR/.uv/python"
# Don't let a ROS shell leak its Python packages into this environment
unset PYTHONPATH

echo "==> 1/4 uv $UV_VERSION (Python environment tool)"
UV="$VLA_DIR/.uv/bin/uv"
if [ ! -x "$UV" ]; then
  mkdir -p .uv/bin
  curl -LsSf "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" \
    | tar -xz -C .uv/bin --strip-components=1
fi
"$UV" --version

echo "==> 2/4 VAMOS source code -> vla/upstream"
if [ ! -d upstream/.git ]; then
  git clone --depth 1 https://github.com/vamos-vla/vamos.git upstream
fi

echo "==> 3/4 Python 3.11 environment -> vla/.venv  (first time: ~5 GB download)"
if [ ! -x .venv/bin/python ]; then
  "$UV" venv --python 3.11 .venv
fi
"$UV" pip install --python .venv/bin/python -r requirements-vamos.txt

echo "==> 4/4 Model weights: mateoguaman/$MODEL -> vla/models/$MODEL  (~6 GB)"
.venv/bin/python - "$MODEL" <<'EOF'
import sys
from huggingface_hub import snapshot_download
name = sys.argv[1]
path = snapshot_download(repo_id=f"mateoguaman/{name}", local_dir=f"models/{name}")
print("model at", path)
EOF

echo
echo "Done. Try it:  vla/vamos.sh vla/upstream/test_images/texas_ground.jpg"
