#!/usr/bin/env bash
# Reports which graphics renderer Gazebo will get, and whether the GPU path
# (Mesa "d3d12" driver in WSL2) is new enough for our terrain.
#
# Why: Gazebo's terrain renderer needs OpenGL >= 4.3. By default WSL2 often falls
# back to CPU software rendering ("llvmpipe"), which is slow for camera + lidar.
# On an Intel Iris Xe the GPU path only reported 4.1 and Gazebo crashed with
# "TerraShadowGenerator failed to compile". An NVIDIA GPU may report more -- this
# script tells you.
set -uo pipefail

if ! command -v glxinfo >/dev/null; then
  echo "glxinfo missing: sudo apt install mesa-utils"; exit 1
fi

show() { glxinfo -B 2>/dev/null | grep -E "OpenGL renderer string|Max core profile version" | sed 's/^ *//'; }

echo "=== Default renderer (what you get with no settings) ==="
show
echo
echo "=== GPU renderer (GALLIUM_DRIVER=d3d12) ==="
OUT=$(GALLIUM_DRIVER=d3d12 glxinfo -B 2>/dev/null | grep -E "OpenGL renderer string|Max core profile version" | sed 's/^ *//')
echo "$OUT"

VER=$(echo "$OUT" | sed -n 's/.*Max core profile version: *//p')
RENDERER=$(echo "$OUT" | sed -n 's/OpenGL renderer string: *//p')
echo
if [ -z "$VER" ] || echo "$RENDERER" | grep -qi llvmpipe; then
  echo "RESULT: no GPU path available here. Use the default (CPU) renderer:  scripts/run.sh"
  echo "        (is the NVIDIA Windows driver installed and 'wsl --update' done?)"
else
  MAJOR=${VER%%.*}; MINOR=${VER#*.}; MINOR=${MINOR%%.*}
  if [ "$MAJOR" -gt 4 ] || { [ "$MAJOR" -eq 4 ] && [ "$MINOR" -ge 3 ]; }; then
    echo "RESULT: GPU reports OpenGL $VER (>= 4.3). Try it:  USE_GPU=1 scripts/run.sh"
    echo "        If Gazebo crashes with 'TerraShadowGenerator', fall back to:  scripts/run.sh"
  else
    echo "RESULT: GPU only reports OpenGL $VER (< 4.3): the terrain will crash on it."
    echo "        Use the default (CPU) renderer:  scripts/run.sh"
  fi
fi
