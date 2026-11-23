#!/usr/bin/env bash
# Run affordance data collectors (one headless Gazebo each), one after another or in parallel.
#
# Usage:
#   affordance/collect_all.sh [MINUTES] [WORKERS_PER_TERRAIN] [TERRAIN ...]
#   SEQUENTIAL=1 affordance/collect_all.sh 45      # each terrain for 45 min, ONE AT A TIME
#   affordance/collect_all.sh 90 2                 # all terrains at once, 2 workers each
#   affordance/collect_all.sh 30 1 train_0 test_0
#
# SEQUENTIAL=1 (recommended): only one Gazebo runs at any time. Running many at once on
# this laptop overloaded the CPU and corrupted labels: robots froze or stalled on flat
# ground (14 workers: 14-25% frozen attempts, ~30% "failures" on gentle terrain).
#
# Every worker gets its own GZ_PARTITION and ROS_DOMAIN_ID, so they don't see each
# other or your normal simulation (scripts/run.sh, which uses the defaults).
# Episodes go to affordance/data/episodes/, one log per worker next to them.
# PIN=1 (parallel mode) pins worker k to CPU threads 2k and 2k+1.
set -e
cd "$(dirname "$0")/.."
MINUTES=${1:-60}
PER=${2:-1}
shift 2 || shift $# || true
TERRAINS=("$@")
if [ ${#TERRAINS[@]} -eq 0 ]; then
  TERRAINS=($(ls affordance/data/terrains))
fi
set +u
source /opt/ros/jazzy/setup.bash
set -u
SEED=${SEED:-$(date +%s)}   # new file names each run, so earlier data is never overwritten

if [ "${SEQUENTIAL:-0}" = 1 ]; then
  echo "Sequential: ${#TERRAINS[@]} terrains x $MINUTES min, one at a time (seed $SEED)"
  domain=60
  for t in "${TERRAINS[@]}"; do
    echo "=== $(date +%H:%M) $t"
    GZ_PARTITION="aff_${t}_seq" ROS_DOMAIN_ID=$domain \
      python3 affordance/collect.py --terrain "affordance/data/terrains/$t" \
        --minutes "$MINUTES" --seed "$SEED"
  done
  echo "=== $(date +%H:%M) all terrains done"
  exit 0
fi

pids=()
domain=60
for t in "${TERRAINS[@]}"; do
  for ((k = 0; k < PER; k++)); do
    pin=()
    if [ "${PIN:-0}" = 1 ]; then
      i=$((domain - 60)); pin=(taskset -c "$((2 * i)),$((2 * i + 1))")
    fi
    GZ_PARTITION="aff_${t}_${k}" ROS_DOMAIN_ID=$domain \
      "${pin[@]}" python3 affordance/collect.py --terrain "affordance/data/terrains/$t" \
        --minutes "$MINUTES" --seed "$((SEED + k))" &
    pids+=($!)
    domain=$((domain + 1))
  done
done
trap 'kill -INT "${pids[@]}" 2>/dev/null; wait' INT TERM
echo "Started ${#pids[@]} workers for $MINUTES min. Progress: tail affordance/data/episodes/*.log"
wait
echo "All workers done."
