# Plan: a learned affordance model for vehicle_blue

Goal: replace the hand-written path checker (`vla/navigation_planner.py`) with a small network
that predicts **where this robot can actually drive**, learned from the robot's own attempts in
Gazebo. This is the robot-specific half of VAMOS; the VAMOS planner (the VLM) stays as it is.

Research claim to test: *a capability model learned in simulation makes a general VLA planner
safe on a robot it was never trained for.*

## The model in one picture

```
height map around robot  ──►  small CNN  ──►  cost map (same grid)
21 x 21 cells, 0.25 m          ~100k params     value per cell = P(robot fails to reach it)

VAMOS paths ──► score = worst cost along the path ──► pick the lowest (upstream: max, then argmin)
```

- **Grid:** 21 x 21 cells x 0.25 m, as in upstream VAMOS (`value_publisher.py`,
  `value_query.py`): robot at column 0, middle row, so the map covers 0..5.25 m ahead and
  ±2.6 m sideways. Keeping their format means the released Spot/Hound affordance models can be
  run on our robot as an extra baseline. (Check the exact convention in step 2.)
- **Frame:** yaw-aligned with the robot (gravity stays "down"); heights are relative to the
  ground under the robot, so slopes show up in the map itself.
- **Input channels:** (1) relative height, (2) "known" mask (1 = measured, 0 = unseen).
  Channel 2 matters at driving time, when parts of the map are unobserved.
- **Output:** one logit per cell; sigmoid = probability of failing to reach that cell from the
  robot's current pose by driving a smooth path.

## Sensors: why training and driving use different height maps

- 3D lidar: ~1.3 m above ground, 16 beams, ±15°. The lowest beam meets flat ground ~4.9 m
  away, so on its own it is blind inside almost the whole map.
- Depth camera: 0.65 m high, 60° wide; sees the ground from ~1.5 m to ~10 m, straight ahead.

So:
- **Training** cuts the height map straight out of the known terrain (`heightmap.png` + obstacle
  boxes). Fast, exact, no rendering, which is what Isaac Lab's height scanner does too.
- **Driving** builds the map over time: depth camera + lidar points, placed with odometry into a
  world-fixed grid, then cropped around the robot (a minimal version of the `elevation_mapping`
  package VAMOS's robots use). Training adds noise and random holes so the model tolerates it.

## Steps

Each step ends with something you can run and check. Small steps; don't skip the checks.

### Step 1: evaluation harness (baseline before any change)
- Script runs a fixed list of start/goal pairs headless on its own `GZ_PARTITION` /
  `ROS_DOMAIN_ID`, driving with `vla_navigator`. Logs: success, collisions/stuck/flips, time,
  planning cycles, how often the checker rejected VAMOS.
- Configs: `--no-vamos` (checker + arcs) and VAMOS + checker.
- **Check:** a results table in `docs/log.md`. This is the number every later step must beat.

### Step 2: height-map tools
- `terrain_patch(world, x, y, yaw)`: exact 21x21 map from the known terrain + obstacles.
- Visual check against Gazebo: same spot, does the map show the rock / log / wall?
- **Check:** images of a few patches next to camera frames from the same poses.

### Step 3: cost-map slot in the planning server
- Server scores paths on a cost map with the VAMOS rule (worst cell along the path, then
  lowest wins; veto above a threshold).
- First cost map = today's slope/step rules turned into a grid, so behaviour is unchanged.
- **Check:** step-1 harness gives the same numbers as before (refactor didn't break anything).

### Step 4: training terrains
- Extend `src/ugv_sim/tools/make_heightmap.py` to generate random terrains: slopes at several
  angles, steps/ledges of several heights, ditches, ridges, bumps, scattered rocks.
- Several training worlds + **one held-out world** never used for training (honest test).
- The robot's limits decide the ranges: include clearly easy, clearly impossible and,
  most importantly, borderline cases.

### Step 5: data collection in Gazebo (the riskiest step: test speed first)
- **5a. Speed test:** one robot, headless, physics as fast as possible
  (`real_time_factor` 0). Measure sim seconds per wall second. Decide the budget from this.
- **5b. Episode:** teleport robot to a random pose (gz `set_pose` service), let it settle,
  pick a target cell in the 21x21 grid, drive there with a simple go-to-point controller.
  Outcome after at most T s:
  - success: within 0.3 m of target
  - stuck: < 0.1 m progress in 3 s
  - flipped: |roll| or |pitch| > 60°
  - timeout
- **5c. Hindsight labels:** every cell the robot drove through before the outcome is a
  *success* label for free; cells at the failure point are *failures*. ~10x more labels per
  episode.
- **5d. Parallel robots:** several copies of vehicle_blue in one world, >= 8 m apart, each
  running its own episodes. This is how Isaac Lab gets its speed.
- Saved per episode: start pose, height map (from step 2), target cell, outcome, path driven,
  time. One `.npz` file per batch.
- **Check:** outcome statistics make sense (flat targets ~100% success, walls ~0%), and a
  plot of success rate vs slope angle shows the robot's real climbing limit.

### Step 6: train the model (in `vla/.venv`, which already has torch)
- Small U-Net-style CNN, 2 channels in, 1 out.
- Loss: binary cross-entropy **only on cells that have a label** (masked loss); weight the
  rarer class.
- Augment: height noise, random holes (mask = 0), small pose jitter, left-right mirror
  (mirror the map and the target together).
- Split by terrain, not by episode: validate on the held-out world.
- Export to ONNX (same as upstream), run with onnxruntime in the planning server.
- **Check (offline):** on held-out episodes, compare against the hand-written checker used as
  a classifier: accuracy, AUROC, calibration plot. The learned model should win on
  borderline terrain.

### Step 7: driving-time height map
- ROS 2 node: depth camera + lidar3d + odom -> world-fixed grid -> 21x21 crop, published
  for RViz and sent with each `/plan` request.
- **Check:** compare against the exact map from step 2 at the same poses; measure the error.

### Step 8: closed-loop evaluation (the paper result)
- Re-run step 1 on the held-out world with: checker only / VAMOS + hand checker /
  VAMOS + learned model / (optional) VAMOS + released Spot model.
- Also with instructions ("keep to the left"), to show the planner stays steerable.

### Later, optional
- Fine-tune the VAMOS planner (LoRA) on our sim images to close its domain gap.
- Feed the model the robot's attitude or speed as extra inputs.

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| Gazebo too slow for enough episodes | fewer, smarter episodes (sample mostly borderline terrain); or a simplified kinematic+terrain model for pre-training, Gazebo for fine-tuning |
| vehicle_blue physics unrealistic (it's a light demo model) | tune masses/friction once, document them; the method matters more than the exact robot |
| sensor maps differ from exact maps | stronger augmentation; train partly on sensor-built maps from step 7 |
| model just copies the slope rule | that's a result too; focus on cases the rule gets wrong (side slopes, step + slope combos) |
