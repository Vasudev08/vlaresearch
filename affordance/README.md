# affordance/: a learned "where can this robot drive" model for VAMOS

VAMOS has two halves: a big vision-language **planner** that proposes paths (shared across
robots, in `vla/`), and a small robot-specific **affordance model** that says which paths
*this* robot can actually drive. The authors only released affordance models for their own
robots. This folder trains one for vehicle_blue, from its own driving attempts in Gazebo.
Plan and reasoning: [docs/affordance_plan.md](../docs/affordance_plan.md).

```
height map around robot ──► AffordanceNet (CNN, ~40k params) ──► cost map, same grid
21 x 21 cells, 0.25 m                                             P(fail to reach cell)

VAMOS candidate paths ──► worst cost along each path ──► reject >= threshold, prefer low
```

Grid (same as upstream VAMOS): robot at column 0, middle row; 5 m ahead, +-2.5 m sideways.

## Files

| file | runs in | what |
|---|---|---|
| `terrain.py` | any (numpy) | read a Gazebo heightmap; cut the 21x21 height map at a pose |
| `costmap.py` | any (numpy) | the old checker's rules as a cost map; VAMOS path scoring |
| `make_terrains.py` | system python | random training terrains + Gazebo worlds with 4 sensor-free robots |
| `collect.py`, `collect_all.sh` | ROS 2 | robots try to drive to grid cells; record outcomes |
| `build_dataset.py` | system python | episodes -> height maps + per-cell labels |
| `model.py`, `train.py`, `train.sh` | `vla/.venv` (torch, GPU) | train, evaluate vs rules, export ONNX |
| `scorer.py` | `vla/.venv` | cost-map provider for the planning server (rules or ONNX) |
| `eval_nav.py` | ROS 2 | closed-loop runs in ugv_world: compare path judges |

Driving-time height map: `src/ugv_nodes/ugv_nodes/height_mapper.py` (depth camera + 3D lidar,
accumulated with odometry), used by `vla_navigator`.

Data, models in progress and logs go to `affordance/data/` (git-ignored).

## Workflow

```bash
python3 affordance/make_terrains.py          # 1. terrains train_0..5 (+ test_0 held out)
affordance/collect_all.sh 90 2               # 2. 14 parallel collectors for 90 min
python3 affordance/build_dataset.py          # 3. -> data/dataset_train.npz, dataset_test.npz
affordance/train.sh                          # 4. GPU training -> models/affordance.onnx
python3 affordance/eval_nav.py               # 5. closed-loop comparison (needs VAMOS set up)
```

Use it live (three terminals, as in `vla/README.md`):

```bash
scripts/run.sh
vla/serve.sh --affordance affordance/models/affordance.onnx   # or: --affordance rules
scripts/vla_navigate.sh 9 0
```

The RViz "VLA plan" panel then shows the cost map in the top-down view
(green = fine, yellow = near the threshold, red = above it).

## How the labels are made

One episode = teleport to a random pose, settle, pick a random grid cell 1-5 m away, drive
there with the same steering law and speed as `vla_navigator`. Outcome: success (within
0.3 m), stuck (no motion for 3 s), flipped (> 60 deg), timeout. Labels per episode:
- the target cell: 0 if reached, 1 if not
- every cell the robot drove *through*: 0 (it got there, so it is reachable). This
  "hindsight" trick gives ~15 labels per attempt instead of 1.

Height maps for training are cut from the exact terrain (like Isaac Lab's height scanner);
training adds noise and random unseen holes so the model copes with real sensor maps.

## Checks done

- Terrain lookup matches Gazebo: settled robots sit 0.333 m (std 0.023 m) above the computed
  ground; mirrored/swapped image conventions give 14-30x larger errors.
- Speed: one Gazebo is single-threaded (~7-8 robot-seconds per second whatever the robot
  count), so collection runs many small worlds in parallel. The GPU doesn't help Gazebo's
  physics; it is used for training and VAMOS.
