# vla/: vision-language-action models (separate from ROS 2)

Everything here runs in its **own Python 3.11 environment** (`vla/.venv`). It never imports
ROS, and ROS never imports it:

- `COLCON_IGNORE` makes `colcon build` skip this folder (VAMOS ships ROS 1 packages that would
  otherwise break your build).
- `vamos.sh` clears ROS's environment variables for its own process, so it works even in a
  terminal where ROS 2 is sourced.
- The two sides exchange **files** for now: the ROS side saves camera frames
  (`scripts/log_dataset.sh`), and the VLA side reads them.

## VAMOS

[VAMOS](https://github.com/vamos-vla/vamos) ([paper](https://arxiv.org/abs/2510.20818)) is a
hierarchical navigation VLA. Its planner, a 3B PaliGemma 2 vision-language model, takes a camera
image, a goal pixel and an optional language preference, and draws candidate paths in the image.
In the full system, a robot-specific *affordance model* then scores those paths by what the robot
can physically drive. Only affordance models for the authors' robots are released, so training
one for our robot is our part.

### Setup (once, ~13 GB, no sudo)

    vla/setup_vamos.sh                  # steerable model (understands instructions)
    vla/setup_vamos.sh vamos_navigation_only   # optional second model

This installs [uv](https://github.com/astral-sh/uv), Python 3.11, torch etc. into `vla/.uv` and
`vla/.venv`, clones VAMOS into `vla/upstream`, and downloads weights into `vla/models`. All of
these are git-ignored. VAMOS's code has no license, so it must not be committed to this repo.

### Run

    vla/vamos.sh vla/upstream/test_images/texas_person.jpg --goal 555 370 \
        --instruction "Make a sharp right arc to avoid the people in front."
    vla/vamos.sh datasets/run1/rgb/000010.png --goal 200 330
    vla/vamos.sh datasets/run1/rgb/             # every image in a folder

`--goal X Y` is a pixel in the image (default: centre, 40% from the top). Results with the paths
drawn on top go to `vla/outputs/`. Options: `--samples`, `--temperature`, `--quant 8bit|4bit|none`.

On the RTX 4070 Laptop (8 GB): 8-bit loading uses **4.7 GB** peak and takes about **4–9 s for
10 paths**, so it fits next to the simulator. `--quant none` (bf16, ~7 GB) only fits with the sim
closed.

## Live loop: the robot drives itself

Three terminals (the sim can use the GPU; the server needs ~4.7 GB of GPU memory):

    scripts/run.sh                      # 1. the simulator (+ RViz)
    vla/serve.sh                        # 2. planning server: loads VAMOS once, wait for "ready"
    scripts/vla_navigate.sh 9 0         # 3. drive to world point (9, 0); robot starts at (0, 2)
    scripts/vla_navigate.sh -7 -1 "Keep the wall on your right."   # with an instruction

The ROS 2 node `vla_navigator` repeats: **stop → send image, depth, pose and goal to the server →
get waypoints → drive them (pure pursuit) → replan**, until it's within 1 m of the goal. Watch the
**VLA plan** panel in RViz to see each planning step. The two programs talk JSON over
`http://127.0.0.1:8765`, so ROS 2 and the VLA environment never share Python packages.

Server per planning step (`navigation_planner.plan`):
1. Goal more than ~26° off-centre: answer "turn" (the planner can only aim at what the camera sees).
2. Far goals become a subgoal 6 m away on the ground, projected into the image as VAMOS's goal pixel.
3. VAMOS proposes 10 paths. The **path checker** turns each into 3D using the depth image and
   rejects it if its 1 m-wide corridor hits anything steeper than 32° or with a step over 0.15 m.
4. All rejected: try simple arcs instead. Still nothing: answer "blocked" (turn and look again).

`vla/serve.sh --no-vamos` runs the same loop with only checker + arcs (no GPU needed), which is a
handy baseline to compare VAMOS against.

### Judging paths with a cost map (affordance model)

`vla_navigator` also builds a height map from the depth camera and 3D lidar and sends the
21 x 21 patch around the robot with each request. Choose how the server uses it:

    vla/serve.sh                                                   # original depth checker
    vla/serve.sh --affordance rules                                # same rules, as a cost map
    vla/serve.sh --affordance affordance/models/affordance.onnx    # learned affordance model

With a cost map, a path's score is its worst cell (the VAMOS rule); paths at or above the
threshold are rejected, and the planner prefers paths that end near the goal with low cost.
The cost map is drawn in the top-down panel of the debug image. Training the model:
[affordance/README.md](../affordance/README.md).

Test run (2026-11-17), goal (9, 0) with the rock in the way: cycle 1 rejected all 10 VAMOS paths
(too close to the rock) and drove an arc; cycle 2 drove a VAMOS path (10/10 safe); cycle 3 drove
straight in. Goal reached in 3 planning cycles, each taking 4–5 s.

## Path checker offline

    vla/check_paths.sh datasets/run1            # every 5th frame of a logged run
    vla/check_paths.sh datasets/run1 --no-vamos # checker only, instant

This writes debug images to `vla/outputs/checked/`. Red tint = obstacle, green/red lines = VAMOS
paths that are safe/blocked, yellow = chosen path, right panel = top-down view.

### First findings (2026-11-17)

- It reproduces the authors' demo: given "sharp right arc to avoid the people", the paths curve
  right around the person and back to the goal.
- On our sim frames it always produces valid paths. Goals on nearby ground give sensible arcs, but
  goals near the horizon or behind obstacles give short paths that hug the goal. Likely causes:
  the artificial terrain texture, and a camera height/pitch unlike the real robots in its
  training data.
