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

### First findings (2026-11-17)

- It reproduces the authors' demo: given "sharp right arc to avoid the people", the paths curve
  right around the person and back to the goal.
- On our sim frames it always produces valid paths. Goals on nearby ground give sensible arcs, but
  goals near the horizon or behind obstacles give short paths that hug the goal. Likely causes:
  the artificial terrain texture, and a camera height/pitch unlike the real robots in its
  training data.
