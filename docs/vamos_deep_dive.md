# VAMOS deep dive: what was released, how it works, and where we stand

Notes from a study session on 2026-12-08. Sources: the VAMOS repo (`vla/upstream`, not committed:
no licence), the Hugging Face collection, the paper (arXiv 2510.20818), and our own files.
Items marked **(paper, appendix via summary)** were not read verbatim: check the PDF before quoting.

The raw affordance data that goes with this note is on this branch in `affordance/data/`
(see the last section).

## 1. What VAMOS is

Two models in a row:

```
camera image + goal pixel + instruction ─► PLANNER (PaliGemma 2, 3B, shared by all robots)
                                              ─► ~10 candidate paths drawn in the image
height map ─► AFFORDANCE model (tiny, one per robot) ─► cost per cell
path score = worst cell along the path ─► pick the best path ─► controller drives it
```

The planner knows *where to go and why* (semantics, language). The affordance model knows
*what this body can physically drive*.

## 2. What was released (Hugging Face, user `mateoguaman`)

| Item | What | Licence |
|---|---|---|
| `vamos` | Steerable planner: trained on navigation data + language-preference annotations + VQA co-training | Gemma terms, non-commercial |
| `vamos_navigation_only` | Planner trained on navigation data only. **Used for the paper's real-robot experiments** and the default in upstream `setup.sh` / `navigate_custom.yaml` | same |
| `spot_affordance_model` | ONNX, legged Spot | CC BY 4.0 |
| `hound_affordance_model` | ONNX, wheeled HOUND | CC BY 4.0 |
| `vamos_dataset` | 798k train / 496k val rows, ~210 GB | CC |
| `vamos_navigation_only_dataset` | 401k train / 98k val rows, ~120 GB | CC |

Not released: training code for either model, an affordance model for any other robot, any
documentation of the affordance models ("More details soon").

**We have been using the steerable `vamos` model** (`vla/models/vamos`, hard-coded in
`vla/vamos_server.py`). For plain goal-reaching, `vamos_navigation_only` is the validated choice.

## 3. The planner

- PaliGemma 2 3B at 224 px: SigLIP image encoder (27 layers, 256 image tokens) + Gemma 2
  language model (26 layers). Images are resized to 224x224 (640x480 gets squashed).
- Writes the path as text: `<locNNNN>` tokens, coordinates scaled to 0..1023.
  10 tokens = 5 (x, y) points. Sampling N times gives N candidates.
- Prompt: `Navigate to x=<loc…>, y=<loc…>` (+ `. <instruction>` for the steerable model).

How it was trained (from `vamos_ws/src/vamos/src/vamos/data_utils.py` and the paper's Table V):
- Label = the robot's real future odometry, projected into the image, cut to a random horizon,
  subsampled to 5 points (current position excluded).
- **Goal pixel = the last of those 5 points.** The model learned "draw a path that ends here",
  which explains short paths that hug far goals in our sim.
- Training prompt has no trailing period (ours adds one: `vla/vamos_paths.py:72`).
- LoRA r16 / alpha 16 / dropout 0.05 on all attention + MLP projections, AdamW lr 1e-4 cosine,
  warmup 0.1, effective batch 64, bf16, **1 epoch on 8x L40, ~5 h** (more epochs overfit).
  514K samples from 29.8 h of driving (SCAND, CODa, TartanDrive 2, 0.3 h of Spot).
  The paper says a single RTX 4090 works with batch 2; our 8 GB card would need QLoRA.

Likely domain gaps for our robot: camera field of view (ours 60 deg; their configs use ZED 2
topics, which I believe is ~110 deg, unverified), aspect ratio, sim textures, goal pixels near
the horizon (our `SUBGOAL_DIST` = 6 m).

## 4. The affordance models

### The paper's recipe (paper, appendix via summary)

- `F(height map, x, y, heading a) -> [0, 1]` = probability the robot can traverse (x, y) heading a.
  8 headings: 0, 45, ..., 315 deg.
- A small MLP, **binary classifier** trained with BCE (they chose classification over regressing
  reward-to-go).
- Labels from short simulated rollouts in Isaac Lab on ~1000 procedural 10 m x 10 m terrains
  (stairs, ramps, rough ground); classes balanced 50/50.
  Spot: a PPO walking policy as the driver. HOUND: pure pursuit with a bicycle model, straight lines.
  Failure = wall contact, tilt > 45 deg, falling.
- Path score = minimum traversability along the path ("one blocked spot blocks the path");
  argmax or softmax sampling. No threshold given.

### What the released ONNX files actually do (inspected and probed by us)

- Input `(B, 33, 33)` heights only (no known/unseen mask). Upstream `value_publisher.py`
  reshapes to 21x21, so **the released files don't run with the released ROS code as-is**;
  the real grid size and resolution are undocumented.
- Per cell: take the 7x7 neighbourhood (edge-padded), subtract the centre height, MLP
  49 -> 128 -> 128 -> 64 -> out, sigmoid. Spot has 8 outputs (= 8 headings, the file returns only
  index 0); HOUND has 1. ~31k parameters each. Output `(B, 33, 33)`.
- Strictly local (changing far cells doesn't change a cell's value) and invariant to absolute height.
- **High = bad** (flat ground ~0), the opposite of the paper's convention.

Probe results (output at the obstacle):

| Terrain | Spot (legged) | HOUND (wheeled) |
|---|---|---|
| flat | 0.005 | 0.008 |
| 0.1 m step | 0.01 | 0.98 |
| 0.3 m step | 0.04 | 0.90 |
| 1.0 m step | 0.61 | 0.65 |
| single 0.5 m spike | 0.99 | 0.82 |

Same terrain, different body, different verdict: the whole point of per-robot affordance.
Smooth slopes barely registered on either (resolution guessed, so inconclusive).

### Why heights only, not images

Height maps transfer from sim to reality, images don't; any sensor can build one; it keeps
semantics (planner) and physics (affordance) apart; and it keeps the model tiny. The cost:
blind to non-geometric hazards (mud, ice, water, glass) and to soft obstacles (tall grass).
Upstream even reads the IMU and then never uses it.

## 5. Timing (paper, appendix via summary)

| Part | Where | Speed |
|---|---|---|
| Planner | Offboard laptop, RTX 3080 Laptop GPU (ethernet / 5 GHz Wi-Fi) | per query not stated |
| Affordance | Onboard Jetson Orin AGX | not stated (tiny) |
| Whole loop | | ~1 Hz on mains, ~0.5 Hz on battery |

Execute the first 3-4 of 5 waypoints (or 20 s timeout), then replan. Waypoints are in the world
frame, so the robot can keep moving while the next plan is computed.

Ours: 4-9 s per plan in 8-bit next to Gazebo, robot stops while planning. Suspects (unmeasured):
8-bit bitsandbytes being slower than bf16, GPU shared with Gazebo, inputs copied 10x by
`num_return_sequences`, server-side work (obstacle detection, debug PNG, base64), WSL2.
Decode is memory-bound: the floor for 10 tokens in bf16 on a 4070 Laptop is ~0.2 s.

## 6. Modular vs foundation model vs hierarchical

| | Modular | End-to-end foundation model | Hierarchical (VAMOS) |
|---|---|---|---|
| Semantics / language | no | yes | yes |
| Knows this robot's limits | yes (hand-tuned) | no | yes (affordance) |
| Data | none | huge | huge once + small per robot |
| Speed | CPU, 10-50 Hz | GPU, ~1 Hz | GPU planner + cheap filter |
| Interpretable / guarantees | yes | no | partly / filter vetoes |
| Weakness | blind to meaning, brittle tuning | blind to the body, hallucinations | filter can only choose, not create; no memory |

Why VAMOS went hierarchical: pool mixed-body data for the shared planner; demonstrations
contain no failures, but sim can make them cheaply (geometry only); a new robot = a new tiny
model; the planner is too slow to sit in a control loop; the pixel-path interface is inspectable.
Reported (paper, via summary): HOUND 60% -> 90% with the affordance filter, Spot 100% either way,
out-of-distribution barrels 20% -> 60%.

Our system is already a hybrid: VAMOS (proposal) + depth checker / rules / AffordanceNet (filter)
+ arcs and turn-and-look (modular fallback) + `height_mapper` + `route_planner` + pure pursuit.
`vla/serve.sh --no-vamos` is the modular baseline.

## 7. Our affordance results (`affordance/models/metrics.json`)

Test: 187 drives on the held-out terrain `test_0`, 31 failed, 156 succeeded. Each judge scores
the worst cell on the straight line from robot to target; thresholds chosen on a separate
validation terrain.

| | Failures caught (of 31) | Good drives allowed (of 156) | Accuracy | AUROC |
|---|---|---|---|---|
| Learned model (thr 0.22) | 15 (0.48) | 119 (0.76) | 0.717 | **0.69** |
| Rules as designed (cost >= 1.0) | 25 (0.81) | 109 (0.70) | 0.717 | **0.81** |
| Rules tuned (thr 1.07) | 24 (0.77) | 111 (0.71) | 0.722 | 0.81 |

How to read it:
- **recall_fail** (failures caught) matters most: a miss means the robot crashes.
- **Accuracy is misleading** here: always saying "fine" scores 156/187 = 0.83.
- **AUROC** = chance the judge ranks a random failed drive as riskier than a random good one
  (0.5 = coin flip, 1.0 = perfect). Threshold-free, so the fairest single number.
- With 31 failures, one drive moves recall_fail by ~3 points: big gaps are real, small ones noise.

Training: 988 episodes, 60 epochs, failures weighted 3x (`pos_weight`).

**Summary: the model is too relaxed; the rules are better. Goal: model AUROC > 0.81.**

## 8. Next step we agreed on

Make the affordance model beat the rules by changing the labels, as in the paper: short drives
(~1.5 m) from random poses in 8 headings, mostly on borderline terrain, roughly balanced classes,
one Gazebo at a time. Then a (patch, heading) -> P(fail) model and heading-aware path scoring.
Everything else (drone, event camera, planner fine-tuning) waits.

## 9. Data on this branch (`affordance/data/`, normally git-ignored)

| Folder | What |
|---|---|
| `dataset_train.npz`, `dataset_test.npz` | Built datasets behind metrics.json |
| `episodes/` | Current collection logs (.jsonl / .log / .npz) |
| `episodes_v1_frozen_bug/`, `episodes_v2_unfair_loop/`, `episodes_v3_parallel_overload/` | Earlier collections kept for reference; names say what was wrong with them (v3: running worlds in parallel froze robots and corrupted labels). Don't train on them |
| `eval/` | Closed-loop evaluation runs (drone comparisons, smoke tests) |
| `plots/` | Figures from `plot_episodes.py` / `plot_predictions.py` |
| `terrains/` | Generated training terrains `train_0..5` and held-out `test_0` |
