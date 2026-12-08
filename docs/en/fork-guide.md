# Fork it and use it for your own task

[日本語](../fork-guide.md) | English

This repo is a template for "import data → train ACT → measure in simulation". **It contains no solution to any task.** This page lists the places you touch and what to decide again when you change the task.

## Run it first (15 minutes)
1. `./run.sh setup` → `./run.sh gui`.
2. In "1 Data" of the GUI choose "Make sample NPZ" → "Import". Look at the plots and warnings.
3. "2 Train" → "3 Score". 12–20 sample episodes will not reach the criteria (12 episodes and 600 steps gave 6/30). **Number of demonstrations decides the result**; see it for yourself.

## Import your own data
- Format: `docs/en/data-format.md`. One `.npz` per episode (`state` (T,7), `env_state` (T,3), `action` (T,7)).
- In the GUI enter the folder under "Import my NPZ". From the command line: `./run.sh import <folder>`.
- After import you get the episode count, target range and joint trajectories. **Fix any warning before training** (degrees vs radians, action as increments, too-short episodes are checked).

## The 4 places to touch for your own task
| What to change | Where | Notes |
|---|---|---|
| Number and names of joints | `ARM_DIMS`, `ARM_NAMES`, `make_features` in `g1_imitation/data.py` | Assumes right arm 7 + gripper 0/1. `import_teleop.py`, `dataset_summary.py` and `act` in `policy.py` assume the same. For the gripper 0 is closed (`docs/en/data-format.md`) |
| Observation (images instead of the 3-D target) | `FEATURES` in `data.py`, `make_config` in `policy.py` | Images need video encoding and a GPU; beyond an introduction |
| Environment and success test | `g1_imitation/env.py` (`REACH_EPS` etc.) | Changes what the score measures |
| How scoring targets are chosen | `scripts/evaluate.py` | Currently only targets the IK demo can reach. For your task, decide a situation **not used in training** yourself |

## Fix the criteria before looking at results
Follow `docs/en/criteria.md`: decide criteria → train → look at the numbers. If you miss, say you missed. If you change criteria afterwards, record the date and the reason.

## Before going to the real robot
`docs/en/deploy.md`. The real-robot code is **unverified**. Only after the criteria are met in simulation.
