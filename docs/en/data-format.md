# Data format (the import interface)

[日本語](../data-format.md) | English

Training takes the LeRobotDataset v3 format (`lerobot==0.7.0`), written by `g1_imitation/data.py`. Both the simulated demos and real teleop data go in this same shape.

| Key | Shape | Contents |
|---|---|---|
| `observation.state` | (7,) or (8,) float32 | Right-arm joint angles [rad]: shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw. If there is a gripper, the **8th value is the current gripper value** |
| `observation.environment_state` | (3,) float32 | Target position [m], in world coordinates in this repo. Input used instead of images |
| `action` | (7,) or (8,) float32 | Target joint angles of the right arm [rad]. **Absolute values** (not increments). If there is a gripper, the **8th value is the gripper command** |

**For the gripper, 0 means closed.** The open-side maximum (0–1, an angle, or a force) depends on the device and was not verified in this repo. Check your device's spec and use the same unit in `state` and `action`.

The gripper is **not a separate file**. ACT outputs the arm and gripper commands together as one vector for the next 10 steps. Keeping them in the same NPZ on the same time axis avoids frame misalignment. Use the same gripper setting (7 or 8 columns) in every episode; mixing them stops the import.

fps is 50. One episode = one reach. `use_videos=False` (no images).

## Importing your own data
1. Make one `.npz` per episode with keys `state` (T,7), `env_state` (T,3), `action` (T,7), all with the same T. With a gripper, make `state` and `action` (T,8) (column 8 is the gripper).
2. `./run.sh import <npz folder> --root data/teleop` turns them into a LeRobotDataset. If any file has the wrong shape or contains NaN, nothing is written and the import stops.
3. `./run.sh train --data data/teleop` trains on it.

The GUI (`./run.sh gui`) can do the same. Sample NPZ files come from `./run.sh sample` (with a gripper column: `./run.sh sample --gripper`; the values are dummies). After import you get the episode count, joint trajectories and warnings such as unit mix-ups.

## From Unitree teleop data (the avp_teleoperate JSON)
- Unitree's [unitree_IL_lerobot](https://github.com/unitreerobotics/unitree_IL_lerobot) converts the JSON to a LeRobotDataset (not included here because its license could not be determined automatically).
- The converted data has 14 arm joints plus the hands. Take the 7 right-arm columns, append the column of the hand (gripper) you use as column 8, and make `state` and `action`. **Check the column order in that repo's `ROBOT_CONFIGS` (per-robot settings).** It was not verified here.
- If action is an increment rather than a target angle, accumulate it into absolute values.
- For an image-based ACT, add images to `features` and set `use_videos=True`. That needs video encoding and a GPU, which goes beyond an introduction.

## Simulation scoring and the gripper
The simulated G1 here has no gripper actuation. Training works with the gripper column, but in the sim the gripper state is filled with "closed (0)" and the output gripper command is discarded (`act` in `g1_imitation/policy.py`). **Whether the gripper command matches the demonstrations cannot be measured in simulation.**
