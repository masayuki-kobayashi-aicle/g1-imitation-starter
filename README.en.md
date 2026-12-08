# g1-imitation-starter

[日本語](README.md) | English

A minimal pipeline for the right arm of the Unitree G1: **import teleop data → train ACT → run it in simulation and score it with numbers.** MuJoCo simulation only, runs on CPU (about 7 minutes from `setup` to `eval` on a clean clone).
This is an **introduction to the tools and steps of imitation learning**. It does not solve grasping, carrying or assembly tasks. The only task is reaching a target with the hand.
Reinforcement-learning sibling repo: [g1-reach-rl-starter](https://github.com/masayuki-kobayashi-aicle/g1-reach-rl-starter) (same environment, SAC + HER).

> The GUI has a 日本語 / English switch (top right; `?lang=en` also works). English docs are in `docs/en/`. Log lines printed by the scripts (shown in the GUI run log) are still Japanese. `AGENTS.md` has English instructions you can hand to an LLM assistant.

## The imitation-learning flow and what is in scope

| # | Step | In this repo |
|---|---|---|
| 1 | Collect demonstrations (a human moves the robot, e.g. teleoperation) | **Not included.** Collect them your own way |
| 2 | Save them (state / env_state / action in NPZ files; an optional gripper is column 8 of state and action, 0 = closed) | Format and sample provided (`docs/en/data-format.md`, `./run.sh sample`) |
| 3 | Check the data (count, units, jumps) | Yes (warnings in the GUI) |
| 4 | Train (ACT) | Yes |
| 5 | Measure in simulation | Yes (reaching task only) |
| 6 | Run on the real robot | **Unverified** (`docs/en/deploy.md`) |

If the score is low, add demonstrations and repeat 4 and 5.

## Run it (one command at a time, in bash)
Python 3.12 is the tested version (3.13+ is untested). Tested on macOS (Apple Silicon) only; Linux and Windows are untested.
```bash
./run.sh setup   # venv and dependencies (includes torch; a few minutes)
./run.sh fetch   # the official G1 MuJoCo model (about 54 MB)
./run.sh gen     # IK demos in simulation (default 200 attempts, about 2 min). Failed or colliding attempts are dropped, so fewer are saved (e.g. 30 -> about 15)
./run.sh train   # train ACT on CPU (about 3 min). Ignore the "objc: Class AVF..." warning on macOS (docs/en/pitfalls.md, item 8)
./run.sh eval    # score in simulation, next to a random policy
./run.sh gui     # browser UI at http://127.0.0.1:8765. Stays in the foreground; stop with Ctrl+C
./run.sh view    # MuJoCo viewer showing the trained ACT moving the arm
./run.sh sample [--gripper]   # make practice NPZ files in data/sample_npz
./run.sh import <npz folder>  # import your own teleop data (docs/en/data-format.md)
./run.sh real <iface>         # real robot. Unverified: sends nothing until a human types yes
```
With your own data: `./run.sh import <folder>` then `./run.sh train --data data/teleop`. To adapt the task, see `docs/en/fork-guide.md`. **Too few demonstrations will not reach the criteria** (12 sample episodes and 600 steps give 6/30).

Quick check: `./run.sh gen --episodes 30` and `./run.sh train --steps 300` take about 2 minutes. On a fresh clone this saved about 15 episodes and `eval` gave ACT 3/30, median error 8.1 cm, which **misses the criteria**. That is expected with so little data, not a failure. The 28/30 below is with the default settings (200 attempts, 3000 steps).

## Result (2026-12-07, 30 evaluation targets)
The criteria were fixed before seeing results (`docs/en/criteria.md`).

| Item | ACT | Random | Criterion |
|---|---|---|---|
| Success (hand within 3 cm of the target at the end) | 28/30 | 0/30 | ≥ 24 → met |
| Median final position error | 1.5 cm | 33.2 cm | ≤ 4 cm → met |
| Episodes with contact (penetration ≥ 2 mm) | 0 | 7 | ≤ 3 → met |
| Gap to random (successes) | 28 | — | ≥ 20 → met |

Training: 200 demo episodes (10k frames), ACT with about 1.07M parameters, 3000 steps, batch 64, about 3 minutes on CPU. Evaluation targets use seeds 5000 and up (training uses 0–4999). Numbers vary with dependency versions and seeds. **Training and evaluation were each run only once.**

## Limitations (honestly)
- The GUI listens on 127.0.0.1 only and never moves the real robot.
- **Never run on a real robot.** The deploy code is copied from the sibling repo; ACT was only run in simulation. There is no perception to get the target position.
- **The demonstrations are scripted IK, not human teleop.** There is one way to move and none of the variation in human data. How well ACT does on human data is untested.
- Evaluation covers only targets the IK demo can reach (30 of 47).
- No images: the target position is given directly, so this is not "see and act" imitation learning.
- Legs and waist are locked (idealized). Table size, pelvis height and PD gains are placeholders, not measurements.
- One ACT configuration (chunk 10, width 128) was tried; there is no comparison with others.

## License and third-party items
MIT. LeRobot and MuJoCo are Apache-2.0 dependencies. The license of the G1 MuJoCo model (`lerobot/unitree-g1-mujoco`), fetched at run time, is **unconfirmed**; see `docs/en/third-party.md`.

## References
- [LeRobot](https://github.com/huggingface/lerobot) (ACT, LeRobotDataset; Apache-2.0)
- [unitree_IL_lerobot](https://github.com/unitreerobotics/unitree_IL_lerobot)
- [lerobot/unitree-g1-mujoco](https://huggingface.co/lerobot/unitree-g1-mujoco)
- ACT: Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (2023)
