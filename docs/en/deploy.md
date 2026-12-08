# Deploying to the real robot (unverified)

[日本語](../deploy.md) | English

**This ACT policy has never been run on a real G1. Only the simulation was run.**

The design is the same as `docs/deploy.md` of the sibling repo [g1-reach-rl-starter](https://github.com/masayuki-kobayashi-aicle/g1-reach-rl-starter) (`g1_imitation/deploy.py` is a copy of that control loop with the policy swapped for ACT).

- With the stock standing controller keeping the robot upright, the 14 arm joints (15–28) are borrowed through `rt/arm_sdk`. The 7 right-arm joints follow the policy; the left arm holds its starting angles.
- The waist is held by reading the target, kp and kd the standing controller publishes on `rt/lowcmd`. Nothing is written to the legs. The hands are not moved.
- On the real robot, joints approach ACT's target angles by only 0.015 rad per step (0.15 in the sim). That is 10 times slower than in training and does not match ACT's action chunk (0.2 s). This combination has not been tested.
- The target position is given by hand with `TARGET="x y z"` (pelvis frame). There is no perception. Table size, pelvis height and PD gains are placeholders.

Install `unitree_sdk2_python` separately (see the end of `requirements.txt`). `./run.sh real <iface>` shows an "unverified" warning and sends nothing until a human types `yes`.
First run the same control loop in the sim with `./run.sh sim` and confirm `status: reached`.
