# Pitfalls (all hit while building this repo)

[日本語](../pitfalls.md) | English

1. **`pip install lerobot` alone is not enough.** Dataset features need the extra dependencies of `lerobot[dataset]` (`datasets` etc.). Without them: `'datasets' is required but not installed`. LeRobot 0.7.0 needs Python 3.12 or newer.
2. **ACT cannot be built without either images or `observation.environment_state`.** This repo feeds the target position as environment_state and uses no images.
3. **Solving IK on the measured hand position oscillates.** The PD tracking lags (the gap between command and measurement reached 2 rad), so accumulating commands from the lagged hand error went unstable. Solving on the commanded pose (kinematics only) reached 19 of 30 targets with 0 contacts.
4. **The scripted IK cannot reach some targets.** Local minima stuck at joint limits; the demo reached 19 of 30 (about 63%). Changing the speed (0.05 / 0.08 / 0.11 rad/step) made no difference. Demos keep only "success and no contact", and evaluation targets were narrowed to those the demo can reach (see the amendment in `docs/en/criteria.md`).
5. **Separate the evaluation seeds from training.** Demos use seeds 0–4999, evaluation 5000 and up.
6. **Keep action as absolute angles.** The environment moves by increments, so `env.step_abs` converts. The change per step is clipped at 0.15 rad.
7. **Get the action chunk with `delta_timestamps`.** Without `{"action": [i / fps for i in range(CHUNK)]}`, ACT learns only one step.
8. **On macOS you may see `objc: Class AVFFrameReceiver is implemented in both ...`.** A warning that the video libraries `av` and `cv2` overlap. With ffmpeg from Homebrew you may also see an `av`/ffmpeg overlap warning. Ignore all of them. This repo uses no video and they did not affect results.
9. **Always show the comparison with random actions.** The success count alone cannot tell whether the criterion is lax or the policy actually works.
