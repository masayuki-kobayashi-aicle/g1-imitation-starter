# Acceptance criteria (fixed before seeing results)

[日本語](../criteria.md) | English

Fixed on: 2026-12-07. These criteria were frozen before looking at any training result. Anything that misses them is reported as a miss in the README. They are rules of thumb for this repo, not an industry standard.

Evaluation: run ACT in closed loop for 50 steps on 30 targets not used in training.
Targets are taken from seed 5000 upward, keeping only **targets the IK demo can reach** (with no contact), until 30 are collected (see "Amendment" below).

| Item | Criterion |
|---|---|
| Success (hand within 3 cm of the target at the end of the episode) | 24/30 or more |
| Median final position error | 4 cm or less |
| Episodes where the arm penetrated another link or the table by 2 mm or more | 3/30 or less |
| Gap to random actions (successes) | 20 or more |

Reference value (no criterion): the success count of the IK demo itself. ACT does not exceed the demo.

## Amendment (2026-12-07, before ACT was evaluated)
The first version used "all 30 targets from seeds 5000–5029". We then found that the IK demo reaches only 19 of 30 (about 63%) (local minima stuck at joint limits; changing the speed made no difference). Asking ACT, which cannot beat its demos, for 24/30 is unreasonable, so **the targets were narrowed to those the demo can reach**. The numbers in the criteria were not changed. This amendment was made before ACT was ever evaluated. Targets IK cannot reach are not evaluated in this repo (stated as a limitation in the README).
