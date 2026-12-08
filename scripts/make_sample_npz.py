"""取り込みの練習用に、NPZ のサンプルを作る（形式の見本。中身は sim の IK のデモ）。

使い方: python scripts/make_sample_npz.py [--episodes 20] [--out data/sample_npz]
自分のテレオペのデータも、この npz と同じ形（state (T,7)、env_state (T,3)、action (T,7)）にすれば取り込める。docs/data-format.md。
"""
import argparse
from pathlib import Path

import numpy as np

from g1_imitation.demo import rollout_demo
from g1_imitation.env import G1ReachEnv

XML = "models/unitree-g1-mujoco/assets/scene_33dof.xml"
MAX_SEED = 5000  # これ以降は評価用

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--out", default="data/sample_npz")
args = ap.parse_args()
if not Path(XML).exists():
    raise SystemExit(f"{XML} が無い。先に ./run.sh fetch")
if not 1 <= args.episodes <= 1000:
    raise SystemExit("--episodes は 1〜1000")
out = Path(args.out)
if out.exists() and any(out.glob("*.npz")):
    raise SystemExit(f"{out} に npz が既にある。消すか別の --out を指定する（上書きしない）")
out.mkdir(parents=True, exist_ok=True)
env, kept = G1ReachEnv(XML), 0
for seed in range(MAX_SEED):
    if kept >= args.episodes:
        break
    ep = rollout_demo(env, seed)
    if ep["success"] and not ep["collided"]:
        np.savez(out / f"ep_{kept:04d}.npz", state=ep["state"], env_state=ep["env_state"], action=ep["action"]); kept += 1
print(f"saved: {out}  episodes={kept}")
