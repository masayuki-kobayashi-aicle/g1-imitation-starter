"""sim で IK のデモを作り、LeRobotDataset に書く（テレオペのデータの代わり）。

使い方: python scripts/gen_demos.py --episodes 200
成功し、かつ接触しなかったデモだけを残す。シード 0 から順に使う（評価は 5000 以降なので重ならない）。
"""
import argparse
import shutil
from pathlib import Path

from g1_imitation.data import DEFAULT_ROOT, add_episode, create_dataset
from g1_imitation.demo import rollout_demo
from g1_imitation.env import G1ReachEnv

XML = "models/unitree-g1-mujoco/assets/scene_33dof.xml"
MAX_SEED = 5000  # これ以降は評価用

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--root", default=str(DEFAULT_ROOT))
args = ap.parse_args()
if not Path(XML).exists():
    raise SystemExit(f"{XML} が無い。先に ./run.sh fetch")
if args.episodes > MAX_SEED:
    raise SystemExit(f"--episodes は {MAX_SEED} 以下（評価のシードと重ねない）")
if Path(args.root).exists():
    shutil.rmtree(args.root)  # 作り直し。取り込んだデータを消さないよう、既定の場所は demos 専用

env, ds, kept, skipped = G1ReachEnv(XML), create_dataset(Path(args.root)), 0, 0
for seed in range(MAX_SEED):
    if kept >= args.episodes:
        break
    ep = rollout_demo(env, seed)
    if ep["success"] and not ep["collided"]:
        add_episode(ds, ep["state"], ep["env_state"], ep["action"]); kept += 1
    else:
        skipped += 1
ds.finalize()
print(f"saved: {args.root}  saved={kept}（試行 {kept + skipped} 本のうち、IK の失敗か接触で {skipped} 本は捨てた）  episodes={kept}  frames={kept * env.max_steps}")
