"""実際のテレオペのデータを、LeRobotDataset に取り込む入口。形式は docs/data-format.md。

使い方: python scripts/import_teleop.py <npz を置いたフォルダ> [--root data/teleop] [--replace]
フォルダの *.npz を 1 つ 1 エピソードとして読む。各 npz に state (T,7)、env_state (T,3)、action (T,7)。
Unitree の avp_teleoperate の JSON は、先に unitree_IL_lerobot で変換してから、右腕の 7 関節を npz に抜く（docs/data-format.md）。
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from g1_imitation.data import add_episode, create_dataset

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--root", default="data/teleop")
ap.add_argument("--replace", action="store_true", help="取り込み先が既にあれば消して作り直す（LeRobotDataset のフォルダだけ）")
args = ap.parse_args()
files = sorted(Path(args.src).glob("*.npz"))
if not files:
    raise SystemExit(f"{args.src} に *.npz が無い")
root = Path(args.root)
if root.exists() and not args.replace:
    raise SystemExit(f"{args.root} が既にある。--replace で作り直すか、別の --root を指定する")
if root.exists() and not (root / "meta" / "info.json").exists():
    raise SystemExit(f"{args.root} は LeRobotDataset ではないので消さない")

# 書く前に全ファイルを検査する（途中で止まって半端なデータセットが残るのを避ける）
episodes = []
for f in files:
    z = np.load(f)
    missing = {"state", "env_state", "action"} - set(z.files)
    if missing:
        raise SystemExit(f"{f.name}: キーが足りない {sorted(missing)}")
    if not all(np.isfinite(z[k]).all() for k in ("state", "env_state", "action")):
        raise SystemExit(f"{f.name}: nan か inf が入っている")
    s_, e_, a_ = z["state"], z["env_state"], z["action"]
    if not (len(s_) == len(e_) == len(a_) and s_.shape[1:] == (7,) and e_.shape[1:] == (3,) and a_.shape[1:] == (7,)):
        raise SystemExit(f"{f.name}: 形が違う（state (T,7)、env_state (T,3)、action (T,7)）: {s_.shape}, {e_.shape}, {a_.shape}")
    episodes.append((f.name, s_, e_, a_))

if root.exists():
    shutil.rmtree(root)  # 検査はすべて済んだ後に消す
ds = create_dataset(root)
for name, s, e, a in episodes:
    try:
        add_episode(ds, s, e, a)
    except ValueError as err:
        raise SystemExit(f"{name}: {err}")
ds.finalize()
print(f"saved: {args.root}  episodes={len(episodes)}  frames={sum(len(e[1]) for e in episodes)}")
