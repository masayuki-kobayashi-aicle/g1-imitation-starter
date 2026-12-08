"""LeRobotDataset で ACT を学習する（CPU で数分）。

使い方: python scripts/train.py --steps 3000   → runs/act/ に方策と正規化の設定を保存
学習は LeRobot の ACTPolicy.forward（損失は L1 + KL）をそのまま使う、最小のループ。
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from g1_imitation.data import DEFAULT_ROOT, FPS, REPO_ID
from g1_imitation.policy import CHUNK, make_config

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(DEFAULT_ROOT))
ap.add_argument("--out", default="runs/act")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
if not Path(args.data).exists():
    raise SystemExit(f"{args.data} が無い。先に ./run.sh gen（または import）")
torch.manual_seed(args.seed)

# 行動は「いまから CHUNK 個先まで」をまとめて学習する（ACT の action chunking）
ds = LeRobotDataset(REPO_ID, root=args.data, delta_timestamps={"action": [i / FPS for i in range(CHUNK)]})
cfg = make_config(ds.meta.features)
policy = ACTPolicy(cfg)
pre, post = make_pre_post_processors(cfg, dataset_stats=ds.meta.stats)
opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
LOG_EVERY = 50
CKPT_STEPS = sorted({0, max(args.steps // 10, 1), args.steps})  # 学習前・途中・完了の 3 点を残す（画面で見比べるため）


def save(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(path); pre.save_pretrained(path); post.save_pretrained(path)


def write_log(steps, losses, done) -> None:
    """学習の経過（損失）を JSON に書く。画面が読む。書きかけを読ませないよう、置き換えで書く。"""
    tmp = out / "loss.json.tmp"
    tmp.write_text(json.dumps({"steps": steps, "loss": losses, "total": args.steps, "ckpts": CKPT_STEPS, "done": done}))
    os.replace(tmp, out / "loss.json")


print(f"episodes={ds.meta.total_episodes} frames={ds.meta.total_frames} params={sum(p.numel() for p in policy.parameters())}")

save(out / "checkpoints" / "step_0000")  # 学習前（初期化したまま）
write_log([], [], False)
policy.train()
step, t0, log_steps, log_loss, window = 0, time.time(), [], [], []
while step < args.steps:
    for batch in loader:
        loss, info = policy.forward(pre(batch))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step(); step += 1
        window.append(loss.item())
        if step % LOG_EVERY == 0:
            log_steps.append(step); log_loss.append(sum(window) / len(window)); window = []
            write_log(log_steps, log_loss, False)
        if step in CKPT_STEPS:
            save(out / "checkpoints" / f"step_{step:04d}")
        if step % 200 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f}  l1 {info.get('l1_loss', float('nan')):.4f}  {time.time() - t0:.0f}s", flush=True)
        if step >= args.steps:
            break
save(out)
(out / "train_meta.json").write_text(json.dumps({"data": Path(args.data).name, "steps": args.steps, "episodes": ds.meta.total_episodes}))
write_log(log_steps, log_loss, True)
print("saved:", out)
