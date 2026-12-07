"""LeRobotDataset で ACT を学習する（CPU で数分）。

使い方: python scripts/train.py --steps 3000   → runs/act/ に方策と正規化の設定を保存
学習は LeRobot の ACTPolicy.forward（損失は L1 + KL）をそのまま使う、最小のループ。
"""
import argparse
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
print(f"episodes={ds.meta.total_episodes} frames={ds.meta.total_frames} params={sum(p.numel() for p in policy.parameters())}")

policy.train()
step, t0 = 0, time.time()
while step < args.steps:
    for batch in loader:
        loss, info = policy.forward(pre(batch))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step(); step += 1
        if step % 200 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f}  l1 {info.get('l1_loss', float('nan')):.4f}  {time.time() - t0:.0f}s", flush=True)
        if step >= args.steps:
            break
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
policy.save_pretrained(out); pre.save_pretrained(out); post.save_pretrained(out)
print("saved:", out)
