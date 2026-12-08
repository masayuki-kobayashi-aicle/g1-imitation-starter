"""MuJoCo の画面で、学習済み ACT が G1 の右腕を動かすのを見る。赤い球が目標。窓を閉じるまで、評価と同じ目標を順に繰り返す。

使い方: ./run.sh view [--kind ACT|random] [--seed 5001]
macOS は mjpython で起動する（run.sh が選ぶ）。
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from g1_imitation.env import G1ReachEnv
from g1_imitation.policy import load_policy
from g1_imitation.rollout import KINDS, XML, add_marker, rollout, set_camera

STEP_SECONDS = 0.02  # 1 ステップ = 20 ms（実時間の速さ）
HOLD_SECONDS = 1.5
DEFAULT_SEEDS = list(range(5000, 5030))

ap = argparse.ArgumentParser()
ap.add_argument("--kind", default="ACT", choices=KINDS)
ap.add_argument("--seed", type=int, default=None, help="この目標だけを繰り返す。無ければ評価の目標を順に")
ap.add_argument("--model", default="runs/act")
args = ap.parse_args()
if not Path(XML).exists():
    raise SystemExit(f"{XML} が無い。先に ./run.sh fetch")
if args.kind == "ACT" and not Path(args.model, "config.json").exists():
    raise SystemExit(f"{args.model} が無い。先に ./run.sh train")
ev = Path("runs/eval.json")
seeds = [args.seed] if args.seed is not None else (json.loads(ev.read_text())["seeds"] if ev.exists() else DEFAULT_SEEDS)

env = G1ReachEnv(XML)
bundle = load_policy(args.model) if args.kind == "ACT" else None
with mujoco.viewer.launch_passive(env.m, env.d) as v:
    set_camera(v.cam)

    def on_step(e, target, t, d):
        with v.lock():
            v.user_scn.ngeom = 0
            add_marker(v.user_scn, target)
        v.sync()
        time.sleep(STEP_SECONDS)

    i = 0
    while v.is_running():
        seed = seeds[i % len(seeds)]
        res = rollout(env, bundle, args.kind, seed, on_step)
        print(f"{args.kind} seed={seed}  最終誤差 {res['final'] * 100:.1f} cm  {'到達' if res['success'] else '未到達'}", flush=True)
        t0 = time.time()
        while v.is_running() and time.time() - t0 < HOLD_SECONDS:
            time.sleep(0.05)
        i += 1
