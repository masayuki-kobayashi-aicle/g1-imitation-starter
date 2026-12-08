"""sim で方策を動かし、数値で判定する（docs/criteria.md の基準）。

使い方: python scripts/evaluate.py            # runs/act の ACT を、ランダムと並べて評価
        python scripts/evaluate.py --model runs/act --episodes 30
評価の目標は、シード 5000 以降で「IK のお手本が届く目標」を順に集める（学習のシードは 0〜4999）。
"""
import argparse
import json
from pathlib import Path

import numpy as np

from g1_imitation.demo import rollout_demo
from g1_imitation.env import REACH_EPS, G1ReachEnv
from g1_imitation.policy import act, load_policy

XML = "models/unitree-g1-mujoco/assets/scene_33dof.xml"
EVAL_SEED_START = 5000
# docs/criteria.md の基準（結果を見る前に決めた値）
MIN_SUCCESS, MAX_MEDIAN_ERR, MAX_COLLISION_EPS, MIN_GAP_TO_RANDOM = 24, 0.04, 3, 20


def pick_seeds(env, n):
    seeds, scanned = [], 0
    s = EVAL_SEED_START
    while len(seeds) < n:
        ep = rollout_demo(env, s)
        scanned += 1
        if ep["success"] and not ep["collided"]:
            seeds.append(s)
        s += 1
    return seeds, scanned


def run_episode(env, seed, choose):
    obs, _ = env.reset(seed=seed)
    collided = False
    for _ in range(env.max_steps):
        obs, _, _, truncated, info = env.step_abs(choose(obs)) if choose.abs else env.step(choose(obs))
        collided |= info["collision"]
        if truncated:
            break
    return float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])), collided


def per_seed(seeds, results):
    return [{"seed": s, "final_m": d, "collided": bool(c)} for s, (d, c) in zip(seeds, results)]


def summarize(name, results):
    dists = np.array([d for d, _ in results])
    return {"name": name, "episodes": len(results), "success": int((dists <= REACH_EPS).sum()),
            "median_err_m": float(np.median(dists)), "collision_episodes": int(sum(c for _, c in results))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/act")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--out", default="runs/eval.json")
    args = ap.parse_args()
    if not Path(XML).exists():
        raise SystemExit(f"{XML} が無い。先に ./run.sh fetch")
    env = G1ReachEnv(XML)
    seeds, scanned = pick_seeds(env, args.episodes)
    print(f"評価の目標: {len(seeds)} 個（IK のお手本が届いたのは、{scanned} 個中 {len(seeds)} 個）")

    policy, pre, post = load_policy(args.model)
    def act_fn(obs):
        return act(policy, pre, post, obs["observation"][:7], obs["desired_goal"])
    act_fn.abs = True
    rng = np.random.default_rng(0)
    def random_fn(obs):
        return rng.uniform(-1, 1, 7)
    random_fn.abs = False

    rows, detail = [], {}
    for name, fn in (("ACT", act_fn), ("random", random_fn)):
        res = []
        for s in seeds:
            if name == "ACT":
                policy.reset()
            res.append(run_episode(env, s, fn))
        rows.append(summarize(name, res)); detail[name] = per_seed(seeds, res)
    act_r, rnd_r = rows
    checks = {
        f"成功 {act_r['success']}/{act_r['episodes']}（基準 {MIN_SUCCESS} 以上）": act_r["success"] >= MIN_SUCCESS,
        f"最終位置誤差の中央値 {act_r['median_err_m'] * 100:.1f} cm（基準 {MAX_MEDIAN_ERR * 100:.0f} cm 以下）":
            act_r["median_err_m"] <= MAX_MEDIAN_ERR,
        f"接触したエピソード {act_r['collision_episodes']}（基準 {MAX_COLLISION_EPS} 以下）":
            act_r["collision_episodes"] <= MAX_COLLISION_EPS,
        f"ランダムとの差 {act_r['success'] - rnd_r['success']}（基準 {MIN_GAP_TO_RANDOM} 以上）":
            act_r["success"] - rnd_r["success"] >= MIN_GAP_TO_RANDOM,
    }
    print(f"\n{'方策':8s} {'成功':>8s} {'誤差中央値':>10s} {'接触ep':>7s}")
    for r in rows:
        print(f"{r['name']:8s} {r['success']:>4d}/{r['episodes']:<3d} {r['median_err_m'] * 100:>8.1f}cm {r['collision_episodes']:>7d}")
    print()
    for k, ok in checks.items():
        print(("達成  " if ok else "未達  ") + k)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"seeds": seeds, "ik_scanned": scanned, "rows": rows, "per_seed": detail,
                                          "checks": {k: bool(v) for k, v in checks.items()}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
