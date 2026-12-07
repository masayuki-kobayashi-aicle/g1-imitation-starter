"""学習した ACT を sim または実機で動かす。使い方: ./run.sh sim / ./run.sh real <iface>

実機（--robot）は **未検証**。画面に注意を出し、`yes` の入力を人が打つまで何も送らない（自動で答えない）。
"""
import argparse
import sys

from g1_imitation.deploy import SimBackend, UnitreeBackend, run
from g1_imitation.env import G1ReachEnv
from g1_imitation.policy import load_policy

XML = "models/unitree-g1-mujoco/assets/scene_33dof.xml"
WARNING = """
==================== 未検証（実機） ====================
この ACT 方策を、実機の G1 で動かしたことはありません。動かしたのは sim だけです。
- 純正の立位制御が動いていて、G1 が安定して立っていること
- 右腕の周りに人・物が無いこと。すぐ止められる人（非常停止）が横にいること
- 目標位置は手で与えた値（知覚は無い）。机の寸法・PD ゲインは仮の値
=======================================================
続けるなら yes と入力して Enter（それ以外は中止）: """

ap = argparse.ArgumentParser()
ap.add_argument("--target", type=float, nargs=3, default=[0.45, -0.20, 0.15], help="骨盤座標の目標 x y z [m]")
ap.add_argument("--model", default="runs/act")
ap.add_argument("--robot", default=None, help="実機のネットワークインターフェース名。無ければ sim")
args = ap.parse_args()

env, bundle = G1ReachEnv(XML), load_policy(args.model)
if args.robot is None:
    result = run(SimBackend(env), bundle, env, args.target)
else:
    if input(WARNING).strip() != "yes":
        sys.exit("中止（何も送っていない）")
    result = run(UnitreeBackend(args.robot), bundle, env, args.target, real=True)
print(result)
