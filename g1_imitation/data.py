"""LeRobotDataset（v3 形式）の作成と読み込み。テレオペの取り込みも sim のデモも、ここを通す。

形式（docs/data-format.md）:
  observation.state             (7 または 8)  右腕の関節角 [rad]（肩ピッチ・ロール・ヨー、肘、手首ロール・ピッチ・ヨー）＋ あればグリッパー（0 が閉）
  observation.environment_state (3)  目標の位置 [m]（ワールド座標）。画像の代わりの入力
  action                        (7 または 8)  右腕の関節の目標角度 [rad]（絶対値）＋ あればグリッパーの指令（0 が閉）
"""
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

FPS = 50
ROBOT_TYPE = "unitree_g1_right_arm"
REPO_ID = "local/g1-reach-demos"
DEFAULT_ROOT = Path("data/g1-reach-demos")
ARM_DIMS = 7                  # 右腕の関節の数
GRIPPER_DIMS = (0, 1)         # グリッパーの次元の数。0 = なし、1 = 開閉の指令 1 つ
GRIPPER_CLOSED = 0.0          # グリッパーの値: 0 が閉じる。開く側の上限は機種の仕様で確かめる（このリポジトリでは未確認）
ARM_NAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
JOINT_NAMES = ARM_NAMES       # 互換のために残す（グリッパーなしの名前）


def make_features(gripper: int = 0) -> dict:
    """state / action は 右腕 7 + グリッパー（0 か 1）次元。env_state は目標の位置 3 次元。"""
    if gripper not in GRIPPER_DIMS:
        raise ValueError(f"gripper は {GRIPPER_DIMS} のどちらか: {gripper}")
    names = ARM_NAMES + ["gripper"] * gripper
    return {
        "observation.state": {"dtype": "float32", "shape": (ARM_DIMS + gripper,), "names": names},
        "observation.environment_state": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
        "action": {"dtype": "float32", "shape": (ARM_DIMS + gripper,), "names": names},
    }


FEATURES = make_features(0)
TASK = "reach the target with the right hand"


def create_dataset(root: Path = DEFAULT_ROOT, gripper: int = 0) -> LeRobotDataset:
    return LeRobotDataset.create(REPO_ID, FPS, make_features(gripper), root=Path(root), robot_type=ROBOT_TYPE, use_videos=False)


def add_episode(ds: LeRobotDataset, state, env_state, action) -> None:
    """1 エピソード分（同じ長さの 3 配列）を書く。形が、データセットの作りと違えば、書く前に止める。"""
    state, env_state, action = (np.asarray(x, np.float32) for x in (state, env_state, action))
    n, d = len(state), ds.meta.features["observation.state"]["shape"][0]
    if not (len(env_state) == len(action) == n and state.shape[1:] == (d,) and env_state.shape[1:] == (3,)
            and action.shape[1:] == (d,)):
        raise ValueError(f"形が違う: state {state.shape}, env_state {env_state.shape}, action {action.shape}（state・action は (T,{d}) のはず）")
    for i in range(n):
        ds.add_frame({"observation.state": state[i], "observation.environment_state": env_state[i],
                      "action": action[i], "task": TASK})
    ds.save_episode()
