"""LeRobotDataset（v3 形式）の作成と読み込み。テレオペの取り込みも sim のデモも、ここを通す。

形式（docs/data-format.md）:
  observation.state             (7)  右腕の関節角 [rad]（肩ピッチ・ロール・ヨー、肘、手首ロール・ピッチ・ヨー）
  observation.environment_state (3)  目標の位置 [m]（ワールド座標）。画像の代わりの入力
  action                        (7)  右腕の関節の目標角度 [rad]（絶対値）
"""
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

FPS = 50
ROBOT_TYPE = "unitree_g1_right_arm"
REPO_ID = "local/g1-reach-demos"
DEFAULT_ROOT = Path("data/g1-reach-demos")
JOINT_NAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
    "observation.environment_state": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    "action": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
}
TASK = "reach the target with the right hand"


def create_dataset(root: Path = DEFAULT_ROOT) -> LeRobotDataset:
    return LeRobotDataset.create(REPO_ID, FPS, FEATURES, root=Path(root), robot_type=ROBOT_TYPE, use_videos=False)


def add_episode(ds: LeRobotDataset, state, env_state, action) -> None:
    """1 エピソード分（同じ長さの 3 配列）を書く。形が違えば、書く前に止める。"""
    state, env_state, action = (np.asarray(x, np.float32) for x in (state, env_state, action))
    n = len(state)
    if not (len(env_state) == len(action) == n and state.shape[1:] == (7,) and env_state.shape[1:] == (3,)
            and action.shape[1:] == (7,)):
        raise ValueError(f"形が違う: state {state.shape}, env_state {env_state.shape}, action {action.shape}")
    for i in range(n):
        ds.add_frame({"observation.state": state[i], "observation.environment_state": env_state[i],
                      "action": action[i], "task": TASK})
    ds.save_episode()
