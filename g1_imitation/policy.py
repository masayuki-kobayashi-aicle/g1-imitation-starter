"""ACT（LeRobot 実装）の組み立てと読み込み。画像なし: 入力は関節角（state）と目標位置（environment_state）。
CPU で回るよう小さくしてある（Transformer の幅 128、エンコーダ 2 層）。"""
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.types import FeatureType
from lerobot.policies.act import ACTConfig, ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.feature_utils import dataset_to_policy_features

from g1_imitation.data import ARM_DIMS, GRIPPER_CLOSED

CHUNK = 10  # 1 回の推論で出す行動の数（50 Hz なので 0.2 秒分）
STATE_KEY, ENV_KEY = "observation.state", "observation.environment_state"


def make_config(dataset_features: dict) -> ACTConfig:
    feats = dataset_to_policy_features(dataset_features)
    outputs = {k: f for k, f in feats.items() if f.type is FeatureType.ACTION}
    inputs = {k: f for k, f in feats.items() if k not in outputs}
    return ACTConfig(
        input_features=inputs, output_features=outputs, chunk_size=CHUNK, n_action_steps=CHUNK,
        dim_model=128, n_heads=4, dim_feedforward=512, n_encoder_layers=2, n_decoder_layers=1,
        latent_dim=16, n_vae_encoder_layers=2, use_vae=True, pretrained_backbone_weights=None,
        device="cpu", push_to_hub=False)


def load_policy(path: str | Path):
    """学習済みの方策と、前処理・後処理（正規化）を読む。"""
    policy = ACTPolicy.from_pretrained(str(path)).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path))
    return policy, pre, post


@torch.no_grad()
def act_full(policy, pre, post, state: np.ndarray, target: np.ndarray) -> np.ndarray:
    """観測 1 つ → 指令の全部（右腕 7 + あればグリッパー）。内部で行動のキュー（CHUNK 個）を使う。
    グリッパー入りで学習した方策に sim の観測（腕のみ）を渡すときは、グリッパーの状態を「閉」で埋める。"""
    d = policy.config.robot_state_feature.shape[0]
    state = np.concatenate([np.asarray(state, np.float32), np.full(d - len(state), GRIPPER_CLOSED, np.float32)])
    batch = {STATE_KEY: torch.as_tensor(state, dtype=torch.float32)[None],
             ENV_KEY: torch.as_tensor(target, dtype=torch.float32)[None]}
    return post(policy.select_action(pre(batch)))[0].numpy()


def act(policy, pre, post, state: np.ndarray, target: np.ndarray) -> np.ndarray:
    """観測 1 つ → 右腕の関節の目標角度（7 個）。sim には腕しか無いので、グリッパーの指令は捨てる。"""
    return act_full(policy, pre, post, state, target)[:ARM_DIMS]
