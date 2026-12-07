"""スクリプトのデモ: ヤコビアン IK（減衰最小二乗）で右腕を目標へ伸ばす軌道を作る。
実際のテレオペの代わりに使う。「やり方」の例であって、課題の解法ではない（到達だけ）。"""
import mujoco
import numpy as np

from g1_imitation.env import REACH_EPS, G1ReachEnv

IK_GAIN = 1.0       # 手先の誤差に掛ける比例ゲイン
IK_DAMPING = 0.05   # 減衰最小二乗の λ（特異姿勢で暴れない）
DEMO_MAX_STEP = 0.05  # 1 ステップの関節変化の上限 [rad]。env の上限（0.15）より遅くして PD の追従遅れを小さくする


def ik_step(env: G1ReachEnv, kin: mujoco.MjData) -> np.ndarray:
    """指令した姿勢（env.cmd）から、目標へ近づく関節の変化量（rad、7 個）を返す。
    実測の手先ではなく、指令の姿勢の上で IK を解く。実測を使うと、PD の追従遅れで指令が積み上がって発振する。"""
    kin.qpos[env.q_adr] = env.q_hold
    kin.qpos[env.q_adr[env.arm_idx]] = env.cmd
    mujoco.mj_forward(env.m, kin)
    jac = np.zeros((3, env.m.nv))
    mujoco.mj_jacSite(env.m, kin, jac, None, env.site)
    j = jac[:, env.v_adr[env.arm_idx]]
    err = env.target - kin.site_xpos[env.site]
    dq = j.T @ np.linalg.solve(j @ j.T + IK_DAMPING**2 * np.eye(3), IK_GAIN * err)
    return np.clip(dq, -DEMO_MAX_STEP, DEMO_MAX_STEP)


def rollout_demo(env: G1ReachEnv, seed: int) -> dict:
    """1 エピソード。state / env_state / action（絶対角度）と、成功・接触の有無を返す。"""
    obs, _ = env.reset(seed=seed)
    kin = mujoco.MjData(env.m)
    states, targets, actions, collided, dist = [], [], [], False, None
    for _ in range(env.max_steps):
        q = obs["observation"][:7]
        cmd = np.clip(env.cmd + ik_step(env, kin), env.arm_range[:, 0], env.arm_range[:, 1])
        states.append(q.copy()); targets.append(obs["desired_goal"].copy()); actions.append(cmd.astype(np.float32))
        obs, _, _, truncated, info = env.step_abs(cmd)
        collided |= info["collision"]
        dist = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        if truncated:
            break
    return {"state": np.array(states, np.float32), "env_state": np.array(targets, np.float32),
            "action": np.array(actions, np.float32), "success": dist <= REACH_EPS, "collided": collided, "dist": dist}
