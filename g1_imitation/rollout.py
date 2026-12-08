"""1 エピソードを sim で動かす共通の関数（お手本・ACT・ランダム）。Web 画面（scripts/gui.py）と MuJoCo の画面（scripts/view.py）が使う。"""
import mujoco
import numpy as np

from g1_imitation.demo import ik_step
from g1_imitation.env import REACH_EPS, G1ReachEnv
from g1_imitation.policy import act

XML = "models/unitree-g1-mujoco/assets/scene_33dof.xml"
CAMERA = {"lookat": [0.3, -0.15, 1.0], "distance": 1.5, "azimuth": 150, "elevation": -15}
MARKER_RADIUS, MARKER_RGBA = 0.03, np.array([1.0, 0.2, 0.2, 1.0], np.float32)
KINDS = ("demo", "ACT", "random")  # demo = お手本（IK）、ACT = 学習した方策、random = 比較用


def set_camera(cam) -> None:
    cam.lookat[:] = CAMERA["lookat"]
    cam.distance, cam.azimuth, cam.elevation = CAMERA["distance"], CAMERA["azimuth"], CAMERA["elevation"]


def add_marker(scene, pos) -> None:
    """目標の位置に赤い球を描く（物理には影響しない）。"""
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([MARKER_RADIUS, 0, 0]),
                        np.asarray(pos, float), np.eye(3).flatten(), MARKER_RGBA)
    scene.ngeom += 1


def rollout(env: G1ReachEnv, bundle, kind: str, seed: int, on_step=None) -> dict:
    """kind は "demo"（お手本）・"ACT"・"random"。on_step(env, target, t, dist) が毎ステップ呼ばれる（描画用）。"""
    if kind not in KINDS:
        raise ValueError(f"kind は {KINDS} のどれか: {kind}")
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    if kind == "ACT":
        bundle[0].reset()
    kin = mujoco.MjData(env.m)
    dists, collided = [], False
    for t in range(env.max_steps):
        if kind == "ACT":
            obs, _, _, done, info = env.step_abs(act(*bundle, obs["observation"][:7], obs["desired_goal"]))
        elif kind == "demo":
            cmd = np.clip(env.cmd + ik_step(env, kin), env.arm_range[:, 0], env.arm_range[:, 1])
            obs, _, _, done, info = env.step_abs(cmd)
        else:
            obs, _, _, done, info = env.step(rng.uniform(-1, 1, 7))
        collided |= info["collision"]
        d = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        dists.append(d)
        if on_step:
            on_step(env, obs["desired_goal"], t, d)
        if done:
            break
    return {"dists": dists, "final": dists[-1], "success": dists[-1] <= REACH_EPS, "collided": collided}
