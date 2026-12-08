"""LeRobotDataset の中身を、画面に出せる小さな JSON にまとめる（読むだけ）。単位の取り違えなどの警告も出す。"""
import math
from pathlib import Path

import numpy as np

from g1_imitation.data import ARM_DIMS, ARM_NAMES, FPS, REPO_ID
from g1_imitation.policy import CHUNK

HEAD_ROWS = 3                           # 「1 本のデータの先頭」として見せる行数
MAX_PLOT_EPISODES, PLOT_EVERY = 12, 5   # 画面に出す軌跡の本数と、間引き（5 フレームに 1 つ）
JUMP_WARN = 0.5                         # 1 フレームでこれ以上変わる関節があれば警告 [rad]
RANGE_WARN = 2 * math.pi                # 関節角がこれを超えたら、度の可能性


def summarize(root: Path) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(REPO_ID, root=root)
    d = ds.hf_dataset.with_format("numpy")[:]
    ep, st, tg, ac = (np.asarray(d[k]) for k in ("episode_index", "observation.state", "observation.environment_state", "action"))
    ids = np.unique(ep)
    lens = [int((ep == i).sum()) for i in ids]
    plot = []
    for i in ids[:MAX_PLOT_EPISODES]:
        m = ep == i
        plot.append({"episode": int(i), "target": tg[m][0].round(3).tolist(),
                     "state": st[m][::PLOT_EVERY].round(3).T.tolist(), "action": ac[m][::PLOT_EVERY].round(3).T.tolist()})
    m0 = ep == ids[0]
    head = {"state": st[m0][:HEAD_ROWS].round(3).tolist(), "env_state": tg[m0][:HEAD_ROWS].round(3).tolist(),
            "action": ac[m0][:HEAD_ROWS].round(3).tolist()}
    return {"head": head, "episodes": len(ids), "frames": int(len(ep)), "fps": FPS, "joints": ARM_NAMES + (["gripper"] if st.shape[1] > ARM_DIMS else []), "lengths": lens,
            "target_min": tg.min(0).round(3).tolist(), "target_max": tg.max(0).round(3).tolist(),
            "state_min": st.min(0).round(2).tolist(), "state_max": st.max(0).round(2).tolist(),
            "plot": plot, "plot_every": PLOT_EVERY, "warnings": warnings(ep, st, ac, lens)}


def warnings(ep, st, ac, lens) -> list:
    w = []
    if len(lens) < 20:
        w.append(f"エピソードが {len(lens)} 本と少ない。20 本以上ないと、学習が不安定になりやすい")
    if min(lens) <= CHUNK:
        w.append(f"{CHUNK} フレーム以下のエピソードがある。先読み（{CHUNK} 手）が作れない")
    if max(np.abs(st[:, :ARM_DIMS]).max(), np.abs(ac[:, :ARM_DIMS]).max()) > RANGE_WARN:
        w.append("関節角が ±2π [rad] を超えている。度（°）で入っていないか確かめる")
    same = ep[1:] == ep[:-1]
    if (np.abs(np.diff(ac[:, :ARM_DIMS], axis=0))[same].max(initial=0)) > JUMP_WARN:
        w.append(f"action が 1 フレームで {JUMP_WARN} rad 以上跳ぶ所がある。ノイズか、単位の取り違えかもしれない")
    if np.abs(ac[:, :ARM_DIMS]).max() < 0.05 * max(np.abs(st[:, :ARM_DIMS]).max(), 1e-6):
        w.append("action がほぼ 0。絶対角度ではなく増分になっていないか確かめる（docs/data-format.md）")
    return w
