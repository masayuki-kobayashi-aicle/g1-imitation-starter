# 実機へのデプロイ（未検証）

日本語 | [English](en/deploy.md)

**この ACT 方策を、実機の G1 で動かしたことは無い。動かしたのは sim だけ。**

作りは姉妹リポジトリ [g1-reach-rl-starter](https://github.com/masayuki-kobayashi-aicle/g1-reach-rl-starter) の `docs/deploy.md` と同じ（`g1_imitation/deploy.py` はその制御ループのコピーで、方策だけ ACT に替えた）。

- 純正の立位制御で立たせたまま、`rt/arm_sdk` で腕 14 関節（15〜28）を借りる。右腕 7 関節は方策、左腕は開始時の角度を保つ。
- 腰は、立位制御が `rt/lowcmd` に出している目標・kp・kd を読んで同じ条件で支える。脚には書かない。手は動かさない。
- 実機では、ACT の目標角度へ 1 ステップ 0.015 rad ずつしか近づけない（sim は 0.15）。学習時より 10 倍遅いので、ACT の行動のまとまり（0.2 秒分）とずれる。この組み合わせは確かめていない。
- 目標位置は `TARGET="x y z"`（骨盤座標）で手で与える。知覚は無い。机の寸法・骨盤の高さ・PD ゲインは仮の値。

使うには `unitree_sdk2_python` を別に入れる（`requirements.txt` の末尾）。`./run.sh real <iface>` は、画面に「未検証」の注意を出し、人が `yes` と入力するまで何も送らない。
まず `./run.sh sim` で同じ制御ループを sim で通し、`status: reached` になることを確かめる。
