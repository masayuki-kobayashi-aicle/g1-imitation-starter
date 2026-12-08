# 第三者のもの

日本語 | [English](en/third-party.md)

このリポジトリの MIT ライセンスは、このリポジトリのコードだけに掛かる。

| もの | 入れ方 | ライセンス |
|---|---|---|
| LeRobot | `requirements.txt` で入る | Apache-2.0 |
| MuJoCo | `requirements.txt` で入る | Apache-2.0 |
| G1 の MuJoCo モデル `lerobot/unitree-g1-mujoco` | `./run.sh fetch` が実行時に取る。リポジトリには含めない | Hugging Face のモデルカードにライセンスの記載が見当たらない。**未確認**。再配布しない。利用前に提供元で確認すること |
| 実機用の Unitree SDK | 実機を使うときだけ、利用者が自分で入れる | 提供元の条件に従う |
