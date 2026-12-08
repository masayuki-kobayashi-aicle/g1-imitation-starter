# データの形式（取り込みの口）

学習に渡すのは LeRobotDataset v3 形式（`lerobot==0.7.0`）。`g1_imitation/data.py` が作る。sim のデモも、実際のテレオペのデータも、同じ形にして入れる。

| キー | 形 | 中身 |
|---|---|---|
| `observation.state` | (7,) float32 | 右腕の関節角 [rad]。肩ピッチ・ロール・ヨー、肘、手首ロール・ピッチ・ヨーの順 |
| `observation.environment_state` | (3,) float32 | 目標の位置 [m]。このリポジトリではワールド座標。画像の代わりの入力 |
| `action` | (7,) float32 | 右腕の関節の目標角度 [rad]。**絶対値**（増分ではない） |

fps は 50。1 エピソード = 1 回の到達。`use_videos=False`（画像は使わない）。

## 自分のデータを入れる
1. エピソードごとに 1 つの `.npz` を作る。キーは `state` (T,7)、`env_state` (T,3)、`action` (T,7)。同じ T。
2. `./run.sh import <npz のフォルダ> --root data/teleop` で LeRobotDataset にする。形が違う・nan が入っているファイルがあれば、何も書かずに止まる。
3. `./run.sh train --data data/teleop` で学習する。

画面（`./run.sh gui`）からも同じことができる。見本の NPZ は `./run.sh sample`。取り込むと、本数・関節の軌跡と、単位の取り違えなどの警告が出る。

## Unitree のテレオペのデータ（avp_teleoperate の JSON）から
- JSON → LeRobotDataset の変換は、Unitree の [unitree_IL_lerobot](https://github.com/unitreerobotics/unitree_IL_lerobot) が用意している（このリポジトリには入れていない。ライセンス表記が自動判別できなかったため）。
- 変換後のデータは、腕 14 関節と手を含む。右腕の 7 関節の列を取り出して `state` と `action` にする。**列の並びは、そのリポジトリの `ROBOT_CONFIGS`（ロボットの種類ごとの設定）で確かめる。** このリポジトリでは確認していない。
- action が目標の角度でなく増分の場合は、足し合わせて絶対値にする。
- 画像を使う ACT にするなら、`features` に画像を足し、`use_videos=True` にする。動画のエンコードと GPU が要るので、入門の範囲を超える。
