# g1-imitation-starter

日本語 | [English](README.en.md)

Unitree G1 の右腕で、「テレオペのデータを取り込む → ACT で学習 → sim で動かして数値評価」までの最小パイプライン。MuJoCo の sim だけ、CPU で通る（クリーン clone で setup から eval まで約 7 分）。
**模倣学習の道具と手順だけを教える入門**で、物をつかむ・運ぶ・組み立てる課題の解法は含まない（扱うのは「手を目標へ伸ばす」だけ）。
強化学習版の姉妹リポジトリ: [g1-reach-rl-starter](https://github.com/masayuki-kobayashi-aicle/g1-reach-rl-starter)（同じ環境、SAC + HER）。

## 10 分で全体をつかむ
**やること**: ロボットの腕に「お手本の動き」を見せて、真似できるようにする（模倣学習）。ここでは、腕の先を赤い目標の点に近づける動きを教える。

```
お手本のデータ ──▶ 学習（ACT） ──▶ 動かして採点
(目標, 腕の角度, 次の動き)  (真似を覚える)   (届いたか、数で見る)
```

**模倣学習の流れ**と、このリポジトリの範囲:

| # | 手順 | このリポジトリ |
|---|---|---|
| 1 | お手本を取る（人がロボットを動かす。テレオペなど） | **含めない**。各チームのやり方で取る |
| 2 | 保存する（state / env_state / action を NPZ に。グリッパーがあれば state・action の 8 列目、0 が閉） | 形式と見本を用意（`docs/data-format.md`、`./run.sh sample`） |
| 3 | 中身を確かめる（本数・単位・跳び） | あり（画面の警告） |
| 4 | 学習する（ACT） | あり |
| 5 | sim で数を測る | あり（到達課題のみ） |
| 6 | 実機で動かす | 未検証（`docs/deploy.md`） |

外れたら、お手本を足して 4・5 を繰り返す。

| 順 | 時間 | やること | コマンド |
|---|---|---|---|
| 1 | 3 分 | このページと下の用語を読む | — |
| 2 | 5 分 | 動かす。`./run.sh setup` のあと `./run.sh gui` で画面を開き、「準備を始める」を押す（コマンドで通してもよい: `fetch` → `gen` → `train` → `eval`） | 合計約 7 分。待ち時間に 3 を読む |
| 3 | 2 分 | 結果の表を読む（下の「結果」）。「ランダムより良いか」「基準に届いたか」を見る | — |

**用語**
- **お手本（デモ）**: 「この目標なら、各瞬間に関節をこう動かす」という記録。本物は人がロボットを操作して取る（テレオペ）。ここでは、本物が無くても試せるよう、計算（IK）で自動生成する（人は操作しない）。
- **ACT**: お手本を真似るニューラルネット。次の 1 手ではなく、先の 10 手（0.2 秒分）をまとめて出すのが特徴。
- **LeRobotDataset**: お手本を保存する形式（LeRobot というライブラリの標準）。自分のデータもこの形にすれば、同じ学習が使える（`docs/data-format.md`）。
- **IK**: 手先をこの位置に置くには、各関節を何度にすればよいか、を計算する方法。
- **sim**: パソコンの中のロボット（MuJoCo）。実機は使わない。

**自分のデータで試すには**: 画面の「1 データ → 自分の NPZ を取り込む」（形式は `docs/data-format.md`）。コマンドなら `./run.sh import <フォルダ>` → `./run.sh train --data data/teleop`。形式の見本は `./run.sh sample`。自分の課題に変えるときは `docs/fork-guide.md`。**本数が少ないと届かない**（サンプルの 12 本・600 ステップでは 6/30）。

## 持ち帰れるもの
- LeRobot（`lerobot==0.7.0`）の `LeRobotDataset`（v3 形式）にデータを書く最小のコード（`g1_imitation/data.py`、約 40 行）
- 自分のテレオペのデータを同じ形に入れる口（`scripts/import_teleop.py`、形式は `docs/data-format.md`）
- LeRobot の `ACTPolicy` を使う最小の学習ループと推論（`scripts/train.py`、`g1_imitation/policy.py`）。自作したのはループだけで、ACT 本体は LeRobot のまま
- 学習の良し悪しを、目視ではなく数値で判定するスクリプトと、結果を見る前に決めた基準（`scripts/evaluate.py`、`docs/criteria.md`）
- 踏んだ落とし穴の一覧（`docs/pitfalls.md`）
- 実機（G1 29DoF）へ出す制御ループ。**実機は未検証**（`docs/deploy.md`）

## 動かす（bash で 1 コマンドずつ）
```bash
./run.sh setup   # venv と依存（Python 3.12 以上。torch を含むので数分）
./run.sh fetch   # 公式の G1 モデルを取る（約 54 MB）
./run.sh gen     # sim で IK のデモを作る（既定 200 回試行、約 2 分）→ data/g1-reach-demos。回数は試行数で、IK の失敗や接触の分は捨てるので、保存数は少なくなる（例: 30 → 約 15）
./run.sh train   # ACT を学習（CPU で約 3 分）→ runs/act。train と eval の先頭の `objc: Class AVF...` の警告は無視してよい（docs/pitfalls.md の 8）
./run.sh eval    # sim で数値評価。ランダムと並べる
./run.sh gui     # 起動したままになる（止めるときは Ctrl+C。バックグラウンドで起動したら run.sh の bash と python の 2 プロセスを止める）。ブラウザの画面（http://127.0.0.1:8765）。お手本・学習した AI・ランダムを同じ目標で並べて再生し、学習曲線と学習前後の動きも見られる
./run.sh view    # MuJoCo の画面で、学習した ACT が G1 の腕を動かすのを見る
./run.sh sim     # 実機と同じ制御ループを sim で通す（TARGET="x y z" で目標を変える）
./run.sh sample [--gripper]        # 取り込み練習用の NPZ を data/sample_npz に作る（--gripper で 8 列目にダミーのグリッパー値）
./run.sh import <npz のフォルダ>   # 自分のテレオペのデータを取り込む（docs/data-format.md）
./run.sh real <iface>              # 実機。画面に「未検証」を出し、人が yes と入力するまで何も送らない
```

短縮版の目安: `./run.sh gen --episodes 30` と `./run.sh train --steps 300` で約 2 分。公開直後の clean clone で通すと、保存は約 15 本、`eval` は ACT 3/30・誤差 8.1 cm で**基準に届かない**（データが少ないための正常な結果。失敗ではない）。基準を満たす 28/30 は、下の標準設定（200 回試行・3000 ステップ）の結果。Python は 3.12 で確認した。3.13 以上は未確認。

## 結果（2026-12-07、評価の目標 30 個）
基準は結果を見る前に決めた（`docs/criteria.md`。評価の目標の絞り方だけ、ACT を動かす前に修正した）。

| 項目 | ACT | ランダム | 基準 |
|---|---|---|---|
| 成功（最後に手先が目標の 3 cm 以内） | 28/30 | 0/30 | 24 以上 → 達成 |
| 最終位置誤差の中央値 | 1.5 cm | 33.2 cm | 4 cm 以下 → 達成 |
| 接触したエピソード（2 mm 以上の食い込み） | 0 | 7 | 3 以下 → 達成 |
| ランダムとの差（成功数） | 28 | — | 20 以上 → 達成 |

学習: デモ 200 エピソード（1 万フレーム）、ACT 約 107 万パラメータ、3000 ステップ、バッチ 64、CPU で約 3 分。評価の目標はシード 5000 以降（学習は 0〜4999）。
クリーン clone（Python 3.12、2026-12-07）で setup から通し直し、同じ数値になった（ローカルの clone）。公開後は、GitHub から取った clone で手順書だけを頼りに通し直す確認を別に行った（結果は下の「確認」を更新したときに記す）。数値は環境（依存のバージョン、学習のシード）で揺れる。**学習と評価は、それぞれ 1 回ずつしか回していない。**

## 限界（正直に）
- **gui は自分のパソコンの中だけで動く**（127.0.0.1 にしか待ち受けない）。画面から実行できるのは fetch / gen / sample / import / train / eval（と、それをまとめた「準備」）だけで、実機は動かさない。`./run.sh view` の MuJoCo の画面は、macOS では `mjpython` で起動する（run.sh が選ぶ）。Linux・Windows では試していない。
- **実機で動かしたことは無い。** デプロイのコードは、姉妹リポジトリの（実機で確認済みの作りに合わせた）ものをコピーして方策だけ替えたが、ACT で動かしたのは sim だけ。目標位置を得る知覚も無い。
- **お手本は人のテレオペではなく、スクリプトの IK。** 動きが一通りしかなく、人のデータにある揺らぎ・ばらつきは入っていない。ACT の「お手本を真似る」力は見られるが、人のデータでの強さは確かめていない。
- **評価の目標は、IK のお手本が届く目標だけ**（47 個中 30 個）。お手本が届かない目標（約 1/3）は評価していない。
- 画像を使わない。目標位置を直接入力しているので、「見て動く」模倣学習ではない。
- 脚と腰は、可動域で固定した理想化（G1 は直立で歩かない前提）。机の寸法、骨盤の高さ、PD ゲインは仮の値で、実機の測定値ではない。
- ACT の設定（chunk 10、幅 128 など）は、探索せず 1 つだけ試した。他の設定との比較は無い。

## 構成
```
run.sh                  入口（setup / fetch / gen / sample / import / train / eval / sim / real / gui / view）
g1_imitation/env.py     環境（姉妹リポジトリのコピー + 絶対角度で動かす step_abs）
g1_imitation/demo.py    IK のデモ（減衰最小二乗）
g1_imitation/data.py    LeRobotDataset の作成
g1_imitation/policy.py  ACT の組み立て・読み込み・推論
g1_imitation/rollout.py  1 エピソードを sim で動かす共通の関数（gui と view が使う）
g1_imitation/web/       gui の画面（index.html 1 枚）
g1_imitation/deploy.py  制御ループ（SimBackend / UnitreeBackend）と安全
scripts/                fetch_model / gen_demos / make_sample_npz / import_teleop / train / evaluate / deploy / gui / view
docs/criteria.md        合格の基準（結果を見る前に決めた）
docs/data-format.md     データの形式と、自分のデータの入れ方
docs/fork-guide.md      フォークして自分の課題に変えるとき、触る場所と決めること
docs/pitfalls.md        つまずきやすい所
docs/deploy.md          実機（未検証）
```

## 参考にしたもの
- [LeRobot](https://github.com/huggingface/lerobot)（ACT、LeRobotDataset。Apache-2.0。依存として使い、コードは同梱していない）
- [unitree_IL_lerobot](https://github.com/unitreerobotics/unitree_IL_lerobot)（Unitree のデータ変換。同梱していない）
- [lerobot/unitree-g1-mujoco](https://huggingface.co/lerobot/unitree-g1-mujoco)（G1 の MuJoCo モデル）
- ACT: Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware"（2023）

ライセンス: MIT（第三者のものは `docs/third-party.md`）。

動作確認: macOS（Apple Silicon）、Python 3.12。Linux・Windows は未検証。LLM に読ませて動かすときは `AGENTS.md` を渡す。
