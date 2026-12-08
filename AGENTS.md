# AGENTS.md（LLM・初心者向けの動かし方）

このリポジトリを初めて動かすときは、次の順に実行する。各コマンドはリポジトリの直下で打つ。

1. `./run.sh setup` — venv と依存を入れる。Python 3.12 以上が必要。torch を含むので数分かかる。
2. `./run.sh fetch` — G1 のモデルを `models/` に取る（約 54 MB、ネット接続が要る）。
3. `./run.sh gen --episodes 30` — 練習用データを計算で作る（IK）。
4. `./run.sh train --steps 300` — 学習（CPU で動く。標準の steps は README を見る）。
5. `./run.sh eval` — MuJoCo で評価し、成功数・誤差・衝突を表示する。
6. `./run.sh gui` — 画面（http://127.0.0.1:8765/）。ブラウザで開く。

## 守ること

- 動作確認済みは macOS（Apple Silicon）、Python 3.12。Linux・Windows は未検証。
- `./run.sh real` は実機に送る処理で、未検証。人が yes と入力するまで何も送らない。自動で yes を答えない。
- 学習済みの重み（`runs/`）と取得したモデル（`models/`）は git に入れない。
- 数値は環境で揺れる。評価の基準は `docs/criteria.md` に、結果を見る前に決めてある。基準に届かなかったら、そのまま報告する。

## つまずきやすい点

- `ModuleNotFoundError`: `./run.sh` を使わず python を直接呼んでいる。`run.sh` は PYTHONPATH と venv を設定する。
- `fetch` が失敗する: ネット接続を確認して再実行する。
- gui が開かない: 8765 番ポートが使用中でないか確認する。gui は 127.0.0.1 にしか待ち受けない。
- そのほかは `docs/pitfalls.md`。
