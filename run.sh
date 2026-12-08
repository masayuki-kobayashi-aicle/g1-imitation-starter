#!/usr/bin/env bash
# G1 右腕の到達を模倣学習（ACT）で: 環境づくり → モデル取得 → デモ生成 → 学習 → sim 評価 → sim/実機 を 1 コマンドずつ。
# 使い方: ./run.sh {setup|fetch|gen|sample|import|train|eval|sim|real|gui|view} [引数]
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"
PY=".venv/bin/python"
TARGET="${TARGET:-0.45 -0.20 0.15}"   # 骨盤座標の目標 (x y z) [m]
cmd="${1:-help}"; shift || true
case "$cmd" in
  setup)  for p in python3.12 python3.13 python3.14; do command -v $p >/dev/null && { $p -m venv .venv; break; }; done
          [ -x "$PY" ] || { echo "Python 3.12 以上が要る（LeRobot の条件）。macOS なら brew install python@3.12 で入れてから、もう一度 ./run.sh setup"; exit 1; }
          .venv/bin/pip install -q -r requirements.txt && echo "ok: .venv" ;;
  fetch)  $PY scripts/fetch_model.py ;;
  gen)    $PY scripts/gen_demos.py "$@" ;;                          # 例: ./run.sh gen --episodes 200
  sample) $PY scripts/make_sample_npz.py "$@" ;;                  # 取り込み練習用の NPZ を data/sample_npz に作る
  import) $PY scripts/import_teleop.py "$@" ;;                      # 例: ./run.sh import my_npz_dir
  train)  $PY scripts/train.py "$@" ;;                              # 例: ./run.sh train --steps 3000
  eval)   $PY scripts/evaluate.py "$@" ;;
  gui)    $PY scripts/gui.py "$@" ;;                                # ブラウザで操作・結果・動きを見る（http://127.0.0.1:8765）
  view)   VPY="$PY"; [ "$(uname)" = Darwin ] && [ -x .venv/bin/mjpython ] && VPY=".venv/bin/mjpython"   # macOS の MuJoCo の画面は mjpython が要る
          $VPY scripts/view.py "$@" ;;                              # MuJoCo の画面で ACT の動きを見る
  sim)    $PY scripts/deploy.py --target $TARGET "$@" ;;            # 実機と同じ制御ループを sim で通す
  real)   [ $# -ge 1 ] || { echo "使い方: ./run.sh real <ネットワークインターフェース名>（docs/deploy.md を先に読む。未検証）"; exit 2; }
          iface="$1"; shift; $PY scripts/deploy.py --target $TARGET --robot "$iface" "$@" ;;
  *) sed -n '2,3p' "$0" ;;
esac
