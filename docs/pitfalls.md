# つまずきやすい所（このリポジトリで実際に踏んだもの）

日本語 | [English](en/pitfalls.md)

1. **`pip install lerobot` だけでは足りない。** データセットの機能は `lerobot[dataset]` の追加依存（`datasets` など）が要る。入れないと `'datasets' is required but not installed`。LeRobot 0.7.0 は Python 3.12 以上。
2. **ACT は、画像か `observation.environment_state` のどちらかが無いと作れない。** このリポジトリは目標位置を environment_state として入れ、画像を使わない。
3. **IK を実測の手先で解くと発振する。** PD の追従が遅れる（指令と実測の差が最大 2 rad になった）ので、遅れた手先の誤差を見て指令を積むと暴れた。指令した姿勢の上（運動学だけ）で解くと、30 個中 19 個が届いて接触 0 になった。
4. **スクリプトの IK は、届かない目標がある。** 関節の端で止まる局所解で、お手本が届いたのは 30 個中 19 個（約 63%）。速度（0.05 / 0.08 / 0.11 rad/step）を変えても同じだった。デモは「成功かつ接触なし」だけ残し、評価の目標も「お手本が届く目標」に絞った（`docs/criteria.md` の修正を参照）。
5. **評価のシードを学習と分ける。** デモはシード 0〜4999、評価は 5000 以降。
6. **action は絶対角度で持つ。** 環境は増分で動くので、`env.step_abs` が増分に直す。1 ステップの変化は 0.15 rad で切られる。
7. **行動のまとまり（chunk）は `delta_timestamps` で取る。** `{"action": [i / fps for i in range(CHUNK)]}` を渡さないと、ACT は 1 ステップ分しか学ばない。
8. **macOS で `objc: Class AVFFrameReceiver is implemented in both ...` が出る。** `av` と `cv2` の動画ライブラリが重なる警告。Homebrew に ffmpeg があると `av` と ffmpeg の重複の警告も出る。どれも無視してよい。このリポジトリは動画を使わず、出ても動作に影響しなかった。
9. **ランダム行動との比較を必ず出す。** 成功の数だけでは、基準が甘いのか方策が効いているのか分からない。
