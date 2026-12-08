"""ローカルの Web 画面。データ（作る／取り込む）→ 学習 → 採点を実行し、データの中身・学習のようす・G1 の動きを見る。

使い方: ./run.sh gui   → ブラウザが開く（http://127.0.0.1:8765）
自分のパソコンの中だけで動く（127.0.0.1 にしか待ち受けない）。実行できるのは run.sh の決まった手順だけ。
"""
import argparse
import base64
import collections
import io
import json
import os
import signal
import subprocess
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "g1_imitation" / "web" / "index.html"
HOST, PORT = "127.0.0.1", 8765
LOG_LINES, NOISE = 300, ("objc[", "Map:", "W12", "Warning", "Loading weights")
FRAME_SIZE, JPEG_QUALITY = (400, 300), 78
CKPT_DIR = "runs/act/checkpoints"
# 画面から実行できる手順と、受け付ける数の範囲（引数は数だけ。文字列は渡さない）
STEPS = {"fetch": None, "gen": ("--episodes", 10, 1000), "sample": ("--episodes", 5, 200), "import": None,
         "train": ("--steps", 100, 20000), "eval": None}
DEFAULT_N = {"gen": 200, "sample": 20, "train": 3000}
DATASETS = {"practice": "data/g1-reach-demos", "teleop": "data/teleop"}  # 学習に使えるデータ（名前 → 場所）
SAMPLE_DIR = "data/sample_npz"
ALL_ORDER = ("fetch", "gen", "train", "eval")  # 「全部実行」の順。済みの手順は飛ばす
DONE_FILES = {"fetch": "models/unitree-g1-mujoco/assets/scene_33dof.xml", "gen": "data/g1-reach-demos/meta/info.json",
              "train": "runs/act/config.json", "eval": "runs/eval.json"}
summary_cache = {}
summary_lock = threading.Lock()

lock = threading.Lock()
job = {"step": None, "proc": None, "log": collections.deque(maxlen=LOG_LINES), "code": None, "busy": False}
viewer = {"proc": None}
render_pool = ThreadPoolExecutor(max_workers=1)  # GL は作ったスレッドでしか使えないので、描画は常に同じ 1 本で行う
_sim = {}
_cache = {}  # (種類, 目標, 重み, 世代) → 結果。描画スレッドだけが触る
generation = {"n": 0}  # 手順が終わるたびに増やす（古い結果・古い重みを捨てるため）


def read_json(rel):
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


def is_busy():
    """手順が走っているか（lock を持って呼ぶ）。「全部実行」は手順の合間も実行中とみなす。"""
    return bool(job["busy"] or (job["proc"] and job["proc"].poll() is None))


def ckpt_names():
    d = ROOT / CKPT_DIR
    return sorted(p.name for p in d.iterdir() if (p / "config.json").exists()) if d.exists() else []


def status():
    done = {k: (ROOT / v).exists() for k, v in DONE_FILES.items()}
    info = read_json("data/g1-reach-demos/meta/info.json") or {}
    with lock:
        running = job["step"] if is_busy() else None
        return {"done": done, "running": running, "code": job["code"], "log": list(job["log"]),
                "episodes": info.get("total_episodes"), "eval": read_json("runs/eval.json"),
                "loss": read_json("runs/act/loss.json"), "trained_on": (read_json("runs/act/train_meta.json") or {}).get("data"),
                "datasets": {k: (ROOT / v / "meta" / "info.json").exists() for k, v in DATASETS.items()},
                "sample_npz": any((ROOT / SAMPLE_DIR).glob("*.npz")), "ckpts": ckpt_names(), "step": job["step"],
                "viewer": bool(viewer["proc"] and viewer["proc"].poll() is None)}


def pump(proc):
    for line in proc.stdout:
        line = line.rstrip()
        if line and not line.startswith(NOISE) and not any(n in line for n in NOISE):
            with lock:
                job["log"].append(line)
    code = proc.wait()
    with lock:
        generation["n"] += 1
        job["code"] = code
        job["log"].append(f"--- 終了（コード {code}）---")


def start_all():
    """未実行の手順を順に走らせる。途中で失敗したら止める。"""
    todo = [s for s in ALL_ORDER if not (ROOT / DONE_FILES[s]).exists()] or ["eval"]
    with lock:
        if is_busy():
            return 409, f"{job['step']} を実行中"
        job.update(step="all", code=None, busy=True, proc=None)
        job["log"].clear()

    def run_all():
        try:
            run_steps()
        finally:
            with lock:
                job["busy"] = False

    def run_steps():
        for step in todo:
            args = ["--episodes", "200"] if step == "gen" else []
            with lock:
                job["step"] = step; job["log"].append(f"$ ./run.sh {step} {' '.join(args)}")
                proc = subprocess.Popen([str(ROOT / "run.sh"), step, *args], cwd=ROOT, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, start_new_session=True)
                job["proc"] = proc
            pump(proc)
            if proc.returncode != 0:
                return
    threading.Thread(target=run_all, daemon=True).start()
    return 200, "started"


def check_src(src):
    """取り込む NPZ のフォルダを検査して、絶対パスを返す。だめなら (None, 理由)。"""
    if not isinstance(src, str) or not src.strip() or len(src) > 500 or src.startswith("-"):
        return None, "フォルダの場所が不正"
    d = (ROOT / os.path.expanduser(src.strip())).resolve()
    if not d.is_dir() or not any(d.glob("*.npz")):
        return None, f"{src} というフォルダが無いか、*.npz が入っていない"
    return str(d), None


def build_args(step, body):
    """手順ごとの引数を作る。引数は検査済みの数と、決まった名前だけ。(args, エラー) を返す。"""
    n = body.get("n")
    if step == "import":
        src, err = check_src(body.get("src"))
        return ([src, "--root", DATASETS["teleop"]] + (["--replace"] if body.get("replace") is True else []), err)
    if step not in DEFAULT_N:
        return [], None
    flag, lo, hi = STEPS[step]
    n = DEFAULT_N[step] if n is None else n
    if not isinstance(n, int) or isinstance(n, bool) or not lo <= n <= hi:
        return [], f"数は {lo}〜{hi} の整数"
    args = [flag, str(n)]
    if step == "sample":
        args += ["--out", SAMPLE_DIR] + (["--gripper"] if body.get("gripper") is True else [])
    if step == "train":
        data = body.get("data", "practice")
        if data not in DATASETS or not (ROOT / DATASETS[data] / "meta" / "info.json").exists():
            return [], "そのデータはまだ無い"
        args += ["--data", DATASETS[data]]
    return args, None


def start(body):
    step = body.get("step")
    if step == "all":
        return start_all()
    if step not in STEPS:
        return 400, "知らない手順"
    args, err = build_args(step, body)
    if err:
        return 400, err
    with lock:
        if is_busy():
            return 409, f"{job['step']} を実行中"
        proc = subprocess.Popen([str(ROOT / "run.sh"), step, *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        job.update(step=step, proc=proc, code=None)
        job["log"].clear(); job["log"].append(f"$ ./run.sh {step} {' '.join(args)}")
    threading.Thread(target=pump, args=(proc,), daemon=True).start()
    return 200, "started"


def dataset_summary(name):
    """学習に使うデータの中身（エピソード数・軌跡・警告）。作り直されたら取り直す。"""
    if name not in DATASETS:
        return 400, "知らないデータ"
    info = ROOT / DATASETS[name] / "meta" / "info.json"
    if not info.exists():
        return 409, "そのデータはまだ無い"
    stamp = info.stat().st_mtime
    with summary_lock:
        if summary_cache.get(name, (None,))[0] != stamp:
            from g1_imitation.dataset_summary import summarize
            summary_cache[name] = (stamp, summarize(ROOT / DATASETS[name]))
        return 200, summary_cache[name][1]


def stop():
    with lock:
        proc = job["proc"]
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)  # この画面が起動した手順だけを止める
            return 200, "stopping"
    return 409, "実行中の手順は無い"


def open_viewer():
    with lock:
        if viewer["proc"] and viewer["proc"].poll() is None:
            return 409, "MuJoCo の画面は開いている"
        if not (ROOT / DONE_FILES["train"]).exists():
            return 409, "先に学習（train）をする"
        viewer["proc"] = subprocess.Popen([str(ROOT / "run.sh"), "view"], cwd=ROOT, start_new_session=True,
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 200, "opened"


def _sim_state():
    """初回だけ、環境・描画を作る（描画スレッドの中で呼ぶ）。"""
    if not _sim:
        import mujoco
        from g1_imitation.env import G1ReachEnv
        from g1_imitation.rollout import XML, set_camera
        os.chdir(ROOT)
        env = G1ReachEnv(XML)
        cam = mujoco.MjvCamera(); set_camera(cam)
        _sim.update(env=env, cam=cam, rend=mujoco.Renderer(env.m, FRAME_SIZE[1], FRAME_SIZE[0]), bundles={})
    return _sim


def _bundle(s, ckpt):
    from g1_imitation.policy import load_policy
    key = (ckpt, generation["n"])
    if key not in s["bundles"]:
        s["bundles"] = {key: load_policy(ROOT / CKPT_DIR / ckpt if ckpt else ROOT / "runs/act")}  # 古い重みは捨てる
    return s["bundles"][key]


def _frames(kind, seed, ckpt):
    key = (kind, seed, ckpt, generation["n"])
    if key in _cache:
        return _cache[key]
    from PIL import Image
    from g1_imitation.rollout import add_marker, rollout
    s, frames = _sim_state(), []

    def on_step(env, target, t, d):
        s["rend"].update_scene(env.d, camera=s["cam"])
        add_marker(s["rend"].scene, target)
        buf = io.BytesIO()
        Image.fromarray(s["rend"].render()).save(buf, "JPEG", quality=JPEG_QUALITY)
        frames.append(base64.b64encode(buf.getvalue()).decode())

    res = rollout(s["env"], _bundle(s, ckpt) if kind == "ACT" else None, kind, seed, on_step)
    _cache.clear() if len(_cache) > 60 else None
    _cache[key] = {"frames": frames, "dists": res["dists"], "final": res["final"], "success": res["success"], "collided": res["collided"]}
    return _cache[key]


def _play_all(runs):
    return {name: _frames(*args) for name, args in runs}


def play(body):
    """body: {"seed": 目標, "kinds": ["demo","ACT","random"], "ckpts": ["step_0000", ...] (任意)}。名前 → 結果の辞書を返す。"""
    seed, kinds, ckpts = body.get("seed"), body.get("kinds") or [], body.get("ckpts") or []
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 10**6:
        return 400, "seed が不正"
    if not isinstance(kinds, list) or not isinstance(ckpts, list) or len(kinds) + len(ckpts) > 6:
        return 400, "kinds / ckpts が不正"
    if any(k not in ("demo", "ACT", "random") for k in kinds):
        return 400, "kind が不正"
    known = ckpt_names()
    if any(c not in known for c in ckpts):
        return 400, "知らない途中の重み"
    if not (ROOT / DONE_FILES["fetch"]).exists():
        return 409, "先にモデル取得（fetch）をする"
    if "ACT" in kinds and not (ROOT / DONE_FILES["train"]).exists():
        return 409, "先に学習（train）をする"
    runs = [(k, (k, seed, None)) for k in kinds] + [(c, ("ACT", seed, c)) for c in ckpts]
    return 200, render_pool.submit(_play_all, runs).result()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # 標準のアクセスログは出さない
        pass

    def _ok_host(self):
        """DNS リバインディング対策: Host が自分のアドレスのときだけ答える。"""
        return self.headers.get("Host", "") in (f"{HOST}:{self.server.server_port}", f"localhost:{self.server.server_port}")

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data))); self.send_header("Cache-Control", "no-store"); self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._ok_host():
            return self._send(403, {"error": "bad host"})
        if self.path.split("?")[0] == "/":  # ?lang=en などの付き方でも画面を返す
            return self._send(200, HTML.read_bytes(), "text/html")
        if self.path == "/api/status":
            return self._send(200, status())
        if self.path.startswith("/api/dataset?name="):
            try:
                code, msg = dataset_summary(self.path.split("=", 1)[1])
            except Exception as e:
                import traceback; traceback.print_exc()
                return self._send(500, {"error": f"データを読めなかった: {type(e).__name__}。端末のログを見る"})
            return self._send(code, msg if code == 200 else {"message": msg})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._ok_host() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self._send(403, {"error": "forbidden"})  # JSON 以外は、他のサイトのフォームからの送信とみなして断る
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._send(400, {"error": "JSON が読めない"})
        try:
            if self.path == "/api/run":
                code, msg = start(body)
            elif self.path == "/api/stop":
                code, msg = stop()
            elif self.path == "/api/view":
                code, msg = open_viewer()
            elif self.path == "/api/play":
                code, msg = play(body)
            else:
                code, msg = 404, "not found"
        except Exception as e:  # 画面には平易な文言、詳細は端末に出す
            import traceback; traceback.print_exc()
            return self._send(500, {"error": f"失敗した: {type(e).__name__}。端末のログを見る"})
        self._send(code, msg if code == 200 and isinstance(msg, dict) else {"message": msg})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((HOST, args.port), Handler)
    url = f"http://{HOST}:{args.port}"
    print(f"画面: {url}  （止めるには Ctrl-C）", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
