"""ローカルの Web 画面。ボタンでデモ生成・学習・評価を実行し、結果の表と、G1 が動く様子を見る。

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
FRAME_SIZE, JPEG_QUALITY = (480, 360), 80
# 画面から実行できる手順と、受け付ける数の範囲（引数は数だけ。文字列は渡さない）
STEPS = {"fetch": None, "gen": ("--episodes", 10, 1000), "train": ("--steps", 100, 20000), "eval": None}
DONE_FILES = {"fetch": "models/unitree-g1-mujoco/assets/scene_33dof.xml", "gen": "data/g1-reach-demos/meta/info.json",
              "train": "runs/act/config.json", "eval": "runs/eval.json"}

lock = threading.Lock()
job = {"step": None, "proc": None, "log": collections.deque(maxlen=LOG_LINES), "code": None}
viewer = {"proc": None}
render_pool = ThreadPoolExecutor(max_workers=1)  # GL は作ったスレッドでしか使えないので、描画は常に同じ 1 本で行う
_sim = {}


def read_json(rel):
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


def status():
    done = {k: (ROOT / v).exists() for k, v in DONE_FILES.items()}
    info = read_json("data/g1-reach-demos/meta/info.json") or {}
    with lock:
        running = job["step"] if job["proc"] and job["proc"].poll() is None else None
        return {"done": done, "running": running, "code": job["code"], "log": list(job["log"]),
                "episodes": info.get("total_episodes"), "eval": read_json("runs/eval.json"),
                "viewer": bool(viewer["proc"] and viewer["proc"].poll() is None)}


def pump(proc):
    for line in proc.stdout:
        line = line.rstrip()
        if line and not line.startswith(NOISE) and not any(n in line for n in NOISE):
            with lock:
                job["log"].append(line)
    code = proc.wait()
    with lock:
        job["code"] = code
        job["log"].append(f"--- 終了（コード {code}）---")


def start(step, n):
    if step not in STEPS:
        return 400, "知らない手順"
    args = []
    if STEPS[step]:
        flag, lo, hi = STEPS[step]
        if n is None:
            n = {"gen": 200, "train": 3000}[step]
        if not isinstance(n, int) or isinstance(n, bool) or not lo <= n <= hi:
            return 400, f"数は {lo}〜{hi} の整数"
        args = [flag, str(n)]
    with lock:
        if job["proc"] and job["proc"].poll() is None:
            return 409, f"{job['step']} を実行中"
        proc = subprocess.Popen([str(ROOT / "run.sh"), step, *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        job.update(step=step, proc=proc, code=None)
        job["log"].clear(); job["log"].append(f"$ ./run.sh {step} {' '.join(args)}")
    threading.Thread(target=pump, args=(proc,), daemon=True).start()
    return 200, "started"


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
    """初回だけ、環境・方策・描画を作る（描画スレッドの中で呼ぶ）。"""
    if not _sim:
        import mujoco
        from g1_imitation.env import G1ReachEnv
        from g1_imitation.policy import load_policy
        from g1_imitation.rollout import XML, set_camera
        os.chdir(ROOT)
        env = G1ReachEnv(XML)
        cam = mujoco.MjvCamera(); set_camera(cam)
        _sim.update(env=env, cam=cam, rend=mujoco.Renderer(env.m, FRAME_SIZE[1], FRAME_SIZE[0]), bundle=load_policy("runs/act"))
    return _sim


def _frames(kind, seed):
    from PIL import Image
    from g1_imitation.rollout import add_marker, rollout
    s, frames = _sim_state(), []

    def on_step(env, target, t, d):
        s["rend"].update_scene(env.d, camera=s["cam"])
        add_marker(s["rend"].scene, target)
        buf = io.BytesIO()
        Image.fromarray(s["rend"].render()).save(buf, "JPEG", quality=JPEG_QUALITY)
        frames.append(base64.b64encode(buf.getvalue()).decode())

    res = rollout(s["env"], s["bundle"], kind, seed, on_step)
    return {"frames": frames, "dists": res["dists"], "final": res["final"], "success": res["success"], "collided": res["collided"]}


def play(kind, seed):
    if kind not in ("ACT", "random") or not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 10**6:
        return 400, "kind か seed が不正"
    if not (ROOT / DONE_FILES["fetch"]).exists() or not (ROOT / DONE_FILES["train"]).exists():
        return 409, "先に fetch と train をする"
    return 200, render_pool.submit(_frames, kind, seed).result()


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
        if self.path == "/":
            return self._send(200, HTML.read_bytes(), "text/html")
        if self.path == "/api/status":
            return self._send(200, status())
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
                code, msg = start(body.get("step"), body.get("n"))
            elif self.path == "/api/stop":
                code, msg = stop()
            elif self.path == "/api/view":
                code, msg = open_viewer()
            elif self.path == "/api/play":
                code, msg = play(body.get("kind"), body.get("seed"))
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
