"""
app.py -- local server: the project pages plus the trained solver.

  C:\\venvs\\cube\\Scripts\\python.exe app.py            -> opens http://127.0.0.1:5057/cube3d.html
  ... app.py --lan                                     also reachable from your phone on the same Wi-Fi
  ... app.py --best                                    longer search, shorter solutions (both weights, N = 10,000)

GET  api/status   model, device, longest search time
POST api/solve    {"facelets": 54 letters, URFDLB order}  -> verified solution, proven lower bound on the distance
Only the pages and result files listed in PUBLIC are served, never the rest of the folder.
--lan has no password: use it on your own network only.
"""
import argparse
import threading
import time
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory

import cube_core as cc
import solve as sv
from state_entropy import ExactDistance

HERE = Path(__file__).resolve().parent
PUBLIC_PAGES = {"index.html", "cube3d.html", "genealogy.html"}
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 4096
LOCK = threading.Lock()                                    # one search at a time on the GPU
S = {}


def load(model, table, device="auto", best=False):
    S["h"] = sv.CostToGo(model, device)
    S["ex"] = ExactDistance(table)
    # (weights, states per step, node caps, seconds per weight); the second plan runs only if the first finds nothing
    small, big = ([0.6], 1000, [3_000_000], 30.0), ([0.6], 10_000, [20_000_000], 150.0)
    S["plans"] = [([0.6, 0.8], 10_000, [20_000_000, 20_000_000], 150.0)] if best else [small, big]
    S["model"] = Path(model).stem


@app.get("/")
def home():
    return send_from_directory(HERE, "index.html")


@app.get("/<path:name>")
def page(name):
    if name in PUBLIC_PAGES or (name.startswith(("models/", "results/")) and name.endswith(".csv") and ".." not in name):
        return send_from_directory(HERE, name)
    abort(404)


@app.get("/api/status")
def status():
    return jsonify(model=S["model"], device=str(S["h"].dev), max_secs=int(sum(len(p[0]) * p[3] for p in S["plans"])))


@app.post("/api/solve")
def api_solve():
    body = request.get_json(silent=True)                    # JSON only: other sites cannot post here from a browser form
    try:
        s = cc.from_facelet_string(str((body or {})["facelets"]).upper())
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Send 54 letters from URFDLB."), 400
    ok, why = cc.is_legal(s)
    if not ok:
        return jsonify(error=f"Not a real cube: {why}."), 400
    if not LOCK.acquire(blocking=False):
        return jsonify(error="Already solving another cube. Try again in a moment."), 429
    try:
        t0 = time.time()
        lo, hi = S["ex"].bounds(s)
        moves = None
        for lams, N, caps, secs in S["plans"]:
            moves, _ = sv.portfolio(s, S["h"], lams, N, caps, secs, hi if hi is not None else -1, S["ex"].eg)
            if moves is not None:
                break
        if moves is None:
            return jsonify(error="No solution found within the search limit. Try app.py --best."), 422
        print(f"  solved in {len(moves)} moves, {time.time() - t0:.1f}s", flush=True)
        return jsonify(moves=cc.format_moves(moves), length=len(moves), secs=time.time() - t0, d_lo=lo, optimal=len(moves) == lo)
    finally:
        LOCK.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="default: the wide network (J5) if present, else ctg_model (J4)")
    ap.add_argument("--table", default="results/score_table_face_k5.npz")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=5057)
    ap.add_argument("--lan", action="store_true")
    ap.add_argument("--best", action="store_true")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    a = ap.parse_args()
    if not a.model:
        a.model = next((m for m in ("models/ctg_wide_model.pt", "models/ctg_model.pt") if (HERE / m).exists()), None)
        if not a.model:
            raise SystemExit("no trained network in models\\")
        a.model = str(HERE / a.model)
    a.table = str(HERE / a.table)
    print("[app] loading the solver and exact tables (a few seconds) ...", flush=True)
    load(a.model, a.table, a.device, a.best)
    print(f"[app] {S['model']} on {S['h'].dev}   open http://127.0.0.1:{a.port}/   Ctrl-C stops it")
    if a.lan:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as k:
            try:
                k.connect(("10.255.255.255", 1))
                print(f"[app] phone, same Wi-Fi: http://{k.getsockname()[0]}:{a.port}/cube3d.html   (Windows may ask to allow access)")
            except OSError:
                print("[app] no network address found for --lan")
    if not a.no_open:
        import webbrowser
        threading.Timer(1.0, webbrowser.open, [f"http://127.0.0.1:{a.port}/cube3d.html"]).start()
    app.run(host="0.0.0.0" if a.lan else "127.0.0.1", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
