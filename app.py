"""
app.py -- local server: the project pages plus the trained solver.

  C:\\venvs\\cube\\Scripts\\python.exe app.py            -> opens http://127.0.0.1:5057/cube3d.html
  ... app.py --lan                                     also reachable from your phone on the same Wi-Fi
  ... app.py --best                                    longer search, shorter solutions (both weights, N = 10,000)

GET  api/status   model, device, longest search time
POST api/solve    {"facelets": 54 letters, URFDLB order}  -> verified solution, proven lower bound on the distance
POST api/exact    {"facelets": ..., "moves": a known solution, optional}  -> starts the proof (optimal.py, all CPU cores)
GET  api/exact    progress, then the exact distance, entropy and number of shortest solutions
POST api/exact/cancel
Only the pages and result files listed in PUBLIC are served, never the rest of the folder.
--lan has no password: use it on your own network only.
"""
import argparse
import threading
import time
from importlib.util import find_spec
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
    return jsonify(exact=find_spec("numba") is not None, model=S["model"], device=str(S["h"].dev), max_secs=int(sum(len(p[0]) * p[3] for p in S["plans"])))


def read_cube():
    """(state, request body, None) or (None, None, error response)."""
    body = request.get_json(silent=True)                    # JSON only: other sites cannot post here from a browser form
    try:
        s = cc.from_facelet_string(str((body or {})["facelets"]).upper())
    except (KeyError, TypeError, ValueError):
        return None, None, (jsonify(error="Send 54 letters from URFDLB."), 400)
    ok, why = cc.is_legal(s)
    if not ok:
        return None, None, (jsonify(error=f"Not a real cube: {why}."), 400)
    return s, body, None


# ---------------------------------------------------------------- exact score: one background job at a time
JOB = {"state": "idle"}
JOB_LOCK = threading.Lock()


def exact_job(s, known):
    from optimal import Cancelled, Optimal
    from state_entropy import S_BITS, percent_solved
    t0 = time.time()
    try:
        if "op" not in S:
            JOB["step"] = "Loading the 2.2 GB table (built once if missing)"
            S["op"] = Optimal()
        op = S["op"]
        if JOB["cancel"]:
            raise Cancelled
        op._cancel = False
        lo, hi = S["ex"].bounds(s)
        if hi is None and known is None:                     # a short known solution saves the most expensive step
            JOB["step"] = "Finding a first solution"
            with LOCK:
                for lams, N, caps, secs in S["plans"]:
                    known, _ = sv.portfolio(s, S["h"], lams, N, caps, secs, -1, S["ex"].eg)
                    if known is not None:
                        break
        top = min(20, len(known)) if known is not None else 20
        JOB["step"] = f"Ruling out solutions with {lo} moves"
        d, moves = op.solve(s, lo, top + (known is None), lambda n: JOB.update(step=f"Nothing with {n} moves. Trying {n + 1}"))
        moves = known if moves is None else moves
        JOB["step"] = f"{d} moves is the shortest. Counting solutions"
        routes = op.count_shortest(s, d)[1] if d <= 17 else None    # 18 and up would take many minutes
        JOB.update(state="done", result={"d": d, "moves": cc.format_moves(moves), "S_bits": float(S_BITS[d]),
                                         "percent": float(percent_solved(S_BITS[d])), "routes": routes, "secs": time.time() - t0})
        print(f"  exact: {d} moves, {S_BITS[d]:.2f} bits, {time.time() - t0:.1f}s", flush=True)
    except Cancelled:
        JOB.update(state="cancelled")
    except Exception as e:                                   # noqa: BLE001 -- shown on the page
        JOB.update(state="error", error=f"{type(e).__name__}: {e}")


@app.post("/api/exact")
def exact_start():
    s, body, bad = read_cube()
    if bad:
        return bad
    known = None
    if body.get("moves"):
        try:
            known = cc.reduce_moves(cc.parse_moves(str(body["moves"])))
        except ValueError:
            known = None
        if known is not None and not sv.verify(s, known):
            known = None                                     # never trust an unchecked upper bound
    with JOB_LOCK:
        if JOB["state"] == "running":
            return jsonify(error="Already scoring another cube. Cancel it or wait."), 429
        JOB.clear()
        JOB.update(state="running", step="Starting", t0=time.time(), cancel=False)
    threading.Thread(target=exact_job, args=(s, known), daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/exact")
def exact_status():
    j = dict(JOB)
    if "t0" in j:
        j["elapsed"] = time.time() - j.pop("t0")
    return jsonify(j)


@app.post("/api/exact/cancel")
def exact_cancel():
    if request.get_json(silent=True) is None:
        return jsonify(error="JSON only"), 400
    JOB["cancel"] = True
    if "op" in S:
        S["op"].cancel()
    return jsonify(ok=True)


@app.post("/api/solve")
def api_solve():
    s, _, bad = read_cube()
    if bad:
        return bad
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
