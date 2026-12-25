"""
exact_paths.py -- replace the ranges on the scored state paths with exact values, then grade the solver.

  C:\\venvs\\cube\\Scripts\\python.exe exact_paths.py                 everything, resumes where it stopped
  ... exact_paths.py --hours 8                                       stop starting new states after 8 hours

Part 1, all states of the newest results/paths/*_overnight.csv (SYNTH scrambles):
  d        exact distance (optimal.py)              S       = log2 #{states at most d away}
  n_routes number of different shortest solutions   S_path = log2 n_routes     (only for d <= --count-max: costly)
  n_paths  the same with U D and D U counted separately; most of that number is just such swaps
Part 2, the 100 hard scrambles: exact d against the learned solver's length, i.e. how many moves it wastes.
Shallow steps first across all paths, so stopping early still leaves complete curves up to some step.
Saved after every state. Ctrl-C is safe.

Writes results/paths/<input>_exact.csv, _exact_summary.csv (per step), _exact_by_distance.csv, results/hard_exact.csv
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

import cube_core as cc
from optimal import Optimal
from state_entropy import S_BITS

HERE = Path(__file__).resolve().parent


def read(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write(p, rows):
    if not rows:
        return
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)


def mean(v):
    return round(float(np.mean(v)), 4) if len(v) else ""


class Clock:
    def __init__(self, hours):
        self.t0, self.limit = time.time(), hours * 3600 if hours else float("inf")

    def out(self):
        return time.time() - self.t0 > self.limit

    def text(self):
        s = int(time.time() - self.t0)
        return f"{s // 3600}h{s % 3600 // 60:02d}m"


def summaries(R, src, done):
    """Per step and per distance. A step counts as exact only for the states already finished."""
    steps = []
    for k in sorted({int(r["step"]) for r in R}):
        A = [r for r in R if int(r["step"]) == k]
        X = [r for r in A if r["d"] != ""]
        P = [r for r in X if r["S_path_bits"] != ""]
        steps.append({"k": k, "n": len(A), "data_origin": "SYNTH", "n_exact": len(X),
                      "mean_d": mean([int(r["d"]) for r in X]) if len(X) == len(A) else "",
                      "mean_S_lo_bits": mean([S_BITS[int(r["d_lo"])] for r in A]),
                      "mean_S_hi_bits": mean([S_BITS[int(r["d_hi"])] for r in A]),
                      "mean_H_depth_bits": mean([float(r["H_depth_bits"]) for r in A if r["H_depth_bits"] != ""]),
                      "n_counted": len(P), "mean_S_path_bits": mean([float(r["S_path_bits"]) for r in P]) if len(P) == len(A) else ""})
    write(src.with_name(src.stem + "_exact_summary.csv"), steps)
    dist = []
    for d in range(21):
        P = [float(r["S_path_bits"]) for r in R if r["d"] == str(d) and r["S_path_bits"] != ""]
        H = [float(r["H_depth_bits"]) for r in R if r["d"] == str(d) and r["H_depth_bits"] != ""]
        if P:
            dist.append({"d": d, "data_origin": "SYNTH", "n": len(P), "frac_single": round(sum(v == 0 for v in P) / len(P), 3), "S_bits": round(float(S_BITS[d]), 4),
                         "mean_S_path_bits": mean(P), "min_S_path_bits": min(P), "max_S_path_bits": max(P), "mean_H_depth_bits": mean(H)})
    write(src.with_name(src.stem + "_exact_by_distance.csv"), dist)
    return steps, dist


def part1(op, src, a, clock):
    dst = src.with_name(src.stem + "_exact.csv")
    R = read(src)
    old = {(r["path"], r["step"]): r for r in read(dst)} if dst.exists() else {}
    for r in R:
        o = old.get((r["path"], r["step"]), {})
        r.update({c: o.get(c, "") for c in ("d", "n_routes", "n_paths", "S_path_bits", "secs_exact")})
        if o:
            r["d_lo"], r["d_hi"] = o["d_lo"], o["d_hi"]
    at = {(int(r["path"]), int(r["step"])): r for r in R}
    order = sorted(at, key=lambda t: (t[1], t[0]))
    need_count = lambda r: r["n_paths"] == "" and (r["d"] == "" or int(r["d"]) <= a.count_max)
    todo = [t for t in order if at[t]["d"] == "" or need_count(at[t])]
    print(f"[1/2] {len(R)} states on {len({t[0] for t in at})} SYNTH paths, {len(todo)} to do   -> {dst.name}")
    last = 0
    for i, t in enumerate(todo, 1):
        if clock.out():
            break
        r, t0 = at[t], time.time()
        s = cc.from_facelet_string(r["facelets"])
        lo, hi = int(r["d_lo"]), int(r["d_hi"])
        for u in ((t[0], t[1] - 1), (t[0], t[1] + 1)):            # neighbours on a path differ by at most one move
            if u in at:
                lo, hi = max(lo, int(at[u]["d_lo"]) - 1), min(hi, int(at[u]["d_hi"]) + 1)
        tell = lambda what: cc.status_line(f"  state {i}/{len(todo)}  path {t[0]} step {t[1]}  {what}  {time.time() - t0:.0f}s   elapsed {clock.text()}")
        tell(f"d in {lo}..{hi}")
        d = int(r["d"]) if r["d"] != "" else op.solve(s, lo, hi, lambda n: tell(f"more than {n} moves"))[0] if lo < hi else lo
        r["d"] = str(d)
        r["d_lo"] = r["d_hi"] = str(d)
        if d <= a.count_max and r["n_paths"] == "":
            tell(f"d = {d}, counting shortest paths")
            n, routes = op.count_shortest(s, d)
            r["n_paths"], r["n_routes"], r["S_path_bits"] = str(n), str(routes), str(round(float(np.log2(routes)), 4))
        r["secs_exact"] = str(round(time.time() - t0, 2))
        if time.time() - last > 5 or i == len(todo):
            write(dst, R)
            last = time.time()
    write(dst, R)
    print()
    steps, dist = summaries(R, src, a)
    print("     k  exact   mean d   S (bits)        H(K|s)   S_path")
    for q in steps:
        S = f"{q['mean_S_lo_bits']:.2f}" if q["n_exact"] == q["n"] else f"{q['mean_S_lo_bits']:.1f}-{q['mean_S_hi_bits']:.1f}"
        f = lambda v, p=2: f"{v:.{p}f}" if v != "" else "-"
        print(f"  {q['k']:4d}  {q['n_exact']:3d}/{q['n']:<3d} {f(q['mean_d']):>6}   {S:<13}  {f(q['mean_H_depth_bits']):>6}   {f(q['mean_S_path_bits']):>6}")
    print("\n     d     n   one route   S_path mean   min    max")
    for q in dist:
        print(f"  {q['d']:4d}  {q['n']:4d}   {100 * q['frac_single']:8.0f}%   {q['mean_S_path_bits']:8.2f}   {q['min_S_path_bits']:5.2f}  {q['max_S_path_bits']:5.2f}")
    return all(r["d"] != "" for r in R)


def part2(op, a, clock):
    files = {t: sorted((HERE / "models").glob(f"solve_bench_*_{t}.csv")) for t in ("hard_J4", "hard_J5")}
    if not all(files.values()):
        print("[2/2] hard benchmark files not found, skipped")
        return
    A, B = (read(files[t][-1]) for t in ("hard_J4", "hard_J5"))
    dst = HERE / "results" / "hard_exact.csv"
    done = {r["facelets"]: r for r in read(dst)} if dst.exists() else {}
    rows = list(done.values())
    todo = [(x, y) for x, y in zip(A, B) if x["facelets"] not in done]
    print(f"\n[2/2] {len(A)} hard SYNTH scrambles, {len(todo)} to do   -> {dst.relative_to(HERE)}")
    for i, (x, y) in enumerate(todo, 1):
        if clock.out():
            break
        t0 = time.time()
        L = [int(v["sol_len"]) for v in (x, y) if v["solved"] == "1"]
        tell = lambda what: cc.status_line(f"  cube {i}/{len(todo)}  {what}  {time.time() - t0:.0f}s   elapsed {clock.text()}")
        tell("starting")
        d, _ = op.solve(cc.from_facelet_string(x["facelets"]), 0, min(L + [20]), lambda n: tell(f"more than {n} moves"))
        rows.append({"data_origin": "SYNTH", "d": str(d), "S_bits": round(float(S_BITS[d]), 4), "len_J4": x["sol_len"], "len_J5": y["sol_len"],
                     "secs_exact": round(time.time() - t0, 2), "facelets": x["facelets"]})
        write(dst, rows)
    print()
    if rows:
        d = np.array([int(r["d"]) for r in rows])
        print(f"  {len(rows)} cubes, true distance: " + ", ".join(f"{v}: {int((d == v).sum())}" for v in sorted(set(d.tolist()))) + f"   mean {d.mean():.2f}")
        for t in ("len_J4", "len_J5"):
            w = [int(r[t]) - int(r["d"]) for r in rows if r[t]]
            if w:
                print(f"  {t[4:]}: solved {len(w)}, wasted {np.mean(w):.2f} moves on average, shortest possible on {sum(v == 0 for v in w)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", help="scored paths CSV (default: newest *_overnight.csv)")
    ap.add_argument("--count-max", type=int, default=17, help="count shortest paths up to this distance")
    ap.add_argument("--hours", type=float, default=0, help="stop starting new states after this long (0 = no limit)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    f = [Path(a.paths)] if a.paths else sorted((HERE / "results" / "paths").glob("*_overnight.csv"))
    if not f:
        raise SystemExit("no scored paths found: run state_entropy.py --paths 50 --kmax 25 --solve --tag overnight")
    clock = Clock(a.hours)
    op = Optimal(threads=a.threads)
    try:
        full = part1(op, f[-1], a, clock)
        if full:
            part2(op, a, clock)
    except KeyboardInterrupt:
        print("\n\n[exact] stopped. Finished states are saved; the same command continues.")
        raise SystemExit(130)
    if clock.out():
        print("\n[exact] time limit reached. Run it again to continue.")
    else:
        print("\n[exact] ALL DONE. Now run make_site.py and send this output.")


if __name__ == "__main__":
    main()
