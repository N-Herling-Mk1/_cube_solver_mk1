"""
compare_twophase.py -- check solve.py benchmark solutions against an external reference:
Kociemba's two-phase solver (pip package RubikTwoPhase, pure Python, by H. Kociemba).

Two-phase is NOT an optimal solver: it returns the shortest solution it finds within --timeout s.
So the comparison is one-sided:
  ours > ref   -> ours is PROVABLY suboptimal, by at least (ours - ref) moves
  ours = ref   -> tie (both may still be above the true distance)
  ours < ref   -> ours beat the reference in this time budget (still no optimality proof)
True distance is known only where exact_d is filled (d <= 5, from the score table).
best_known = min(ours, ref, reduced scramble) is the tightest upper bound on d we have per state.

Setup (once, into the cube venv):
  C:\\venvs\\cube\\Scripts\\python.exe -m pip install RubikTwoPhase
FIRST RUN builds ~80 MB of lookup tables into a 'twophase' subfolder of the CURRENT folder.
Kociemba's own estimate: about half an hour or longer, one time only. Later runs load them in seconds.

  python compare_twophase.py                              # newest models/solve_bench_*.csv
  python compare_twophase.py --bench models\\solve_bench_20261219_210000_big.csv --timeout 10
Output: <bench>_twophase_t<timeout>.csv next to the benchmark file (one file per timeout), plus a summary.
Benchmark files from before this version lack the facelets column: re-run solve.py to get one.
"""
import argparse
import csv
import glob
import os
import time
from pathlib import Path

import numpy as np

import cube_core as cc


def newest_bench(folder="models"):
    files = [f for f in glob.glob(os.path.join(folder, "solve_bench_*.csv")) if "_twophase" not in os.path.basename(f)]
    return max(files, key=os.path.basename) if files else None   # timestamp in the name; a git clone resets mtimes


def check_conventions(n=300, seed=0):
    """Our facelet layout + move indices vs twophase's, on random sequences (no tables needed)."""
    import twophase.cubie as cubie
    rng = np.random.default_rng(seed)
    for _ in range(n):
        mv = cc.random_moves(25, rng, prune="none")
        c = cubie.CubieCube()
        for m in mv:
            c.multiply(cubie.moveCube[m])
        if c.to_facelet_cube().to_string() != cc.facelet_string(cc.apply_moves(cc.SOLVED, mv)):
            return False
    return True


def parse_twophase(sol: str):
    """'U1 R2 F3 (3f)' -> our move indices. Raises on an error string."""
    if "(" not in sol:
        raise ValueError(f"twophase error: {sol}")
    moves = []
    for tok in sol.split("(")[0].split():
        face, k = tok[0], int(tok[1])
        moves.append(3 * cc.FACE_IDX[face] + (k - 1))
    return moves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", help="solve_bench_*.csv (default: newest in models/)")
    ap.add_argument("--timeout", type=float, default=5.0, help="two-phase search time per state (s)")
    a = ap.parse_args()

    bench = a.bench or newest_bench()
    if not bench or not os.path.exists(bench):
        raise SystemExit("no benchmark file found (run solve.py --bench ... first)")
    with open(bench, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "facelets" not in rows[0]:
        raise SystemExit(f"{bench} has no 'facelets' column (old format) -- re-run solve.py to regenerate")
    print(f"[twophase] benchmark: {bench}  ({len(rows)} states)")

    try:
        import twophase.cubie  # noqa: F401
    except ImportError:
        raise SystemExit("RubikTwoPhase not installed: C:\\venvs\\cube\\Scripts\\python.exe -m pip install RubikTwoPhase")
    print("[twophase] convention check (facelet layout + move numbering, 300 random sequences) ...", end=" ")
    if not check_conventions():
        raise SystemExit("MISMATCH -- conventions differ, comparison would be meaningless")
    print("identical")

    first = not os.path.isdir("twophase")
    if first:
        print("[twophase] FIRST RUN: building lookup tables into .\\twophase\\ -- about 30+ min, one time only.")
    t0 = time.time()
    import twophase.solver as sv
    print(f"[twophase] tables ready ({time.time() - t0:.0f}s)")

    out_rows = []
    pr_t0 = time.time()
    for n, r in enumerate(rows, 1):
        s = cc.from_facelet_string(r["facelets"])
        ours = int(r["sol_len"]) if r["solved"] == "1" else None
        t = time.time()
        ref_str = sv.solve(r["facelets"], 1, a.timeout)   # max_length 1 -> search the full timeout, return best
        ref_secs = time.time() - t
        ref_moves = parse_twophase(ref_str)
        if not np.array_equal(cc.apply_moves(s, ref_moves), cc.SOLVED):
            raise SystemExit(f"row {r['i']}: twophase solution does not solve the state -- stop, send output")
        ref = len(ref_moves)
        if ours is None:
            verdict, diff = "ours_unsolved", ""
        else:
            diff = ours - ref
            verdict = "ours_suboptimal" if diff > 0 else ("tie" if diff == 0 else "ours_shorter")
        known = [x for x in (ours, ref, int(r["reduced_len"])) if x is not None]
        out_rows.append({"i": r["i"], "walk_depth": r["walk_depth"], "reduced_len": r["reduced_len"],
                         "exact_d": r["exact_d"], "ours_len": "" if ours is None else ours, "ref_len": ref,
                         "ours_minus_ref": diff, "verdict": verdict, "best_known_upper_bound": min(known),
                         "ref_secs": round(ref_secs, 2), "ref_solution": cc.format_moves(ref_moves)})
        n_sub = sum(x["verdict"] == "ours_suboptimal" for x in out_rows)
        cc.status_line(f"  [{n:4d}/{len(rows)}] ours {ours} ref {ref}  suboptimal so far {n_sub}  "
                       f"elapsed {time.time() - pr_t0:.0f}s", end=n == len(rows))

    out_path = Path(bench).with_name(f"{Path(bench).stem}_twophase_t{a.timeout:g}.csv")   # timeout in name: runs never overwrite
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    cmp = [x for x in out_rows if x["verdict"] != "ours_unsolved"]
    sub = [x for x in cmp if x["verdict"] == "ours_suboptimal"]
    tie = [x for x in cmp if x["verdict"] == "tie"]
    shorter = [x for x in cmp if x["verdict"] == "ours_shorter"]
    print(f"\n  reference: Kociemba two-phase, {a.timeout:.1f}s per state (NOT optimal itself)")
    print(f"  compared {len(cmp)} solved states:  ours longer (provably suboptimal) {len(sub)}   "
          f"tie {len(tie)}   ours shorter {len(shorter)}")
    if sub:
        ex = [x["ours_minus_ref"] for x in sub]
        print(f"  excess where suboptimal: mean {np.mean(ex):.2f}, max {max(ex)} moves")
    if cmp:
        print(f"  mean length: ours {np.mean([x['ours_len'] for x in cmp]):.2f}   "
              f"ref {np.mean([x['ref_len'] for x in cmp]):.2f}")
        print("  by reduced scramble length:")
        bands = [(0, 5), (6, 10), (11, 15), (16, 20), (21, 30)]
        for lo, hi in bands:
            b = [x for x in cmp if lo <= int(x["reduced_len"]) <= hi]
            if b:
                print(f"    {lo:2d}-{hi:<2d}  n={len(b):3d}  ours {np.mean([x['ours_len'] for x in b]):5.2f}  "
                      f"ref {np.mean([x['ref_len'] for x in b]):5.2f}  "
                      f"suboptimal {sum(x['verdict'] == 'ours_suboptimal' for x in b):3d}")
    print(f"  per-state rows -> {out_path}")


if __name__ == "__main__":
    main()
