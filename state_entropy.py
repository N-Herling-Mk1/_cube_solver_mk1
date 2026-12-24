"""
state_entropy.py -- "how solved is this cube?" as an entropy, for one state or along a whole state path.

Definition (spec section 10). The macrostate is "at most d moves from solved". Its Boltzmann entropy is

    S(d) = log2 #{ s' : d(s') <= d }     bits

S = 0 only for the solved cube and S = log2 |G| = 65.23 at d = 20 (every state). 100 * (1 - S / 65.23) is the
"percent solved". 2^(S - 65.23) is the fraction of all cubes that are at least as close to solved.
State counts per distance: cube20.org (Rokicki, Kociemba, Davidson, Dethridge); exact for d <= 15, estimates for 16-20.

d(s) comes with a proof, not a guess: every state gets a bracket lo <= d <= hi.
  exact    d <= 10: meet in the middle, table (d <= 5) against all states within 5 moves of s
  lo       11 for anything deeper
  hi       length of a known path back to solved; with --solve, also the learned solver's verified solution
  path     neighbours on a path differ by at most 1 in d, so good bounds spread along the path
The learned model never sets d by itself: it only finds solutions, and each one is replayed.

  python state_entropy.py --moves "R U R' U' F2 D L"          score every state along this path
  python state_entropy.py --csv cube3d_trajectory_20moves.csv  a path exported from the 3D page or cube_repl.py
  python state_entropy.py --paths 50 --kmax 25 --solve         SYNTH random scrambles: population curves

Output: results/paths/<name>.csv (one row per state) and, for --paths, <name>_summary.csv (one row per step k).
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import cube_core as cc

GOD = 20
# positions at distance d, HTM, https://cube20.org/  (d >= 16 are estimates)
COUNTS = [1, 18, 243, 3240, 43239, 574908, 7618438, 100803036, 1332343288, 17596479795, 232248063316,
          3063288809012, 40374425656248, 531653418284628, 6989320578825358, 91365146187124313,
          1_100_000_000_000_000_000, 12_000_000_000_000_000_000, 29_000_000_000_000_000_000,
          1_500_000_000_000_000_000, 490_000_000]


def _cumulative():
    """#{d(s) <= d}. Counted up from 0 for d <= 17 and down from |G| for d >= 18, where the count is all but complete."""
    up = np.cumsum([float(c) for c in COUNTS])
    down = [float(cc.GROUP_ORDER - sum(COUNTS[d + 1:])) for d in range(GOD + 1)]
    return np.array([up[d] if d <= 17 else down[d] for d in range(GOD + 1)])


S_BITS = np.log2(_cumulative())                                     # S(d), d = 0..20


def percent_solved(S):
    return 100.0 * (1.0 - np.asarray(S) / cc.LOG2_GROUP)


class ExactDistance:
    """Exact d(s) for d <= 2K (K = table depth, 5 -> 10), otherwise the proven lower bound 2K + 1."""

    def __init__(self, table_path):
        from solve import Endgame
        self.eg = Endgame(table_path)
        self.K = self.eg.K
        self.balls = [np.arange(54, dtype=np.uint8)[None]]           # sticker permutations at distance j from solved
        for j in range(1, self.K + 1):
            kids = self.balls[-1][:, cc.MOVE_PERMS].reshape(-1, 54)
            packed = cc.pack_states(kids // 9)                       # sticker index // 9 = its colour
            new = np.nonzero(self.eg.distance(packed) == j)[0]
            _, first = np.unique(self.eg._hash(packed[new]), return_index=True)
            self.balls.append(kids[new[first]])

    def bounds(self, s):
        """(lo, hi_or_None). lo == hi means exact."""
        s = np.asarray(s, np.uint8)
        d0 = int(self.eg.distance(cc.pack_states(s))[0])
        if d0 >= 0:
            return d0, d0
        for j in range(1, self.K + 1):                               # any d <= K + j must split as j + (<= K)
            d = self.eg.distance(cc.pack_states(s[self.balls[j]]))
            if (d >= 0).any():
                v = j + int(d[d >= 0].min())
                return v, v
        return 2 * self.K + 1, None


def spread_bounds(lo, hi):
    """|d(s_t) - d(s_u)| <= |t - u| along a path: tighten lo and hi in place, both directions."""
    for idx in (range(1, len(lo)), range(len(lo) - 2, -1, -1)):
        for t in idx:
            u = t - 1 if idx.step == 1 else t + 1
            hi[t] = min(hi[t], hi[u] + 1)
            lo[t] = max(lo[t], lo[u] - 1)
    return lo, hi


class PathScorer:
    def __init__(self, table, ctg_model=None, depth_model=None, solve=False, N=1000, max_nodes=2_000_000,
                 time_limit=30.0, device="auto"):
        self.ex = ExactDistance(table)
        self.h = self.depth = None
        self.solve, self.N, self.max_nodes, self.time_limit = solve, N, max_nodes, time_limit
        if ctg_model and Path(ctg_model).exists():
            from solve import CostToGo
            self.h = CostToGo(ctg_model, device)
        elif solve:
            raise SystemExit(f"--solve needs the cost-to-go model: {ctg_model} not found")
        if depth_model and Path(depth_model).exists():
            import nets
            dev = nets.pick_device(device)
            self.depth = (*nets.load_model(depth_model, dev), dev)

    def score(self, moves, note=None):
        """Rows for step 0 (solved) .. len(moves)."""
        S = [cc.SOLVED]
        for m in moves:
            S.append(S[-1][cc.MOVE_PERMS[m]])
        S = np.stack(S)
        n = len(S)
        lo, hi = np.zeros(n, int), np.zeros(n, int)
        for t in range(n):
            lo[t], h_ = self.ex.bounds(S[t])
            hi[t] = h_ if h_ is not None else min(GOD, len(cc.reduce_moves(moves[:t])))
            if note:
                note(f"exact {t + 1}/{n}")
        spread_bounds(lo, hi)
        if self.solve:
            from solve import bwas, verify
            for t in range(n - 1, -1, -1):                           # deepest first: its bound helps the others
                if hi[t] > lo[t]:
                    mv, _ = bwas(S[t], self.h, 0.6, self.N, self.max_nodes, self.time_limit, endgame=self.ex.eg)
                    if verify(S[t], mv) and len(mv) < hi[t]:
                        hi[t] = len(mv)
                        spread_bounds(lo, hi)
                if note:
                    note(f"solve {n - t}/{n}")
        assert (lo <= hi).all(), "bounds crossed: a table or solver bug"
        f = cc.batch_features(S)
        J = self.h(S) if self.h else None
        kh = Hp = None
        if self.depth:
            import nets
            model, meta, dev = self.depth
            z = nets.predict(model, S, dev).astype(np.float64)
            p = np.exp(z - z.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            kh = p @ np.arange(meta["kmin"], meta["kmax"] + 1)
            Hp = -(p * np.log2(np.maximum(p, 1e-300))).sum(axis=1)
        rows = []
        for t in range(n):
            a, b = S_BITS[lo[t]], S_BITS[hi[t]]
            rows.append({
                "step": t, "move": cc.MOVE_NAMES[moves[t - 1]] if t else "",
                "d_lo": int(lo[t]), "d_hi": int(hi[t]), "d_exact": int(lo[t] == hi[t]),
                "S_lo_bits": round(float(a), 4), "S_hi_bits": round(float(b), 4),
                "pct_solved_lo": round(float(percent_solved(b)), 3), "pct_solved_hi": round(float(percent_solved(a)), 3),
                "J": "" if J is None else round(float(J[t]), 3),
                "k_hat": "" if kh is None or t == 0 else round(float(kh[t]), 3),
                "H_depth_bits": "" if Hp is None or t == 0 else round(float(Hp[t]), 4),
                "misplaced": int(f["misplaced"][t]), "face_mix_bits": round(float(f["face_mix_bits"][t]), 4),
                "facelets": cc.facelet_string(S[t])})
        return rows


def describe(lo, hi):
    """One-line readout for a state with lo <= d <= hi."""
    a, b = S_BITS[lo], S_BITS[hi]
    if lo == hi:
        return f"d = {lo} exactly   S = {a:.2f} of {cc.LOG2_GROUP:.2f} bits   {percent_solved(a):.1f}% solved"
    return (f"d in {lo}..{hi}   S = {a:.2f}..{b:.2f} of {cc.LOG2_GROUP:.2f} bits   "
            f"{percent_solved(b):.1f}..{percent_solved(a):.1f}% solved")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--moves")
    ap.add_argument("--csv", help="trajectory CSV (3D page Export, or cube_repl save)")
    ap.add_argument("--paths", type=int, default=0, help="number of SYNTH random scrambles")
    ap.add_argument("--kmax", type=int, default=25, help="scramble length for --paths")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--solve", action="store_true", help="tighten d > 10 with the learned solver")
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--max-nodes", type=int, default=2_000_000)
    ap.add_argument("--time-limit", type=float, default=30.0, help="solver seconds per state")
    ap.add_argument("--table", default="results/score_table_face_k5.npz")
    ap.add_argument("--ctg-model", default="models/ctg_model.pt")
    ap.add_argument("--depth-model", default="models/depth_model.pt")
    ap.add_argument("--no-models", action="store_true", help="numpy only: skip J and the depth posterior")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/paths")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if sum(map(bool, (a.moves, a.csv, a.paths))) != 1:
        raise SystemExit("give exactly one of --moves, --csv, --paths")
    if a.no_models and a.solve:
        raise SystemExit("--solve needs the model; drop --no-models")

    print("[state_entropy] building the exact-distance tables ...", flush=True)
    t0 = time.time()
    sc = PathScorer(a.table, None if a.no_models else a.ctg_model, None if a.no_models else a.depth_model,
                    a.solve, a.N, a.max_nodes, a.time_limit, a.device)
    print(f"  ready in {time.time() - t0:.1f}s   exact d up to {2 * sc.ex.K}   J: {'yes' if sc.h else 'no'}   "
          f"P(k|s): {'yes' if sc.depth else 'no (train depth_model.py)'}   solver: {'on' if a.solve else 'off'}")
    if a.moves:
        paths, kind = [cc.parse_moves(a.moves)], "moves"
    elif a.csv:
        ok, why = cc.verify_trajectory_csv(a.csv)
        if not ok:
            raise SystemExit(f"{a.csv}: {why}")
        with open(a.csv, newline="") as fh:
            paths, kind = [[cc.NAME_TO_MOVE[r["move"].strip()] for r in csv.DictReader(fh) if r["move"].strip()]], "csv"
    else:
        rng = np.random.default_rng(a.seed)
        paths, kind = [cc.random_moves(a.kmax, rng) for _ in range(a.paths)], "SYNTH"
    tag = "".join(ch for ch in a.tag if ch.isalnum() or ch in "-_")
    stem = f"paths_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{kind}" + (f"_{tag}" if tag else "")
    out = Path(a.out)
    all_rows, t0 = [], time.time()
    for i, mv in enumerate(paths):
        el = time.time() - t0
        eta = f"eta {el / i * (len(paths) - i):.0f}s" if i else ""
        rows = sc.score(mv, lambda m: cc.status_line(f"  path {i + 1}/{len(paths)}  {m}  elapsed {time.time() - t0:.0f}s  {eta}"))
        for r in rows:
            all_rows.append({"path": i, "data_origin": "SYNTH" if a.paths else "user", **r})
        write_csv(out / f"{stem}.csv", all_rows)                     # rewritten per path: Ctrl-C keeps finished paths
    print()
    if len(paths) == 1:
        print("  step move   d        S bits          % solved" + ("       J" if sc.h else "") + ("   E[k|s]  H(K|s)" if sc.depth else ""))
        for r in all_rows:
            e = r["d_exact"]
            d = f"{r['d_lo']}" if e else f"{r['d_lo']}-{r['d_hi']}"
            S = f"{r['S_lo_bits']:.2f}" if e else f"{r['S_lo_bits']:.2f}-{r['S_hi_bits']:.2f}"
            p = f"{r['pct_solved_lo']:.1f}" if e else f"{r['pct_solved_lo']:.1f}-{r['pct_solved_hi']:.1f}"
            print(f"  {r['step']:4d} {r['move']:<4}  {d:<7}  {S:<14}  {p:<10}" + (f"  {r['J']:6.2f}" if sc.h else "")
                  + (f"  {r['k_hat']:>6}  {r['H_depth_bits']:>6}" if sc.depth else ""))
    else:
        summ = []
        for k in range(a.kmax + 1):
            R = [r for r in all_rows if r["step"] == k]
            m = lambda c: round(float(np.mean([r[c] for r in R])), 4) if R[0][c] != "" else ""
            summ.append({"k": k, "n": len(R), "data_origin": "SYNTH", "frac_exact": m("d_exact"),
                         "mean_d_lo": m("d_lo"), "mean_d_hi": m("d_hi"), "mean_S_lo_bits": m("S_lo_bits"),
                         "mean_S_hi_bits": m("S_hi_bits"), "mean_pct_solved_lo": m("pct_solved_lo"),
                         "mean_pct_solved_hi": m("pct_solved_hi"), "mean_J": m("J"), "mean_k_hat": m("k_hat"),
                         "mean_H_depth_bits": m("H_depth_bits")})
        write_csv(out / f"{stem}_summary.csv", summ)
        print("  SYNTH random scrambles, mean over paths\n     k  exact   d lo    d hi    S lo    S hi")
        for r in summ:
            print(f"  {r['k']:4d}  {100 * r['frac_exact']:4.0f}%  {r['mean_d_lo']:5.2f}   {r['mean_d_hi']:5.2f}   "
                  f"{r['mean_S_lo_bits']:5.2f}   {r['mean_S_hi_bits']:5.2f}")
        print(f"  summary  -> {out / (stem + '_summary.csv')}")
    print(f"  per-state rows -> {out / (stem + '.csv')}   ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
