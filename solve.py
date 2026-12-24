"""
solve.py -- solve a cube with batch weighted A* guided by the learned cost-to-go J (spec section 9.4).

  f(s) = lam * g(s) + J(s)      expand the N lowest-f nodes per iteration

Every solution is replayed and verified. J is learned (not admissible), so solutions are
valid but NOT guaranteed optimal; length is an upper bound on the true distance.

Single state:
  python solve.py --moves "R U R' U' F2 D L"
  python solve.py --facelets UUUUUUUUURRRRRRRRR...
Benchmark (fresh SYNTH walks, uniform depth):
  python solve.py --bench 100 --kmin 1 --kmax 25 --exact-table results/score_table_face_k5.npz
Greedy baseline (no search, follow min J):
  python solve.py --bench 100 --greedy

Benchmark output (never overwritten):
  models/solve_bench_<YYYYmmdd_HHMMSS>[_<tag>].csv   one row per state, written as it goes
  models/solve_bench_<...>_meta.json                 run parameters + model info
Rows carry facelets, scramble and solution, so compare_twophase.py can re-check them.
  python solve.py --bench 100 --N 10000 --max-nodes 20000000 --time-limit 300 --tag big
Portfolio: --lam 0.6,0.8 runs BWAS once per weight (same N / node cap / time limit each),
keeps the SHORTEST verified solution, and stops early once a solution equals the exact distance.
Each weight's length and time is recorded (len_lam<w>, secs_lam<w>; empty = that weight failed,
"skip" = not run because an earlier weight already reached the exact distance).
  python solve.py --bench 100 --N 10000 --max-nodes 20000000 --time-limit 300 --lam 0.6,0.8 --tag port
Per-weight node cap: --max-nodes takes one value for all weights, or one per weight:
  --lam 0.6,0.8 --max-nodes 20000000,12000000
Exact endgame: --endgame (needs --exact-table) finishes from the table. Every generated state with
d <= K gives a complete solution of length g + d; the search stops when such a state reaches the
front of the queue and returns the shortest one seen. States that cannot beat it are pruned.
Off by default, so older benchmark commands reproduce unchanged.
"""
import json
from datetime import datetime
import argparse
import csv
import heapq
import time
from pathlib import Path

import numpy as np

import cube_core as cc

SOLVED_KEY = cc.pack_states(cc.SOLVED)[0].tobytes()


class CostToGo:
    def __init__(self, path, device="auto"):
        import nets
        self.nets = nets
        self.dev = nets.pick_device(device)
        self.model, self.meta = nets.load_model(path, self.dev)

    def __call__(self, S: np.ndarray) -> np.ndarray:
        if len(S) == 0:
            return np.zeros(0)
        J = np.clip(self.nets.predict(self.model, S, self.dev)[:, 0], 0, None)
        J[np.all(S == cc.SOLVED, axis=1)] = 0.0
        return J


class Endgame:
    """Exact distances d <= K from score_exact's table, with a vectorised lookup.
    Keys are 64-bit hashes; every hit is confirmed against the full 27-byte state."""
    MULT = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93], np.uint64)

    def __init__(self, path):
        z = np.load(path)
        packed, counts = z["packed"], z["counts"]
        self.K = int(z["kmax"])                      # table is complete: not in it <=> d >= K + 1
        hsh = self._hash(packed)
        order = np.argsort(hsh)
        self.hash, self.packed = hsh[order], packed[order]
        self.d = np.argmax(counts > 0, axis=1)[order].astype(np.int64)
        if (self.hash[1:] == self.hash[:-1]).any():
            raise RuntimeError("hash collision inside the exact table; change Endgame.MULT")

    @classmethod
    def _hash(cls, packed):
        buf = np.zeros((len(packed), 32), np.uint8)
        buf[:, :27] = packed
        w = buf.view(np.uint64)
        x = np.zeros(len(packed), np.uint64)
        for j in range(4):
            x = (x ^ w[:, j]) * cls.MULT[j]
            x ^= x >> np.uint64(32)
        return x

    def distance(self, packed) -> np.ndarray:
        """Exact d per row, -1 where d > K."""
        hq = self._hash(packed)
        i = np.minimum(np.searchsorted(self.hash, hq), len(self.hash) - 1)
        out = np.full(len(packed), -1, np.int64)
        c = np.nonzero(self.hash[i] == hq)[0]
        c = c[(self.packed[i[c]] == packed[c]).all(axis=1)]
        out[c] = self.d[i[c]]
        return out

    def finish(self, key: bytes) -> list[int]:
        """Optimal move list from a table state to solved (step to a child with d - 1)."""
        s = cc.unpack_states(np.frombuffer(key, np.uint8))[0]
        d = int(self.distance(cc.pack_states(s))[0])
        moves = []
        while d > 0:
            dc = self.distance(cc.pack_states(s[cc.MOVE_PERMS]))
            m = int(np.nonzero(dc == d - 1)[0][0])
            moves.append(m)
            s = s[cc.MOVE_PERMS[m]]
            d -= 1
        return moves


def _path_to(parent, key) -> list[int]:
    moves = []
    while parent[key][0] is not None:
        moves.append(parent[key][1])
        key = parent[key][0]
    moves.reverse()
    return moves


def bwas(start, h, lam=0.6, N=1000, max_nodes=3_000_000, time_limit=60.0, verbose=False, endgame=None):
    """Batch weighted A*. Returns (moves or None, stats). endgame: an Endgame table or None."""
    t0 = time.time()
    start = np.asarray(start, np.uint8)
    sk = cc.pack_states(start)[0].tobytes()
    stats = {"nodes_generated": 1, "nodes_expanded": 0, "iterations": 0, "secs": 0.0, "status": ""}
    if sk == SOLVED_KEY:
        stats["status"] = "already solved"
        return [], stats
    if endgame is not None and endgame.distance(cc.pack_states(start))[0] >= 0:
        moves = endgame.finish(sk)
        stats.update(secs=time.time() - t0, status="solved (table)")
        return moves, stats
    best_len, best_key = np.inf, None                 # shortest complete solution through the table
    in_table = set()
    g = {sk: 0}
    parent = {sk: (None, -1)}
    closed = set()
    tie = 0
    heap = [(float(h(start[None])[0]), tie, sk)]
    while heap:
        if len(g) > max_nodes:
            stats["status"] = "node budget"
            break
        if time.time() - t0 > time_limit:
            stats["status"] = "time limit"
            break
        batch = []
        finish = False
        while heap and len(batch) < N:
            _, _, key = heapq.heappop(heap)
            if key in in_table:                       # nothing left in the queue has a lower f
                finish = True
                break
            if key not in closed:
                closed.add(key)
                batch.append(key)
        if finish or not batch:
            break
        stats["iterations"] += 1
        stats["nodes_expanded"] += len(batch)
        S = cc.unpack_states(np.frombuffer(b"".join(batch), np.uint8).reshape(-1, 27))
        C = S[:, cc.MOVE_PERMS]                                   # (n,18,54)
        CK = cc.pack_states(C.reshape(-1, 54)).reshape(len(batch), 18, 27)
        TD = None if endgame is None else endgame.distance(CK.reshape(-1, 27)).reshape(len(batch), 18).tolist()
        new_keys, new_rows = [], []
        for i, pkey in enumerate(batch):
            lf = parent[pkey][1] // 3 if parent[pkey][1] >= 0 else -1
            gc = g[pkey] + 1
            for m in range(18):
                if m // 3 == lf:
                    continue
                ck = CK[i, m].tobytes()
                if ck in g and g[ck] <= gc:
                    continue
                if TD is not None:
                    d = TD[i][m]
                    if d >= 0:                        # exact finish known: record it, never expand
                        g[ck] = gc
                        parent[ck] = (pkey, m)
                        in_table.add(ck)
                        if gc + d < best_len:
                            best_len, best_key = gc + d, ck
                        tie += 1
                        heapq.heappush(heap, (lam * gc + d, tie, ck))
                        continue
                    if gc + endgame.K + 1 >= best_len:  # d >= K+1 here, so it cannot beat best_len
                        continue
                g[ck] = gc
                parent[ck] = (pkey, m)
                if ck == SOLVED_KEY:
                    moves = _path_to(parent, ck)
                    stats.update(nodes_generated=len(g), secs=time.time() - t0, status="solved")
                    return moves, stats
                new_keys.append(ck)
                new_rows.append(C[i, m])
        if new_rows:
            Jn = h(np.stack(new_rows))
            for ck, j in zip(new_keys, Jn):
                tie += 1
                heapq.heappush(heap, (lam * g[ck] + float(j), tie, ck))
        if verbose:
            cc.status_line(f"    iter {stats['iterations']:5d}  generated {len(g):>10,}  open {len(heap):>10,}")
    if best_key is not None:                          # also when a budget ran out: a solution is in hand
        moves = _path_to(parent, best_key) + endgame.finish(best_key)
        why = f"solved ({stats['status']})" if stats["status"] else "solved"
        stats.update(nodes_generated=len(g), secs=time.time() - t0, status=why)
        return moves, stats
    stats.update(nodes_generated=len(g), secs=time.time() - t0)
    if not stats["status"]:
        stats["status"] = "exhausted"
    return None, stats


def greedy(start, h, max_steps=60):
    """Step to the unvisited child with the lowest J. Fast baseline, often fails on deep states."""
    t0 = time.time()
    s = np.asarray(start, np.uint8)
    moves, seen = [], {cc.pack_states(s)[0].tobytes()}
    for _ in range(max_steps):
        if np.array_equal(s, cc.SOLVED):
            return moves, {"secs": time.time() - t0, "status": "solved", "nodes_generated": 18 * len(moves)}
        C = s[cc.MOVE_PERMS]
        J = h(C)
        for m in np.argsort(J):
            k = cc.pack_states(C[m])[0].tobytes()
            if k not in seen:
                seen.add(k)
                s = C[m]
                moves.append(int(m))
                break
        else:
            break
    ok = np.array_equal(s, cc.SOLVED)
    return (moves if ok else None), {"secs": time.time() - t0, "status": "solved" if ok else "greedy stuck",
                                     "nodes_generated": 18 * len(moves)}


def verify(start, moves) -> bool:
    return moves is not None and np.array_equal(cc.apply_moves(start, moves), cc.SOLVED)


def portfolio(start, h, lams, N, caps, time_limit, exact_d=-1, endgame=None):
    """Run BWAS once per weight in `lams` (in order); keep the shortest verified solution.
    caps: node cap per weight, same length as lams.
    Stops early when a solution's length equals the known exact distance (cannot be beaten)."""
    best, best_lam, per = None, None, []
    nodes, secs = 0, 0.0
    for lam, cap in zip(lams, caps):
        moves, st = bwas(start, h, lam, N, cap, time_limit, endgame=endgame)
        ok = verify(start, moves)
        per.append({"lam": lam, "len": len(moves) if ok else None, "secs": st["secs"], "status": st["status"]})
        nodes += st["nodes_generated"]
        secs += st["secs"]
        if ok and (best is None or len(moves) < len(best)):
            best, best_lam = moves, lam
        if best is not None and exact_d >= 0 and len(best) == exact_d:
            break
    status = "solved" if best is not None else per[-1]["status"]
    return best, {"nodes_generated": nodes, "secs": secs, "status": status, "lam_best": best_lam, "per": per}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/ctg_model.pt")
    ap.add_argument("--moves")
    ap.add_argument("--facelets")
    ap.add_argument("--bench", type=int, default=0, help="number of fresh SYNTH walk states to solve")
    ap.add_argument("--kmin", type=int, default=1)
    ap.add_argument("--kmax", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--lam", default="0.6", help="weight, or comma list for a portfolio, e.g. 0.6,0.8")
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--max-nodes", default="3000000", help="node cap: one value, or one per --lam weight")
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--exact-table")
    ap.add_argument("--endgame", action="store_true", help="finish d<=K states from --exact-table")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="models")
    ap.add_argument("--tag", default="", help="label appended to the benchmark file name")
    a = ap.parse_args()

    try:
        lams = [float(x) for x in a.lam.split(",") if x.strip()]
    except ValueError:
        raise SystemExit(f"--lam must be a number or comma list, got {a.lam!r}")
    if not lams:
        raise SystemExit("--lam is empty")
    try:
        caps = [int(x) for x in a.max_nodes.split(",") if x.strip()]
    except ValueError:
        raise SystemExit(f"--max-nodes must be an integer or comma list, got {a.max_nodes!r}")
    if len(caps) == 1:
        caps *= len(lams)
    if len(caps) != len(lams):
        raise SystemExit(f"--max-nodes has {len(caps)} values but --lam has {len(lams)}: give one, or one per weight")
    if a.endgame and not a.exact_table:
        raise SystemExit("--endgame needs --exact-table results\\score_table_face_k5.npz")
    if a.endgame and a.greedy:
        raise SystemExit("--endgame applies to the search, not to --greedy")
    eg = Endgame(a.exact_table) if a.endgame else None
    h = CostToGo(a.model, a.device)
    lam_txt = ",".join(f"{x:g}" for x in lams)
    print(f"[solve] model {a.model}  ({h.meta.get('iters_done', '?')} DAVI iters)  device {h.dev}  "
          f"{'greedy' if a.greedy else f'BWAS lam={lam_txt} N={a.N}' + (' (portfolio: keep shortest)' if len(lams) > 1 else '')}")

    if not a.greedy:
        print("  node cap: " + ", ".join(f"lam {x:g}: {c:,}" for x, c in zip(lams, caps))
              + (f"   exact endgame: d <= {eg.K} ({len(eg.d):,} states)" if eg else "   exact endgame: off"))

    def run(s, exact_d=-1):
        if a.greedy:
            moves, st = greedy(s, h)
            st.update(lam_best="", per=[])
            return moves, st
        return portfolio(s, h, lams, a.N, caps, a.time_limit, exact_d, eg)

    if a.moves or a.facelets:
        s = (cc.apply_moves(cc.SOLVED, cc.parse_moves(a.moves)) if a.moves else cc.from_facelet_string(a.facelets))
        ok, why = cc.is_legal(s)
        if not ok:
            raise SystemExit(f"illegal state: {why}")
        print(f"  J(start) = {h(s[None])[0]:.2f}")
        moves, st = run(s)
        for p_ in st["per"]:
            print(f"    lam {p_['lam']:g}: " + (f"len {p_['len']}" if p_["len"] is not None else p_["status"])
                  + f"  {p_['secs']:.2f}s")
        if moves is None:
            print(f"  FAILED ({st['status']}) after {st['nodes_generated']:,} nodes, {st['secs']:.1f}s")
            raise SystemExit(1)
        print(f"  solution ({len(moves)}, lam {st['lam_best']}): {cc.format_moves(moves)}")
        print(f"  verified: {verify(s, moves)}   nodes {st['nodes_generated']:,}   {st['secs']:.2f}s")
        return

    if not a.bench:
        raise SystemExit("give --moves, --facelets or --bench N")
    es = None
    if a.exact_table:
        from score_exact import ExactScore
        es = ExactScore(a.exact_table)
    rng = np.random.default_rng(a.seed)
    S, depth, M = cc.random_walk_states(a.bench, a.kmin, a.kmax, rng)
    print(f"  benchmark: {a.bench} SYNTH walk states, depth U{{{a.kmin}..{a.kmax}}}, seed {a.seed}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "".join(ch for ch in a.tag if ch.isalnum() or ch in "-_")
    stem = f"solve_bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}" + (f"_{tag}" if tag else "") \
        + ("_greedy" if a.greedy else "")
    path = out / f"{stem}.csv"
    meta = {"created": datetime.now().isoformat(timespec="seconds"), "model": a.model,
            "model_iters": h.meta.get("iters_done"), "mode": "greedy" if a.greedy else "BWAS",
            "lam": lams, "portfolio": len(lams) > 1, "N": a.N, "max_nodes": caps, "endgame_K": eg.K if eg else None, "time_limit": a.time_limit,
            "bench": a.bench, "kmin": a.kmin, "kmax": a.kmax, "seed": a.seed,
            "states": "SYNTH random walks from solved (cube_core.random_walk_states, prune=face)"}
    with open(out / f"{stem}_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    lam_cols = [] if a.greedy else [c for x in lams for c in (f"len_lam{x:g}", f"secs_lam{x:g}")]
    fields = ["i", "walk_depth", "reduced_len", "exact_d", "solved", "sol_len", "lam_best", *lam_cols,
              "nodes", "secs", "status", "facelets", "scramble", "solution"]
    fh = open(path, "w", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    rows = []
    t0 = time.time()
    for i in range(a.bench):
        red = len(cc.reduce_moves(M[i, :depth[i]]))
        d_ex = int(es.distance(cc.pack_states(S[i]))[0]) if es else -1
        moves, st = run(S[i], d_ex)
        ok = verify(S[i], moves)
        row = {"i": i, "walk_depth": int(depth[i]), "reduced_len": red, "exact_d": d_ex if d_ex >= 0 else "",
               "solved": int(ok), "sol_len": len(moves) if ok else "",
               "lam_best": "" if st["lam_best"] in (None, "") else f"{st['lam_best']:g}",
               "nodes": st["nodes_generated"],
               "secs": round(st["secs"], 3), "status": st["status"],
               "facelets": cc.facelet_string(S[i]), "scramble": cc.format_moves(M[i, :depth[i]]),
               "solution": cc.format_moves(moves) if ok else ""}
        ran = set()
        for p_ in st["per"]:
            row[f"len_lam{p_['lam']:g}"] = "" if p_["len"] is None else p_["len"]
            row[f"secs_lam{p_['lam']:g}"] = round(p_["secs"], 3)
            ran.add(p_["lam"])
        if not a.greedy:
            for x in lams:
                if x not in ran:                       # skipped: earlier weight already hit exact d
                    row[f"len_lam{x:g}"] = "skip"
                    row[f"secs_lam{x:g}"] = ""
        rows.append(row)
        w.writerow(row)
        fh.flush()                      # rows survive Ctrl-C
        n_ok = sum(r["solved"] for r in rows)
        cc.status_line(f"  [{i + 1:4d}/{a.bench}] solved {n_ok}/{i + 1}  last k={depth[i]:2d} "
                       f"{'len ' + str(len(moves)) if ok else st['status']}  {st['secs']:.2f}s  "
                       f"elapsed {time.time() - t0:.0f}s", end=i + 1 == a.bench)
    fh.close()
    ok_rows = [r for r in rows if r["solved"]]
    print(f"\n  solved {len(ok_rows)}/{len(rows)} ({100 * len(ok_rows) / len(rows):.1f}%)")
    if ok_rows:
        print(f"  mean solution length {np.mean([r['sol_len'] for r in ok_rows]):.2f}   "
              f"mean reduced scramble length {np.mean([r['reduced_len'] for r in ok_rows]):.2f}   "
              f"mean secs {np.mean([r['secs'] for r in ok_rows]):.2f}")
        ex = [r for r in ok_rows if r["exact_d"] != ""]
        if ex:
            opt = np.mean([r["sol_len"] == r["exact_d"] for r in ex])
            print(f"  on {len(ex)} states with exact d known: optimal {100 * opt:.1f}%")
    if not a.greedy and len(lams) > 1 and ok_rows:
        first = f"len_lam{lams[0]:g}"
        improved = [r for r in ok_rows if r.get(first, "") != "" and r["sol_len"] < r[first]]
        rescued = [r for r in ok_rows if r.get(first, "") == ""]
        print(f"  portfolio: shorter than lam {lams[0]:g} alone on {len(improved)} states "
              f"(total {sum(r[first] - r['sol_len'] for r in improved)} moves saved); "
              f"solved only by a later weight: {len(rescued)}")
        for x in lams:
            col = f"len_lam{x:g}"
            n_ok = sum(1 for r in rows if r.get(col, "") not in ("", "skip"))
            n_run = sum(1 for r in rows if r.get(col, "skip") != "skip")
            print(f"    lam {x:g}: solved {n_ok}/{n_run} attempted, best on "
                  f"{sum(1 for r in ok_rows if r['lam_best'] == f'{x:g}')}")
    print(f"  per-state rows -> {path}")


if __name__ == "__main__":
    main()
