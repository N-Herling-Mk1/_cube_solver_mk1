"""
optimal.py -- proven shortest distance d(s) for any cube, on all CPU cores.

Method (Kociemba, Reid 1997, Korf 1997; see CREDITS.md). Code is our own.
  Sub-goal: "all twists and flips solved, and the 4 middle-slice edges back in the middle slice". It has
  2187 x 2048 x 495 = 2.2 billion patterns; a table stores the exact number of moves to reach the sub-goal from each.
  That number can never exceed d(s). It is read for all three axes and the largest is used. If all three are equal
  and not zero, one more move is needed (the last move of any solution stays inside at least two of the sub-goals).
  Iterative deepening then rules out every solution of length lo, lo+1, ... until one exists. Ruling out is the proof.

The table takes 2.2 GB of RAM and disk (data/phase1_htm_u8.npy) and is built once, in a few minutes.
Needs numba:  C:\\venvs\\cube\\Scripts\\python.exe -m pip install numba

  python optimal.py --moves "R U F2 D' L B2 U R' D2 F L2"
  python optimal.py --facelets DDDLUFLLD...
  python optimal.py --check
"""
import argparse
import itertools
import os
import time
from math import comb
from pathlib import Path

import numba as nb
import numpy as np

import cube_core as cc

HERE = Path(__file__).resolve().parent
TABLE = HERE / "data" / "phase1_htm_u8.npy"
NT, NF, NS = 2187, 2048, 495
P3, P2 = 3 ** np.arange(7), 2 ** np.arange(11)


# ---------------------------------------------------------------- coordinates of one state, seen along one axis
def _slice_index(ep):
    return sum(comb(p, j + 1) for j, p in enumerate(p for p in range(12) if ep[p] >= 8))


def coords(state):
    """(twist, flip * 495 + slice) for the U-D axis."""
    _, co, ep, eo = (np.asarray(x) for x in cc.cubie_coords(state))
    return int(co[:7] @ P3), int(eo[:11] @ P2) * NS + _slice_index(ep)


def _rotations():
    """Three ways to look at the cube: turned by 0, 120, 240 degrees about the URF corner.
    Returns per view: sticker permutation, colour map, and the name each move has in that view."""
    turn = lambda v: (v[2], v[0], v[1])
    one = np.array([cc._GEO_INDEX[(turn(p), turn(n))] for p, n in cc.GEO])
    out, perm = [], np.arange(54)
    for _ in range(3):
        inv = np.argsort(perm)
        cmap = np.zeros(6, np.uint8)
        cmap[cc.SOLVED[perm][cc.CENTERS]] = np.arange(6)
        moves = [next(k for k in range(18) if np.array_equal(cc.MOVE_PERMS[k], inv[cc.MOVE_PERMS[m]][perm])) for m in range(18)]
        out.append((perm, cmap, np.array(moves, np.int64)))
        perm = perm[one]
    return out


def view(state, rot):
    return rot[1][np.asarray(state)[rot[0]]]


def _move_tables():
    tw, fl, sl = (np.zeros((n, 18), np.int32) for n in (NT, NF, NS))
    for m in range(18):
        _, mco, mep, meo = (np.asarray(x) for x in cc.cubie_coords(cc.apply_moves(cc.SOLVED, [m])))
        mcp = np.asarray(cc.cubie_coords(cc.apply_moves(cc.SOLVED, [m]))[0])
        for t in range(NT):
            co = (t // P3) % 3
            co = np.append(co, -co.sum() % 3)
            tw[t, m] = ((co[mcp] + mco) % 3)[:7] @ P3
        for f in range(NF):
            eo = (f // P2) % 2
            eo = np.append(eo, eo.sum() % 2)
            fl[f, m] = ((eo[mep] + meo) % 2)[:11] @ P2
        for c in itertools.combinations(range(12), 4):
            ep = np.zeros(12, int)
            ep[list(c)] = 8
            sl[_slice_index(ep), m] = _slice_index(ep[mep])
    return tw, fl, sl


# ---------------------------------------------------------------- the 2.2-billion-entry table
@nb.njit(nogil=True, cache=True)
def _row(T, tw, fs, L, backward, f):
    base, c = f * NT, 0
    for m in range(18):
        nbase = np.int64(fs[f, m]) * NT
        if backward:
            for t in range(NT):
                if T[base + t] == 255 and T[nbase + tw[t, m]] == L:
                    T[base + t] = L + 1
                    c += 1
        else:
            for t in range(NT):
                if T[base + t] == L and T[nbase + tw[t, m]] == 255:
                    T[nbase + tw[t, m]] = L + 1
                    c += 1
    return c


@nb.njit(parallel=True, cache=True)
def _level(T, tw, fs, L, backward):
    """One breadth-first level. Forward: spread from entries == L. Backward: pull into unset entries.
    Threads may set the same entry twice, but only ever to the same value."""
    new = 0
    for f in nb.prange(fs.shape[0]):
        new += _row(T, tw, fs, L, backward, f)
    return new


def build_table(tw, fs, path=TABLE):
    print("[optimal] building the 2.2 GB distance table (once) ...", flush=True)
    t0 = time.time()
    T = np.full(NT * NF * NS, 255, np.uint8)
    T[coords(cc.SOLVED)[1] * NT + coords(cc.SOLVED)[0]] = 0
    for L in range(12):
        n = _level(T, tw, fs, L, L >= 8)
        cc.status_line(f"  distance {L + 1:2d} of 12 done   {time.time() - t0:.0f}s")
        if n == 0:
            break
    print()
    if (T == 255).any():
        raise RuntimeError("table incomplete")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, T)
    os.replace(tmp, path)
    print(f"[optimal] table saved to {path}  ({time.time() - t0:.0f}s)")
    return T


# ---------------------------------------------------------------- search
@nb.njit(nogil=True, cache=True)
def _dfs(T, tw, fs, vm, perms, start, pre, npre, depth, found, out, count):
    """All move sequences of exactly `depth` moves that begin with pre[:npre]. Returns (nodes, paths, routes).
    count=False stops at the first solution. count=True visits all of them; two opposite faces in a row are
    searched in one order only, so each such pair counts twice in `paths` (U D and D U pass through different states) and once in `routes`."""
    X = np.zeros((depth + 1, 6), np.int64)                       # per ply: (twist, flipslice) for the three views
    X[0] = start
    mv = np.full(depth + 1, -1, np.int64)
    nodes = 0
    total = 0
    routes = 0
    ply = 0
    while ply >= 0:
        if ply < npre:                                           # fixed prefix: try only its move
            if mv[ply] >= 0:
                mv[ply] = -1
                ply -= 1
                continue
            m = pre[ply]
        else:
            m = mv[ply] + 1
            if ply > 0:                                          # not the same face twice; opposite faces in one order
                pf = mv[ply - 1] // 3
                while m < 18 and (m // 3 == pf or m // 3 + 3 == pf):
                    m += 1
            if m >= 18:
                mv[ply] = -1
                ply -= 1
                continue
        mv[ply] = m
        nodes += 1
        rem = depth - ply - 1
        h0 = 0
        same = True
        ok = True
        for a in range(3):
            k = vm[a, m]
            t = tw[X[ply, 2 * a], k]
            f = fs[X[ply, 2 * a + 1], k]
            h = T[np.int64(f) * NT + t]
            if h > rem:
                ok = False
                break
            X[ply + 1, 2 * a] = t
            X[ply + 1, 2 * a + 1] = f
            if a == 0:
                h0 = h
            elif h != h0:
                same = False
        if not ok or (same and h0 > 0 and h0 >= rem):
            continue
        if rem == 0:                                             # sub-goal reached on all axes: is it really solved?
            good = True
            for i in range(54):
                j = i
                for p in range(depth - 1, -1, -1):
                    j = perms[mv[p], j]
                if out[1, j] != i // 9:
                    good = False
                    break
            if good:
                if count:
                    w = 1
                    for p in range(depth - 1):
                        if mv[p] // 3 + 3 == mv[p + 1] // 3:
                            w *= 2
                    total += w
                    routes += 1
                    continue
                if found[0] == 0:
                    found[0] = 1
                    out[0, :depth] = mv[:depth]
                return nodes, 1, 1
            continue
        if found[0] == 2 or (not count and found[0]):               # 2 = cancelled
            return nodes, total, routes
        ply += 1
        mv[ply] = -1
    return nodes, total, routes


@nb.njit(parallel=True, nogil=True, cache=True)
def _search(T, tw, fs, vm, perms, start, prefixes, depth, found, out, count):
    nodes = 0
    total = 0
    routes = 0
    for i in nb.prange(prefixes.shape[0]):
        if found[0] == 0 or (count and found[0] != 2):
            a, b, c = _dfs(T, tw, fs, vm, perms, start, prefixes[i], prefixes.shape[1], depth, found, out, count)
            nodes += a
            total += b
            routes += c
    return nodes, total, routes


def _prefixes(n):
    seqs = [()]
    for _ in range(n):
        seqs = [s + (m,) for s in seqs for m in range(18) if not (s and (m // 3 == s[-1] // 3 or m // 3 + 3 == s[-1] // 3))]
    p = np.array(seqs, np.int64).reshape(len(seqs), n)
    return p[np.random.default_rng(0).permutation(len(p))]       # mixed order balances the threads


class Cancelled(Exception):
    pass


class Optimal:
    def __init__(self, table=TABLE, threads=0):
        if threads:
            nb.set_num_threads(threads)
        tw, fl, sl = _move_tables()
        self.tw = tw
        self.fs = (fl[:, None, :].astype(np.int64) * NS + sl[None, :, :]).reshape(NF * NS, 18).astype(np.int32)
        self.rots = _rotations()
        self.vm = np.array([r[2] for r in self.rots])
        self.T = np.load(table) if Path(table).exists() else build_table(self.tw, self.fs, Path(table))
        self.pre = {n: _prefixes(n) for n in (1, 2, 3, 4)}
        self.perms = cc.MOVE_PERMS.astype(np.int64)
        self.nodes = 0
        self._flag, self._cancel = None, False

    def cancel(self):
        """Stop the running solve or count from another thread; it raises Cancelled."""
        self._cancel = True
        if self._flag is not None:
            self._flag[0] = 2

    def lower_bound(self, state):
        h = [int(self.T[f * NT + t]) for t, f in (coords(view(state, r)) for r in self.rots)]
        return h[0] + 1 if h[0] == h[1] == h[2] != 0 else max(h)

    def _start(self, state):
        return np.array([v for r in self.rots for v in coords(view(state, r))], np.int64)

    def _run(self, start, depth, found, out, count):
        n = 1 if depth < 6 else 3 if depth < 15 else 4
        self._flag = found
        if self._cancel:
            raise Cancelled
        r = _search(self.T, self.tw, self.fs, self.vm, self.perms, start, self.pre[n], depth, found, out, count)
        if self._cancel:
            raise Cancelled
        return r

    def count_shortest(self, state, d):
        """(paths, routes) of length d, d = the exact distance. paths: different sequences of states.
        routes: the same, but turning two opposite faces in either order counts as one."""
        state = np.asarray(state, np.uint8)
        if d == 0:
            return 1, 1
        out = np.zeros((2, 54), np.int64)
        out[1] = state
        _, n, routes = self._run(self._start(state), d, np.zeros(1, np.int64), out, True)
        if n < 1:
            raise RuntimeError(f"no solution of length {d}: that is not this state's distance")
        return int(n), int(routes)

    def solve(self, state, lo=0, hi=20, note=None):
        """Shortest distance. lo: a proven lower bound. hi: a proven upper bound (some solution of length hi exists).
        Returns (d, moves); moves is None when d == hi, because everything shorter was ruled out."""
        state = np.asarray(state, np.uint8)
        if np.array_equal(state, cc.SOLVED):
            return 0, []
        start = self._start(state)
        self.nodes = 0
        for depth in range(max(1, lo, self.lower_bound(state)), hi):
            found, out = np.zeros(1, np.int64), np.zeros((2, 54), np.int64)
            out[1] = state
            self.nodes += self._run(start, depth, found, out, False)[0]
            if found[0]:
                moves = out[0, :depth].tolist()
                if not np.array_equal(cc.apply_moves(state, moves), cc.SOLVED):
                    raise RuntimeError("optimal.py returned a wrong solution")
                return depth, moves
            if note:
                note(depth)
        return hi, None


def check(op):
    """Compare with independent results. Prints one line per check; stops at the first failure."""
    from state_entropy import ExactDistance
    ex, rng = ExactDistance(HERE / "results" / "score_table_face_k5.npz"), np.random.default_rng(3)
    say = lambda t: print("  PASS  " + t, flush=True)
    n = 0
    for i in range(150):                                         # distance, against meet-in-the-middle
        s = cc.apply_moves(cc.SOLVED, cc.random_moves(1 + i % 11, rng))
        lo, hi = ex.bounds(s)
        if hi is not None:
            assert op.lower_bound(s) <= lo and op.solve(s, 0, 21)[0] == lo
            n += 1
    say(f"{n} distances up to 10 agree with the exact table")
    z = np.load(HERE / "results" / "score_table_face_k5.npz")
    for i in rng.choice(len(z["packed"]), 200, replace=False):   # path counts, against the table's N_d(s)
        d = int(np.argmax(z["counts"][i] > 0))
        assert op.count_shortest(cc.unpack_states(z["packed"][i])[0], d)[0] == int(z["counts"][i][d])
    say("200 path counts up to 5 moves agree with the exact table")
    for k in (8, 10, 12, 13):                                    # deeper: count(s) = sum of count over neighbours one step closer
        s = cc.apply_moves(cc.SOLVED, cc.random_moves(k, rng))
        d = op.solve(s, 0, 21)[0]
        near = [cc.apply_moves(s, [m]) for m in range(18)]
        dn = [op.solve(t, d - 1, d + 1)[0] for t in near]
        assert op.count_shortest(s, d)[0] == sum(op.count_shortest(t, d - 1)[0] for t, e in zip(near, dn) if e == d - 1)
    say("path counts of deeper states equal the sum over their closer neighbours")
    for k in (12, 13, 14, 15, 15, 16):                           # a cube and its inverse are equally far from solved
        mv = cc.random_moves(k, rng)
        a, b = (op.solve(cc.apply_moves(cc.SOLVED, x), 0, 21)[0] for x in (mv, cc.invert_moves(mv)))
        assert a == b <= k
    say("6 deep scrambles have the same distance as their inverses")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--moves")
    ap.add_argument("--facelets")
    ap.add_argument("--check", action="store_true", help="test against independent results")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if sum(map(bool, (a.moves, a.facelets, a.check))) != 1:
        raise SystemExit("give one of --moves, --facelets, --check")
    if a.check:
        check(Optimal(threads=a.threads))
        return
    s = cc.apply_moves(cc.SOLVED, cc.parse_moves(a.moves)) if a.moves else cc.from_facelet_string(a.facelets)
    ok, why = cc.is_legal(s)
    if not ok:
        raise SystemExit(f"not a real cube: {why}")
    op = Optimal(threads=a.threads)
    print(f"[optimal] {nb.get_num_threads()} threads   proven lower bound before searching: {op.lower_bound(s)}")
    t0 = time.time()
    d, mv = op.solve(s, 0, 21, lambda n: print(f"  no solution with {n} moves   {time.time() - t0:.1f}s   {op.nodes / 1e6:,.0f}M nodes", flush=True))
    print(f"  shortest: {d} moves   {cc.format_moves(mv)}   ({time.time() - t0:.1f}s)")
    from state_entropy import S_BITS, percent_solved
    print(f"  entropy S = {S_BITS[d]:.2f} bits   {percent_solved(S_BITS[d]):.1f}% solved")
    if d <= 17:
        n, r = op.count_shortest(s, d)
        print(f"  shortest solutions: {r:,} different   S_path = {np.log2(r):.2f} bits   ({n:,} if U D and D U count separately)")


if __name__ == "__main__":
    main()
