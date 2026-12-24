"""
entropy_walk.py -- entropy curve H(S_k) of the state after k random moves from solved.

Two regimes (see A_cube_spec.md, section 4):

  EXACT  (k <= --exact-kmax, default 5)
         Dynamic programme over the full distribution P_k(s). Exact Shannon H, Renyi-2 H2,
         support size, return probability P_k(solved), and the degeneracy term
         H(path | S_k) = H(path) - H(S_k)   (bits lost to different paths -> same state).
         Memory grows ~x13 per step: k=6 needs a few GB, k=7 is not practical.

  MONTE CARLO  (k <= --mc-kmax, default 30)
         N independent walks. Plug-in Shannon is reported but is CAPPED at log2 N and is
         useless once samples stop colliding. The collision estimator of
         sum_s P_k(s)^2 = (#equal pairs)/C(N,2) gives H2 out to ~log2 C(N,2) bits; with zero
         collisions it reports a rule-of-three LOWER BOUND. Since H2 <= H <= min(H_path, log2|G|)
         every k gets a bracket on the Shannon entropy.

The walk is the one make_dataset.py uses: uniform over 18 HTM moves, with --prune face
(default) forbidding a repeat of the face just turned (18 then 15 choices per step).
Every path of length k is then equally likely, so H(path_k) = log2(#paths) exactly.

Output: entropy_curve_<prune>.csv  (one row per (k, method)).

  python entropy_walk.py                       # exact k<=5, MC k<=30 with N=1e6
  python entropy_walk.py --mc-n 4000000 --mc-kmax 40 --out results
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

import cube_core as cc

SOLVED_PACKED = cc.pack_states(cc.SOLVED)[0]


class Progress:
    """Minimal progress line (no dependencies)."""

    def __init__(self, total, label):
        self.total, self.label, self.t0, self.n = total, label, time.time(), 0

    def step(self, k=1, note=""):
        self.n += k
        frac = self.n / max(self.total, 1)
        bar = "#" * int(30 * frac)
        el = time.time() - self.t0
        eta = el / frac - el if frac > 0 else 0
        cc.status_line(f"  {self.label} [{bar:<30}] {self.n}/{self.total}  {el:6.1f}s  eta {eta:6.1f}s  {note}",
                       end=self.n >= self.total)


def _unique_rows(a: np.ndarray, w: np.ndarray):
    """Dedupe byte rows, summing weights."""
    a = np.ascontiguousarray(a)
    v = a.view(np.dtype((np.void, a.shape[1]))).ravel()
    u, inv = np.unique(v, return_inverse=True)
    return u.view(np.uint8).reshape(-1, a.shape[1]), np.bincount(inv.ravel(), weights=w)


def _stats_from_weights(w: np.ndarray):
    p = w / w.sum()
    H = float(-(p * np.log2(p)).sum())
    H2 = float(-np.log2((p * p).sum()))
    return H, H2


def exact_distributions(kmax: int, prune: str, verbose: bool = True):
    """Yield (k, packed_states (M,27) uint8, path_counts (M,) float64) for k = 0..kmax.
    path_counts[i] = N_k(s_i), the number of length-k walks (under `prune`) ending at s_i.
    Keys during the DP = packed state (27 B) + last face (1 B; 255 if unused)."""
    use_last = prune == "face"
    keys = np.concatenate([SOLVED_PACKED, [255]]).astype(np.uint8)[None]
    w = np.array([1.0])
    for k in range(kmax + 1):
        if k > 0:
            states = cc.unpack_states(keys[:, :27])
            last = keys[:, 27]
            chunks_k, chunks_w = [], []
            pr = Progress(18, f"exact k={k}") if verbose else None
            for m in range(18):
                f = int(cc.MOVE_FACE[m])
                mask = (last != f) if use_last else np.ones(len(last), bool)
                if mask.any():
                    ns = states[mask][:, cc.MOVE_PERMS[m]]
                    tag = np.full((ns.shape[0], 1), f if use_last else 255, np.uint8)
                    ck, cw = _unique_rows(np.concatenate([cc.pack_states(ns), tag], 1), w[mask])
                    chunks_k.append(ck)
                    chunks_w.append(cw)
                if pr:
                    pr.step(note=f"rows so far {sum(len(c) for c in chunks_k):,}")
            keys, w = _unique_rows(np.concatenate(chunks_k), np.concatenate(chunks_w))
            del states, chunks_k, chunks_w
        sk, sw = _unique_rows(keys[:, :27], w)  # marginalise over last face
        yield k, sk, sw


def exact_curve(kmax: int, prune: str):
    rows = []
    for k, sk, sw in exact_distributions(kmax, prune):
        n_paths = float(sw.sum())
        H, H2 = _stats_from_weights(sw)
        solved = np.all(sk == SOLVED_PACKED, axis=1)
        H_path = math.log2(n_paths)
        rows.append({
            "k": k, "method": "exact", "n_samples": "",
            "H_path_bits": H_path,
            "H_upper_bits": min(H_path, cc.LOG2_GROUP),
            "H_shannon_bits": H, "H_shannon_note": "exact",
            "H2_bits": H2, "H2_is_lower_bound": 0,
            "H_path_given_state_bits": H_path - H,
            "support_or_distinct": len(sk),
            "P_solved": float(sw[solved].sum() / n_paths) if solved.any() else 0.0,
        })
        print(f"  [exact] k={k:2d}  support={len(sk):>10,}  H={H:7.3f}  H2={H2:7.3f}  "
              f"H_path={H_path:7.3f}  lost={H_path - H:6.3f} bits")
    return rows


def _n_paths(k, prune):
    if k == 0:
        return 1.0
    return 18.0 * (15.0 ** (k - 1)) if prune == "face" else 18.0 ** k


def mc_curve(kmax: int, n: int, prune: str, seed: int):
    rng = np.random.default_rng(seed)
    S = np.tile(cc.SOLVED, (n, 1))
    last = np.full(n, -1, dtype=np.int64)
    pairs_total = n * (n - 1) / 2
    rows = []
    pr = Progress(kmax, f"MC N={n:,}")
    for k in range(1, kmax + 1):
        if prune == "face":
            f = rng.integers(0, 5, n)
            f = np.where(last < 0, rng.integers(0, 6, n), f + (f >= last))
        else:
            f = rng.integers(0, 6, n)
        m = 3 * f + rng.integers(0, 3, n)
        for mv in range(18):
            idx = np.nonzero(m == mv)[0]
            if idx.size:
                S[idx] = S[idx][:, cc.MOVE_PERMS[mv]]
        last = f
        P = cc.pack_states(S)
        v = np.ascontiguousarray(P).view(np.dtype((np.void, 27))).ravel()
        _, counts = np.unique(v, return_counts=True)
        c = counts.astype(np.float64)
        H_plug = float(math.log2(n) - (c * np.log2(c)).sum() / n)
        pairs = float((c * (c - 1) / 2).sum())
        if pairs > 0:
            H2, lb = -math.log2(pairs / pairs_total), 0
        else:
            H2, lb = math.log2(pairs_total / 3.0), 1  # rule of three, ~95%
        H_path = math.log2(_n_paths(k, prune))
        rows.append({
            "k": k, "method": "montecarlo", "n_samples": n,
            "H_path_bits": H_path,
            "H_upper_bits": min(H_path, cc.LOG2_GROUP),
            "H_shannon_bits": H_plug, "H_shannon_note": f"plug-in, capped at log2 N = {math.log2(n):.2f}",
            "H2_bits": H2, "H2_is_lower_bound": lb,
            "H_path_given_state_bits": "",
            "support_or_distinct": len(counts),
            "P_solved": float(np.all(P == SOLVED_PACKED, axis=1).mean()),
        })
        pr.step(note=f"distinct {len(counts):,} H2{'>=' if lb else '='}{H2:.1f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prune", choices=["face", "none"], default="face")
    ap.add_argument("--exact-kmax", type=int, default=5)
    ap.add_argument("--mc-kmax", type=int, default=30)
    ap.add_argument("--mc-n", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    if a.exact_kmax >= 7:
        print("  WARNING: exact k>=7 needs tens of GB; consider --exact-kmax 6")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[entropy_walk] prune={a.prune}  log2|G| = {cc.LOG2_GROUP:.4f} bits")
    t0 = time.time()
    rows = exact_curve(a.exact_kmax, a.prune)
    rows += mc_curve(a.mc_kmax, a.mc_n, a.prune, a.seed)
    path = out / f"entropy_curve_{a.prune}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[entropy_walk] wrote {path}  ({len(rows)} rows, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
