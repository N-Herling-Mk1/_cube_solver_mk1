"""
score_exact.py -- exact depth likelihood L(k|s) for shallow states (spec section 9.1). numpy only.

Build once (stores N_k(s) for every state reachable in k <= K moves):
  python score_exact.py build --kmax 5 --out results        -> results/score_table_face_k5.npz

Query:
  python score_exact.py query --table results/score_table_face_k5.npz --moves "R U R' F2"
  python score_exact.py query --table ... --facelets UUUUUUUUURRR...

For a state in the table:
  L(k|s)   = N_k(s) / N_paths(k)          depth likelihood
  I_k(s)   = -log2 L(k|s)                 surprisal
  P(k|s,k<=K)                             posterior conditioned on k <= K (uniform prior)
  d(s)     = min{k : N_k(s) > 0}          EXACT optimal HTM distance (valid for d <= K)
A state not in the table is more than K moves from solved.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

import cube_core as cc
from entropy_walk import exact_distributions


def build_table(kmax: int, prune: str):
    keys, kidx, wts = [], [], []
    for k, sk, sw in exact_distributions(kmax, prune):
        keys.append(sk)
        kidx.append(np.full(len(sk), k, np.int64))
        wts.append(sw)
    keys = np.concatenate(keys)
    kidx = np.concatenate(kidx)
    wts = np.concatenate(wts)
    v = np.ascontiguousarray(keys).view(np.dtype((np.void, 27))).ravel()
    u, inv = np.unique(v, return_inverse=True)
    counts = np.zeros((len(u), kmax + 1), np.float64)
    np.add.at(counts, (inv.ravel(), kidx), wts)
    packed = u.view(np.uint8).reshape(-1, 27)
    n_paths = np.array([1.0] + [(18.0 * 15.0 ** (k - 1) if prune == "face" else 18.0 ** k)
                                for k in range(1, kmax + 1)])
    return packed, counts, n_paths


class ExactScore:
    def __init__(self, path):
        z = np.load(path)
        self.packed = z["packed"]
        self.counts = z["counts"]
        self.n_paths = z["n_paths"]
        self.kmax = int(z["kmax"])
        self.prune = str(z["prune"])
        t0 = time.time()
        self.index = {self.packed[i].tobytes(): i for i in range(len(self.packed))}
        self.load_secs = time.time() - t0

    def lookup(self, state):
        """N_k(s) for k = 0..K, or None if s is farther than K moves."""
        i = self.index.get(cc.pack_states(state)[0].tobytes())
        return None if i is None else self.counts[i]

    def score(self, state, kmin: int = 0) -> dict | None:
        N = self.lookup(state)
        if N is None:
            return None
        L = N / self.n_paths
        ks = np.arange(self.kmax + 1)
        prior = (ks >= kmin).astype(float)
        post = L * prior
        post = post / post.sum() if post.sum() > 0 else post
        nz = np.nonzero(N)[0]
        return {
            "d_exact": int(nz[0]),
            "N": N, "L": L,
            "I_bits": np.where(L > 0, 0.0 - np.log2(np.where(L > 0, L, 1)), np.inf),
            "posterior_le_K": post,
            "k_hat_le_K": float((ks * post).sum()),
            "H_post_bits": max(0.0, float(-(post[post > 0] * np.log2(post[post > 0])).sum())),
        }

    def distance(self, packed_rows: np.ndarray) -> np.ndarray:
        """Exact d(s) for many packed states; -1 where s is not in the table (d > K)."""
        out = np.full(len(packed_rows), -1, np.int64)
        first = np.argmax(self.counts > 0, axis=1)
        for j, row in enumerate(packed_rows):
            i = self.index.get(row.tobytes())
            if i is not None:
                out[j] = first[i]
        return out


def format_score(sc: dict | None, kmax: int) -> str:
    if sc is None:
        return f"  not in exact table: distance > {kmax} (use the depth model / cost-to-go)"
    lines = [f"  exact distance d(s) = {sc['d_exact']}   E[k | s, k<={kmax}] = {sc['k_hat_le_K']:.3f}"
             f"   H(K | s, k<={kmax}) = {sc['H_post_bits']:.3f} bits"]
    lines.append("   k   N_k(s)          L(k|s)        I_k(s) bits   P(k|s,k<=K)")
    for k in range(kmax + 1):
        if sc["N"][k] > 0:
            lines.append(f"  {k:2d}   {sc['N'][k]:<14,.0f}  {sc['L'][k]:<12.4e}  {sc['I_bits'][k]:<12.3f}  "
                         f"{sc['posterior_le_K'][k]:.4f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--kmax", type=int, default=5)
    b.add_argument("--prune", choices=["face", "none"], default="face")
    b.add_argument("--out", default="results")
    q = sub.add_parser("query")
    q.add_argument("--table", default="results/score_table_face_k5.npz")
    q.add_argument("--moves")
    q.add_argument("--facelets")
    a = ap.parse_args()

    if a.cmd == "build":
        if a.kmax >= 7:
            raise SystemExit("kmax >= 7 is not practical (tens of GB)")
        t0 = time.time()
        print(f"[score_exact] building N_k(s) table, k <= {a.kmax}, prune={a.prune}")
        packed, counts, n_paths = build_table(a.kmax, a.prune)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"score_table_{a.prune}_k{a.kmax}.npz"
        np.savez_compressed(path, packed=packed, counts=counts, n_paths=n_paths,
                            kmax=a.kmax, prune=a.prune,
                            DATA_ORIGIN="EXACT: path counts by dynamic programme over all walks (not sampled)")
        d = np.argmax(counts > 0, axis=1)
        print(f"[score_exact] {len(packed):,} states  ->  {path}  ({time.time() - t0:.1f}s)")
        print("  states by exact distance: " + "  ".join(f"d={k}:{(d == k).sum():,}" for k in range(a.kmax + 1)))
    else:
        if not (a.moves or a.facelets):
            raise SystemExit("give --moves or --facelets")
        s = (cc.apply_moves(cc.SOLVED, cc.parse_moves(a.moves)) if a.moves
             else cc.from_facelet_string(a.facelets))
        ok, why = cc.is_legal(s)
        if not ok:
            raise SystemExit(f"illegal state: {why}")
        es = ExactScore(a.table)
        print(f"[score_exact] table k<={es.kmax} ({len(es.packed):,} states, indexed in {es.load_secs:.1f}s)")
        print(format_score(es.score(s), es.kmax))


if __name__ == "__main__":
    main()
