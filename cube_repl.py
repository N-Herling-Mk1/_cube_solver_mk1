"""
cube_repl.py -- interactive terminal cube (Stage B "visual"; the 3D cube is Stage C).

  python cube_repl.py            colour net (ANSI; works in Windows Terminal / PS 7 / Win10+ conhost)
  python cube_repl.py --no-color letter net
  python cube_repl.py --small    compact net (one glyph per sticker)
  3D view: python make_viewer.py, then open cube3d.html

Commands
  R U R' U2 ...      apply moves (HTM: U R F D L B, suffix '' / 2 / ')
  s N [seed]         random scramble of N moves (no same-face repeats)
  u [N]              undo N moves (default 1)
  r                  reset to start (solved)
  p                  show raw path, reduced path, and inverse (a valid solution)
  legal              run the full legality check on the current state
  save FILE.csv      write the whole trajectory (every state along the path)
  score              depth likelihood / posterior / distance for the current state:
                       exact table (k <= K), depth model P(k|s), cost-to-go J(s) -- whichever exist
  solve [greedy]     search a solution with the cost-to-go model and apply it (verified)
  h                  help          q  quit

Score/solve files are auto-detected at results/score_table_face_k5.npz, models/depth_model.pt,
models/ctg_model.pt (override with --table / --depth-model / --ctg-model).
"""
import argparse
from pathlib import Path

import numpy as np

import cube_core as cc


def show(t: cc.CubeTracker, color: bool, size: str = "big"):
    print()
    print(cc.render_net(t.state, color, size))
    m = t.metrics()
    print(f"\n  path {m['path_len']}   reduced {m['reduced_len']} (upper bound on distance)"
          + ("   ** SOLVED **" if m["solved"] else ""))
    print(f"  misplaced {m['misplaced']}/48   face_mix {m['face_mix_bits']:.2f} bits")
    print(f"  corners solved/placed {m['corners_solved']}/{m['corners_placed']} of 8   "
          f"edges solved/placed {m['edges_solved']}/{m['edges_placed']} of 12")


class Scorers:
    """Lazy loaders so the REPL runs with numpy alone; torch only when a model is used."""

    def __init__(self, table, depth_model, ctg_model):
        self.paths = {"table": Path(table), "depth": Path(depth_model), "ctg": Path(ctg_model)}
        self._table = self._depth = self._ctg = self._exact = None

    def exact(self):
        if self._exact is None and self.paths["table"].exists():
            from state_entropy import ExactDistance
            print("  building exact-distance tables (a few seconds, once) ...", flush=True)
            self._exact = ExactDistance(self.paths["table"])
        return self._exact

    def table(self):
        if self._table is None and self.paths["table"].exists():
            from score_exact import ExactScore
            print(f"  loading exact table {self.paths['table']} ...", flush=True)
            self._table = ExactScore(self.paths["table"])
        return self._table

    def depth(self):
        if self._depth is None and self.paths["depth"].exists():
            import nets
            dev = nets.pick_device()
            model, meta = nets.load_model(self.paths["depth"], dev)
            self._depth = (model, meta, dev)
        return self._depth

    def ctg(self):
        if self._ctg is None and self.paths["ctg"].exists():
            from solve import CostToGo
            self._ctg = CostToGo(self.paths["ctg"])
        return self._ctg


def do_score(t, sc: Scorers):
    from score_exact import format_score
    found = False
    ex = sc.exact()
    if ex:
        from state_entropy import GOD, describe
        lo, hi = ex.bounds(t.state)
        if hi is None:                                 # path length bounds d only if the path began at solved
            hi = max(lo, min(GOD, len(t.reduced()))) if np.array_equal(t.start, cc.SOLVED) else GOD
        print("  -- how solved:  " + describe(lo, hi))
    tab = sc.table()
    if tab:
        found = True
        print(f"  -- exact table (k <= {tab.kmax})")
        print(format_score(tab.score(t.state), tab.kmax))
    dm = sc.depth()
    if dm:
        found = True
        import nets
        model, meta, dev = dm
        logits = nets.predict(model, t.state[None], dev)[0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        ks = np.arange(meta["kmin"], meta["kmax"] + 1)
        H = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
        top = np.argsort(p)[::-1][:5]
        print(f"  -- depth model P(k|s)  (trained k {meta['kmin']}..{meta['kmax']}, SYNTH)")
        print(f"  E[k|s] = {float(p @ ks):.2f}   H(K|s) = {H:.3f} bits   top: "
              + "  ".join(f"k={ks[i]}:{p[i]:.3f}" for i in top))
    h = sc.ctg()
    if h:
        found = True
        print(f"  -- cost-to-go  J(s) = {h(t.state[None])[0]:.2f}   (learned estimate of moves to solved)")
    if not found:
        print("  nothing to score with yet: build results/score_table_face_k5.npz (score_exact.py build) "
              "and/or train models/depth_model.pt, models/ctg_model.pt")


def do_solve(t, sc: Scorers, use_greedy: bool):
    h = sc.ctg()
    if not h:
        print("  no cost-to-go model (train with cost_to_go.py)")
        return False
    from solve import bwas, greedy, verify
    print("  searching ...", flush=True)
    moves, st = greedy(t.state, h) if use_greedy else bwas(t.state, h)
    if moves is None or not verify(t.state, moves):
        print(f"  no solution ({st['status']}) after {st['nodes_generated']:,} nodes, {st['secs']:.1f}s")
        return False
    print(f"  solution ({len(moves)}): {cc.format_moves(moves)}   [{st['nodes_generated']:,} nodes, "
          f"{st['secs']:.2f}s, verified]")
    t.apply(moves)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--small", action="store_true", help="compact net")
    ap.add_argument("--table", default="results/score_table_face_k5.npz")
    ap.add_argument("--depth-model", default="models/depth_model.pt")
    ap.add_argument("--ctg-model", default="models/ctg_model.pt")
    a = ap.parse_args()
    sc = Scorers(a.table, a.depth_model, a.ctg_model)
    color = not a.no_color
    size = "small" if a.small else "big"
    if color:
        cc.enable_ansi()
    t = cc.CubeTracker()
    rng = np.random.default_rng()
    print(__doc__)
    show(t, color, size)
    while True:
        try:
            line = input("\ncube> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        cmd, *args = line.split()
        try:
            if cmd == "q":
                break
            elif cmd == "h":
                print(__doc__)
                continue
            elif cmd == "s":
                n = int(args[0]) if args else 20
                if len(args) > 1:
                    rng = np.random.default_rng(int(args[1]))
                mv = t.scramble(n, rng)
                print(f"[scramble] {cc.format_moves(mv)}")
            elif cmd == "u":
                t.undo(int(args[0]) if args else 1)
            elif cmd == "r":
                t.reset()
            elif cmd == "p":
                print(f"  raw     ({len(t.history):3d}): {cc.format_moves(t.history)}")
                print(f"  reduced ({len(t.reduced()):3d}): {cc.format_moves(t.reduced())}")
                print(f"  inverse ({len(t.solution()):3d}): {cc.format_moves(t.solution())}")
                continue
            elif cmd == "legal":
                print("  ", cc.is_legal(t.state))
                continue
            elif cmd == "score":
                do_score(t, sc)
                continue
            elif cmd == "solve":
                if not do_solve(t, sc, bool(args and args[0] == "greedy")):
                    continue
            elif cmd == "save":
                path = args[0] if args else "trajectory.csv"
                t.export_csv(path)
                print(f"[save] {len(t.history) + 1} rows -> {path}")
                continue
            else:
                t.apply(line)
        except (ValueError, IndexError) as e:
            print(f"  error: {e}")
            continue
        show(t, color, size)


if __name__ == "__main__":
    main()
