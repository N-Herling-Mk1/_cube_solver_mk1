"""
test_solver.py -- checks for the solver and trainer pieces that need torch or the exact table.
Run: python test_solver.py     (about a minute; writes only to a temp folder)

The search tests use a deliberately crude heuristic (misplaced stickers / 8), so they test the search
code and not the trained model.
"""
import contextlib
import csv
import io
import os
import sys
import tempfile

import numpy as np
import torch

import cost_to_go
import cube_core as cc
import nets
import solve
from score_exact import build_table

TMP = tempfile.mkdtemp(prefix="cube_test_")
TABLE = os.path.join(TMP, "k4.npz")
with contextlib.redirect_stdout(io.StringIO()):
    _p, _c, _n = build_table(4, "face")
np.savez(TABLE, packed=_p, counts=_c, n_paths=_n, kmax=4, prune="face")
EG = solve.Endgame(TABLE)


def crude_h(S):
    return (S != cc.SOLVED).sum(axis=1) / 8.0


def _states(n, k, seed=0):
    return cc.random_walk_states(n, k, k, np.random.default_rng(seed))[0]


def test_endgame_lookup_matches_table():
    d = np.argmax(_c > 0, axis=1)
    assert np.array_equal(EG.distance(_p), d)
    far = _states(2000, 12)                                   # compare against a plain dict lookup
    ref = {_p[i].tobytes(): int(d[i]) for i in range(len(_p))}
    P = cc.pack_states(far)
    assert EG.distance(P).tolist() == [ref.get(r.tobytes(), -1) for r in P]


def test_endgame_finish_is_optimal():
    d = np.argmax(_c > 0, axis=1)
    for i in np.random.default_rng(0).choice(len(_p), 200, replace=False):
        mv = EG.finish(_p[i].tobytes())
        assert len(mv) == d[i] and solve.verify(cc.unpack_states(_p[i])[0], mv)


def test_bwas_endgame_valid_solutions():
    for s in _states(12, 7, seed=3):
        mv, st = solve.bwas(s, crude_h, 0.8, 200, 2_000_000, 60, endgame=EG)
        assert solve.verify(s, mv) and st["status"].startswith("solved"), st


def test_bwas_endgame_budget_returns_solution_in_hand():
    s = _states(1, 5, seed=1)[0]                              # d = 5 here, one step outside the k=4 table
    assert EG.distance(cc.pack_states(s))[0] == -1
    mv, st = solve.bwas(s, lambda S: np.full(len(S), 0.0), 1.0, 1, 10, 60, endgame=EG)
    assert solve.verify(s, mv) and len(mv) == 5, st


def test_portfolio_uses_cap_per_weight():
    s = _states(1, 14, seed=2)[0]
    _, st = solve.portfolio(s, crude_h, [0.6, 0.8], 50, [3000, 9000], 60)
    assert [p["status"] for p in st["per"]] == ["node budget"] * 2
    assert 12000 <= st["nodes_generated"] < 15000


def test_wide_net_save_load_and_old_checkpoints():
    S = _states(64, 10)
    for meta in ({"arch": "wide", "out_dim": 1, "h1": 64, "hidden": 32, "blocks": 2},
                 {"out_dim": 1, "hidden": 32, "blocks": 2}):   # second one: pre-delta-7 file without 'arch'
        m = nets.build_model(meta).eval()
        path = os.path.join(TMP, "m.pt")
        nets.save_model(path, m, meta)
        m2, _ = nets.load_model(path, torch.device("cpu"))
        assert not m2.training
        assert np.array_equal(nets.predict(m, S, "cpu"), nets.predict(m2, S, "cpu"))
    assert nets.n_params(nets.WideNet(1)) == 14_663_001


def test_target_chunking_changes_nothing():
    torch.manual_seed(0)
    net = nets.WideNet(1, 64, 32, 2).eval()
    dev = torch.device("cpu")
    S = torch.from_numpy(_states(50, 8)).long()
    S[0] = nets.solved_tensor(dev)
    a = [cost_to_go.bellman_targets(S, net, nets.perms_tensor(dev), nets.solved_tensor(dev), False, bs) for bs in (7, 10**6)]
    assert torch.allclose(a[0], a[1], atol=1e-5) and a[0][0] == 0


def test_state_counts_and_entropy_scale():
    import state_entropy as se
    d = np.argmax(_c > 0, axis=1)
    assert [int((d == k).sum()) for k in range(5)] == se.COUNTS[:5]          # our table vs cube20.org
    assert abs(sum(se.COUNTS) / cc.GROUP_ORDER - 1) < 0.02                   # d >= 16 are rounded estimates
    assert se.S_BITS[0] == 0 and (np.diff(se.S_BITS) >= 0).all() and abs(se.S_BITS[20] - cc.LOG2_GROUP) < 1e-9


def test_exact_distance_beyond_the_table():
    # k=2 table + meet in the middle must reproduce the k=4 table's distances exactly
    import state_entropy as se
    small = os.path.join(TMP, "k2.npz")
    with contextlib.redirect_stdout(io.StringIO()):
        p, c, n = build_table(2, "face")
    np.savez(small, packed=p, counts=c, n_paths=n, kmax=2, prune="face")
    ex, d = se.ExactDistance(small), np.argmax(_c > 0, axis=1)
    assert [len(b) for b in ex.balls] == [1, 18, 243]
    for i in np.random.default_rng(0).choice(len(_p), 300, replace=False):
        assert ex.bounds(cc.unpack_states(_p[i])[0]) == (d[i], d[i])
    assert ex.bounds(_states(1, 12)[0])[0] == 5


def test_path_bounds_hold():
    import state_entropy as se
    sc = se.PathScorer(TABLE)
    mv = cc.random_moves(14, np.random.default_rng(7))
    R = sc.score(mv)
    assert len(R) == 15 and R[0]["d_hi"] == 0 and all(r["d_lo"] <= r["d_hi"] <= r["step"] for r in R)
    assert all(abs(a["d_lo"] - b["d_lo"]) <= 1 and abs(a["d_hi"] - b["d_hi"]) <= 1 for a, b in zip(R, R[1:]))


def test_pause_then_resume():
    _train("--name", "c", "--iters", "40", "--eval-every", "20", "--pause-at", "20")
    m = lambda: nets.load_model(os.path.join(TMP, "c_model.pt"), torch.device("cpu"))[1]["iters_done"]
    assert m() == 20
    _train("--name", "c", "--iters", "40", "--eval-every", "20", "--resume")
    assert m() == 40


def _train(*args):
    old = sys.argv
    sys.argv = ["cost_to_go.py", "--arch", "wide", "--h1", "64", "--hidden", "32", "--blocks", "1", "--batch", "64",
                "--device", "cpu", "--out", TMP, "--check-every", "5", "--max-period", "20", "--pool-iters", "10",
                *args]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            cost_to_go.main()
    finally:
        sys.argv = old


def test_resume_is_exact():
    # 40 iterations straight, versus the checkpoint at 20 continued to 40: same weights.
    # (Exact when the checkpoint falls on a pool boundary, as it does with the default eval and pool sizes.)
    import shutil
    _train("--name", "a", "--iters", "40", "--eval-every", "20")
    real, seen = nets.atomic_save, []

    def snap(obj, path):                                      # simulate a crash right after the iter-20 checkpoint
        real(obj, path)
        seen.append(str(path))
        if len(seen) == 2:
            raise RuntimeError("simulated crash")
    nets.atomic_save = snap
    try:
        _train("--name", "b", "--iters", "40", "--eval-every", "20")
    except RuntimeError:
        pass
    finally:
        nets.atomic_save = real
    _train("--name", "b", "--iters", "40", "--eval-every", "20", "--resume")
    a, b = (nets.load_model(os.path.join(TMP, f"{n}_model.pt"), torch.device("cpu"))[0].state_dict() for n in "ab")
    assert all(torch.equal(a[k], b[k]) for k in a)
    rows = [list(csv.DictReader(open(os.path.join(TMP, f"{n}_log.csv")))) for n in "ab"]
    assert [r["iter"] for r in rows[1]] == ["20", "40"] and rows[0][-1]["loss"] == rows[1][-1]["loss"]


def test_existing_model_is_protected():
    for extra in ([], ["--resume", "--hidden", "48"]):        # no flag; resume with a different network
        try:
            _train("--name", "a", "--iters", "60", *extra)
        except SystemExit as e:
            assert e.code
        else:
            raise AssertionError(f"existing checkpoint was not protected ({extra})")


if __name__ == "__main__":
    order = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for i, (n, f) in enumerate(order, 1):
        try:
            f()
            print(f"[{i:2d}/{len(order)}] PASS  {n}", flush=True)
        except Exception as e:                                # noqa: BLE001 -- report and keep going
            failed += 1
            print(f"[{i:2d}/{len(order)}] FAIL  {n}: {type(e).__name__}: {e}", flush=True)
    print(f"\n{len(order) - failed}/{len(order)} passed")
    raise SystemExit(1 if failed else 0)
