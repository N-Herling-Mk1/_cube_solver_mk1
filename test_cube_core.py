"""
test_cube_core.py -- correctness checks for cube_core (run: python test_cube_core.py, or pytest).

The strongest check is test_bfs_depth_counts: the number of distinct states at exact
HTM distance 1, 2, 3 is 18, 243, 3240 (published distance distribution). A single wrong
sticker in any move table breaks those counts.
"""
import numpy as np

import cube_core as cc


def test_perms_are_permutations():
    for m in range(18):
        assert sorted(cc.MOVE_PERMS[m].tolist()) == list(range(54)), cc.MOVE_NAMES[m]


def test_centers_fixed():
    for m in range(18):
        assert np.array_equal(cc.MOVE_PERMS[m][cc.CENTERS], cc.CENTERS)


def test_move_algebra():
    I = np.arange(54)
    for f in range(6):
        q, h, qi = cc.MOVE_PERMS[3 * f: 3 * f + 3]
        assert np.array_equal(cc.compose(q, q, q, q), I)
        assert np.array_equal(cc.compose(q, q), h)
        assert np.array_equal(cc.compose(q, qi), I)
        assert not np.array_equal(q, I)
    for m in range(18):
        assert np.array_equal(cc.compose(cc.MOVE_PERMS[m], cc.MOVE_PERMS[cc.MOVE_INV[m]]), I)


def test_u_turn_direction():
    # U (clockwise from above) carries F's top row onto L's top row
    s = cc.apply_moves(cc.SOLVED, cc.parse_moves("U"))
    assert np.all(s[9 * 4: 9 * 4 + 3] == 2), "L top row should be F colour after U"


def test_opposite_faces_commute():
    for a, b in ("UD", "RL", "FB"):
        s1 = cc.apply_moves(cc.SOLVED, cc.parse_moves(f"{a} {b}'"))
        s2 = cc.apply_moves(cc.SOLVED, cc.parse_moves(f"{b}' {a}"))
        assert np.array_equal(s1, s2)


def test_sexy_move_order_6():
    seq = cc.parse_moves("R U R' U'")
    s = cc.SOLVED
    for k in range(1, 7):
        s = cc.apply_moves(s, seq)
        assert np.array_equal(s, cc.SOLVED) == (k == 6)


def test_scramble_then_inverse():
    rng = np.random.default_rng(1)
    for _ in range(200):
        mv = cc.random_moves(int(rng.integers(1, 40)), rng, prune="none")
        s = cc.apply_moves(cc.SOLVED, mv)
        assert np.array_equal(cc.apply_moves(s, cc.invert_moves(mv)), cc.SOLVED)


def test_random_states_legal_and_invariants():
    rng = np.random.default_rng(2)
    for _ in range(500):
        s = cc.apply_moves(cc.SOLVED, cc.random_moves(30, rng))
        ok, why = cc.is_legal(s)
        assert ok, why
        cp, co, ep, eo = cc.cubie_coords(s)
        assert co.sum() % 3 == 0 and eo.sum() % 2 == 0
        assert cc.perm_parity(cp) == cc.perm_parity(ep)


def test_edge_orientation_convention():
    # Kociemba EO: U/D/R/L turns preserve edge orientation, F/B quarter turns flip 4 edges
    for name, flips in (("U", 0), ("D", 0), ("R", 0), ("L", 0), ("F", 4), ("B", 4), ("F2", 0)):
        _, _, _, eo = cc.cubie_coords(cc.apply_moves(cc.SOLVED, cc.parse_moves(name)))
        assert eo.sum() == flips, (name, eo)


def test_solved_coords():
    cp, co, ep, eo = cc.cubie_coords(cc.SOLVED)
    assert cp.tolist() == list(range(8)) and ep.tolist() == list(range(12))
    assert co.sum() == 0 and eo.sum() == 0


def test_illegal_states_detected():
    # single corner twist
    s = cc.SOLVED.copy()
    a, b, c = cc.CORNER_FACELETS[0]
    s[[a, b, c]] = s[[c, a, b]]
    assert not cc.is_legal(s)[0]
    # mirrored corner: right three colours, wrong way round (a misread photo can produce this)
    s = cc.SOLVED.copy()
    s[[b, c]] = s[[c, b]]
    assert not cc.is_legal(s)[0]
    # single edge flip
    s = cc.SOLVED.copy()
    a, b = cc.EDGE_FACELETS[0]
    s[[a, b]] = s[[b, a]]
    assert not cc.is_legal(s)[0]
    # swap two edges (parity)
    s = cc.SOLVED.copy()
    e0, e1 = cc.EDGE_FACELETS[0], cc.EDGE_FACELETS[1]
    s[e0], s[e1] = cc.SOLVED[e1], cc.SOLVED[e0]
    assert not cc.is_legal(s)[0]
    assert cc.is_legal(cc.SOLVED)[0]


def test_bfs_depth_counts():
    expected = {0: 1, 1: 18, 2: 243, 3: 3240}
    seen = {cc.pack_states(cc.SOLVED).tobytes()}
    frontier = cc.SOLVED[None]
    for d in range(1, 4):
        nxt = cc.pack_states(np.concatenate([frontier[:, cc.MOVE_PERMS[m]] for m in range(18)]))
        new = []
        for row in np.unique(nxt, axis=0):
            k = row.tobytes()
            if k not in seen:
                seen.add(k)
                new.append(row)
        assert len(new) == expected[d], (d, len(new))
        frontier = cc.unpack_states(np.array(new))


def test_reduce_moves():
    r = lambda s: cc.format_moves(cc.reduce_moves(cc.parse_moves(s)))
    assert r("R R'") == ""
    assert r("R R") == "R2"
    assert r("R L R'") == "L"
    assert r("D U") == "U D"
    assert r("R U U' R'") == ""
    assert r("U D U") == "U2 D"
    rng = np.random.default_rng(3)
    for _ in range(300):
        mv = cc.random_moves(25, rng, prune="none")
        red = cc.reduce_moves(mv)
        assert len(red) <= len(mv)
        assert np.array_equal(cc.apply_moves(cc.SOLVED, mv), cc.apply_moves(cc.SOLVED, red))


def test_pack_roundtrip_and_strings():
    rng = np.random.default_rng(4)
    S = np.stack([cc.apply_moves(cc.SOLVED, cc.random_moves(20, rng)) for _ in range(50)])
    assert np.array_equal(cc.unpack_states(cc.pack_states(S)), S)
    s = S[0]
    assert np.array_equal(cc.from_facelet_string(cc.facelet_string(s)), s)


def test_tracker():
    t = cc.CubeTracker()
    t.apply("R U R' U'")
    t.undo(4)
    assert t.is_solved() and t.history == []
    mv = t.scramble(20, np.random.default_rng(5))
    assert len(t.history) == 20 and mv == t.history
    s = cc.apply_moves(t.state, t.solution())
    assert np.array_equal(s, cc.SOLVED)
    traj = t.trajectory()
    assert len(traj) == 21 and traj[-1]["facelets"] == cc.facelet_string(t.state)
    f = t.metrics()
    assert f["reduced_len"] <= f["path_len"]


def test_features_solved():
    f = cc.batch_features(cc.SOLVED[None])
    assert f["misplaced"][0] == 0 and f["corners_solved"][0] == 8 and f["edges_solved"][0] == 12
    assert f["face_mix_bits"][0] == 0


def test_random_walk_states():
    rng = np.random.default_rng(6)
    S, depth, M = cc.random_walk_states(300, 0, 12, rng)
    for i in range(300):
        mv = M[i, :depth[i]]
        assert (M[i, depth[i]:] == -1).all()
        assert all(mv[j] // 3 != mv[j + 1] // 3 for j in range(len(mv) - 1))  # face-prune respected
        assert np.array_equal(cc.apply_moves(cc.SOLVED, mv), S[i])


def test_exact_table_distances():
    # d(s) = min{k : N_k(s) > 0} must reproduce the published HTM distance counts
    from score_exact import build_table
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        packed, counts, n_paths = build_table(3, "face")
    d = np.argmax(counts > 0, axis=1)
    assert [int((d == k).sum()) for k in range(4)] == [1, 18, 243, 3240]
    assert np.allclose(counts.sum(axis=0), n_paths)  # every walk lands somewhere


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for i, (n, f) in enumerate(tests, 1):
        try:
            f()
            print(f"[{i:2d}/{len(tests)}] PASS  {n}")
        except AssertionError as e:
            failed += 1
            print(f"[{i:2d}/{len(tests)}] FAIL  {n}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
