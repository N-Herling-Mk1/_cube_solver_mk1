"""
cube_core.py -- 3x3x3 Rubik's cube state tracker, Stage B core (numpy only).

Conventions (full detail in A_cube_spec.md):
  axes     x: L(-1) -> R(+1)   y: D(-1) -> U(+1)   z: B(-1) -> F(+1)
  faces    U R F D L B  -> index 0..5 (Kociemba order); colour c == home face c
  facelets 54 = 6 faces x 9, row-major as seen from OUTSIDE that face
  moves    HTM, 18 = {U,R,F,D,L,B} x {quarter cw, half, quarter ccw}
           move index m = 3*face + (amt-1), amt in {1,2,3} quarter turns cw
  perms    gather form:  new_state = old_state[P]
           "A then B"  ==  P_A[P_B]

Move tables are DERIVED from 3D geometry (each sticker = (cubie position,
outward normal); a face turn rotates every sticker in the layer by -90 deg
about the face normal). Nothing is hand-typed, so the tables cannot carry
typos. test_cube_core.py checks them against the known HTM depth counts.

Run:
  python cube_core.py --export OUTDIR   -> facelet_map.csv + moves.json (Stage C reads these)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
FACES = "URFDLB"
FACE_IDX = {f: i for i, f in enumerate(FACES)}
NORMALS = {
    "U": (0, 1, 0), "R": (1, 0, 0), "F": (0, 0, 1),
    "D": (0, -1, 0), "L": (-1, 0, 0), "B": (0, 0, -1),
}
OPP = np.array([FACE_IDX[o] for o in "DLBURF"])  # opposite face index for U R F D L B
UD_COLORS = (0, 3)
FB_COLORS = (2, 5)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _sticker_geometry():
    """(position, normal) for the 54 facelets in URFDLB, row-major-from-outside order."""
    geo = []
    for f in FACES:
        for r in range(3):
            for c in range(3):
                if f == "U":
                    p = (c - 1, 1, r - 1)      # B edge on top row, L on left
                elif f == "R":
                    p = (1, 1 - r, 1 - c)      # U on top, F on left
                elif f == "F":
                    p = (c - 1, 1 - r, 1)      # U on top, L on left
                elif f == "D":
                    p = (c - 1, -1, 1 - r)     # F on top row, L on left
                elif f == "L":
                    p = (-1, 1 - r, c - 1)     # U on top, B on left
                else:  # B
                    p = (1 - c, 1 - r, -1)     # U on top, R on left
                geo.append((p, NORMALS[f]))
    return geo


GEO = _sticker_geometry()
_GEO_INDEX = {g: i for i, g in enumerate(GEO)}


def _rot_cw(n, v):
    """Rotate v by a clockwise quarter turn as seen from outside along normal n.
    That is -90 deg about n:  R v = -(n x v) + n (n . v)."""
    c = _cross(n, v)
    d = _dot(n, v)
    return (-c[0] + n[0] * d, -c[1] + n[1] * d, -c[2] + n[2] * d)


def _quarter_perm(face: str) -> np.ndarray:
    n = NORMALS[face]
    P = np.arange(54)
    for src, (p, s) in enumerate(GEO):
        if _dot(p, n) == 1:
            dest = _GEO_INDEX[(_rot_cw(n, p), _rot_cw(n, s))]
            P[dest] = src  # gather: new[dest] = old[src]
    return P


def compose(*perms: np.ndarray) -> np.ndarray:
    """Gather-perm for applying perms[0], then perms[1], ..."""
    out = np.arange(54)
    for p in perms:
        out = out[p]
    return out


MOVE_NAMES: list[str] = []
_perms = []
for _f in FACES:
    _q = _quarter_perm(_f)
    for _amt, _suffix in ((1, ""), (2, "2"), (3, "'")):
        MOVE_NAMES.append(_f + _suffix)
        _perms.append(compose(*([_q] * _amt)))
MOVE_PERMS = np.stack(_perms).astype(np.intp)          # (18, 54)
MOVE_FACE = np.repeat(np.arange(6), 3)                 # (18,)
MOVE_AMT = np.tile(np.arange(1, 4), 6)                 # (18,)
MOVE_INV = 3 * MOVE_FACE + (2 - np.arange(18) % 3)     # X <-> X', X2 <-> X2
NAME_TO_MOVE = {n: i for i, n in enumerate(MOVE_NAMES)}

SOLVED = np.repeat(np.arange(6), 9).astype(np.uint8)
CENTERS = np.arange(6) * 9 + 4

# log2 |G| for the 3x3x3 (HTM or QTM; QTM walks only reach half per parity)
GROUP_ORDER = 43_252_003_274_489_856_000
LOG2_GROUP = float(np.log2(float(GROUP_ORDER)))        # ~65.229 bits

# ----------------------------------------------------------------------------
# Cubie geometry (Kociemba slot order)
# ----------------------------------------------------------------------------
CORNER_NAMES = ["URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB"]
EDGE_NAMES = ["UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR"]


def _slot_pos(name):
    v = [0, 0, 0]
    for ch in name:
        n = NORMALS[ch]
        for i in range(3):
            v[i] += n[i]
    return tuple(v)


def _corner_facelets(pos):
    """3 facelet indices of a corner slot: U/D sticker first, then clockwise (viewed from outside)."""
    idx = [i for i, (p, _) in enumerate(GEO) if p == pos]
    a = next(i for i in idx if GEO[i][1][1] != 0)
    rest = [i for i in idx if i != a]
    na = GEO[a][1]
    # clockwise next sticker b: (n_a x n_b) . pos < 0   (checked: URF -> U, R, F)
    b = next(i for i in rest if _dot(_cross(na, GEO[i][1]), pos) < 0)
    c = next(i for i in rest if i != b)
    return [a, b, c]


def _edge_facelets(pos):
    """2 facelet indices of an edge slot: reference sticker first
    (U/D sticker if the slot has one, else the F/B sticker)."""
    idx = [i for i, (p, _) in enumerate(GEO) if p == pos]
    ud = [i for i in idx if GEO[i][1][1] != 0]
    ref = ud[0] if ud else next(i for i in idx if GEO[i][1][2] != 0)
    other = next(i for i in idx if i != ref)
    return [ref, other]


CORNER_FACELETS = np.array([_corner_facelets(_slot_pos(n)) for n in CORNER_NAMES])  # (8,3)
EDGE_FACELETS = np.array([_edge_facelets(_slot_pos(n)) for n in EDGE_NAMES])        # (12,2)
_CORNER_ID = {frozenset(SOLVED[f].tolist()): i for i, f in enumerate(CORNER_FACELETS)}
_EDGE_ID = {frozenset(SOLVED[f].tolist()): i for i, f in enumerate(EDGE_FACELETS)}


class IllegalState(ValueError):
    pass


def cubie_coords(state: np.ndarray):
    """(cp, co, ep, eo) from facelets. cp[i]/ep[i] = which cubie (by home slot) sits in slot i.
    co = index of the U/D-coloured sticker within the slot's (U/D, cw, cw) order.
    eo = 0 if the cubie's reference colour (U/D colour, else F/B colour) is on the slot's
    reference sticker, else 1.  Raises IllegalState on non-cubie colour sets."""
    s = np.asarray(state)
    cp, co, ep, eo = [], [], [], []
    for fl in CORNER_FACELETS:
        cols = s[fl].tolist()
        key = frozenset(cols)
        if len(key) != 3 or key not in _CORNER_ID:
            raise IllegalState(f"no such corner cubie: colours {cols}")
        k = next(k for k, c in enumerate(cols) if c in UD_COLORS)
        if cols[k:] + cols[:k] != SOLVED[CORNER_FACELETS[_CORNER_ID[key]]].tolist():
            raise IllegalState(f"mirrored corner: colours {cols} run the wrong way round")
        cp.append(_CORNER_ID[key])
        co.append(k)
    for fl in EDGE_FACELETS:
        cols = s[fl].tolist()
        key = frozenset(cols)
        if len(key) != 2 or key not in _EDGE_ID:
            raise IllegalState(f"no such edge cubie: colours {cols}")
        ep.append(_EDGE_ID[key])
        ref = next((c for c in cols if c in UD_COLORS), None)
        if ref is None:
            ref = next(c for c in cols if c in FB_COLORS)
        eo.append(0 if cols[0] == ref else 1)
    return np.array(cp), np.array(co), np.array(ep), np.array(eo)


def perm_parity(p) -> int:
    p = list(p)
    seen = [False] * len(p)
    parity = 0
    for i in range(len(p)):
        if seen[i]:
            continue
        j, L = i, 0
        while not seen[j]:
            seen[j] = True
            j = p[j]
            L += 1
        parity ^= (L - 1) & 1
    return parity


def is_legal(state) -> tuple[bool, str]:
    """Full reachability check: colour counts, fixed centres, valid cubies,
    corner twist sum = 0 mod 3, edge flip sum = 0 mod 2, parity(cp) == parity(ep)."""
    s = np.asarray(state)
    if s.shape != (54,):
        return False, f"shape {s.shape} != (54,)"
    if s.min() < 0 or s.max() > 5:
        return False, "colour out of range 0..5"
    if not np.all(np.bincount(s, minlength=6) == 9):
        return False, "each colour must appear exactly 9 times"
    if not np.array_equal(s[CENTERS], np.arange(6)):
        return False, "centres not in URFDLB position"
    try:
        cp, co, ep, eo = cubie_coords(s)
    except IllegalState as e:
        return False, str(e)
    if len(set(cp.tolist())) != 8:
        return False, "duplicate corner cubie"
    if len(set(ep.tolist())) != 12:
        return False, "duplicate edge cubie"
    if co.sum() % 3:
        return False, f"corner twist sum {co.sum()} != 0 mod 3"
    if eo.sum() % 2:
        return False, f"edge flip sum {eo.sum()} != 0 mod 2"
    if perm_parity(cp) != perm_parity(ep):
        return False, "corner/edge permutation parity mismatch"
    return True, "legal"


# ----------------------------------------------------------------------------
# Moves: parse / format / random walks / free reduction
# ----------------------------------------------------------------------------
def parse_moves(seq: str) -> list[int]:
    out = []
    for tok in seq.replace(",", " ").split():
        t = tok.replace("’", "'")
        if t.endswith("2'"):
            t = t[:-1]
        if t not in NAME_TO_MOVE:
            raise ValueError(f"bad move token {tok!r} (use U R F D L B with '' / 2 / ')")
        out.append(NAME_TO_MOVE[t])
    return out


def format_moves(moves) -> str:
    return " ".join(MOVE_NAMES[int(m)] for m in moves if int(m) >= 0)


def invert_moves(moves) -> list[int]:
    return [int(MOVE_INV[m]) for m in reversed(list(moves))]


def apply_moves(state: np.ndarray, moves) -> np.ndarray:
    s = np.asarray(state)
    for m in moves:
        s = s[MOVE_PERMS[m]]
    return s


def random_moves(n: int, rng: np.random.Generator, prune: str = "face", last_face: int = -1) -> list[int]:
    """Uniform random walk of n HTM moves.
    prune='none' : 18 choices every step (immediate cancellations like R R' allowed)
    prune='face' : never turn the face just turned (18 first, then 15 per step)."""
    out = []
    lf = last_face
    for _ in range(n):
        if prune == "face" and lf >= 0:
            f = int(rng.integers(0, 5))
            f += f >= lf
        else:
            f = int(rng.integers(0, 6))
        m = 3 * f + int(rng.integers(0, 3))
        out.append(m)
        lf = f
    return out


def random_walk_states(n: int, kmin: int, kmax: int, rng: np.random.Generator, prune: str = "face"):
    """Vectorised: n independent walks from solved with depth ~ U{kmin..kmax}.
    Returns (states (n,54) uint8, depth (n,) int64, moves (n,kmax) int8 padded with -1)."""
    depth = rng.integers(kmin, kmax + 1, n)
    S = np.tile(SOLVED, (n, 1))
    M = np.full((n, max(kmax, 1)), -1, np.int8)
    last = np.full(n, -1, np.int64)
    for t in range(kmax):
        act = np.nonzero(depth > t)[0]
        if act.size == 0:
            break
        lf = last[act]
        if prune == "face":
            f = rng.integers(0, 5, act.size)
            f = np.where(lf < 0, rng.integers(0, 6, act.size), f + (f >= lf))
        else:
            f = rng.integers(0, 6, act.size)
        m = 3 * f + rng.integers(0, 3, act.size)
        for mv in range(18):
            sel = act[m == mv]
            if sel.size:
                S[sel] = S[sel][:, MOVE_PERMS[mv]]
        M[act, t] = m
        last[act] = f
    return S, depth, M


def reduce_moves(moves) -> list[int]:
    """Free reduction: merge same-face runs (R R -> R2, R R' -> nothing), merge across a
    commuting opposite face (R L R' -> L), canonical order for commuting pairs (U before D,
    R before L, F before B). Result is an UPPER BOUND on distance-to-solved, not optimal."""
    st: list[list[int]] = []
    for m in moves:
        f, a = int(m) // 3, int(m) % 3 + 1
        if st and st[-1][0] == f:
            na = (st[-1][1] + a) % 4
            if na:
                st[-1][1] = na
            else:
                st.pop()
        elif len(st) >= 2 and st[-1][0] == OPP[f] and st[-2][0] == f:
            na = (st[-2][1] + a) % 4
            if na:
                st[-2][1] = na
            else:
                del st[-2]
        else:
            st.append([f, a])
        if len(st) >= 2 and st[-1][0] == OPP[st[-2][0]] and st[-1][0] < st[-2][0]:
            st[-1], st[-2] = st[-2], st[-1]
    return [3 * f + a - 1 for f, a in st]


# ----------------------------------------------------------------------------
# Features (vectorised over a batch of states, shape (N,54))
# ----------------------------------------------------------------------------
_C_HOME = SOLVED[CORNER_FACELETS]
_E_HOME = SOLVED[EDGE_FACELETS]
_C_HOME_SORTED = np.sort(_C_HOME, axis=1)
_E_HOME_SORTED = np.sort(_E_HOME, axis=1)


def batch_features(S: np.ndarray) -> dict[str, np.ndarray]:
    """Cheap, local observables. NONE of these is an information entropy of the state;
    face_mix_bits is a coarse 'colour mixing' macro-observable (0 when solved)."""
    S = np.atleast_2d(S)
    N = S.shape[0]
    c = S[:, CORNER_FACELETS]
    e = S[:, EDGE_FACELETS]
    F = S.reshape(N, 6, 9)
    counts = np.stack([(F == col).sum(axis=2) for col in range(6)], axis=-1) / 9.0  # (N,6,6)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(counts > 0, -counts * np.log2(counts), 0.0)
    return {
        "misplaced": (S != SOLVED).sum(axis=1).astype(np.int16),
        "corners_solved": (c == _C_HOME).all(axis=2).sum(axis=1).astype(np.int8),
        "edges_solved": (e == _E_HOME).all(axis=2).sum(axis=1).astype(np.int8),
        "corners_placed": (np.sort(c, axis=2) == _C_HOME_SORTED).all(axis=2).sum(axis=1).astype(np.int8),
        "edges_placed": (np.sort(e, axis=2) == _E_HOME_SORTED).all(axis=2).sum(axis=1).astype(np.int8),
        "face_mix_bits": h.sum(axis=(1, 2)).astype(np.float32),
    }


def pack_states(S: np.ndarray) -> np.ndarray:
    """(N,54) colours -> (N,27) bytes (two colours per byte). Lossless, for hashing/dedupe."""
    S = np.atleast_2d(S).astype(np.uint8)
    return (S[:, 0::2] * 6 + S[:, 1::2]).astype(np.uint8)


def unpack_states(P: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(P)
    out = np.empty((P.shape[0], 54), dtype=np.uint8)
    out[:, 0::2] = P // 6
    out[:, 1::2] = P % 6
    return out


def facelet_string(state) -> str:
    return "".join(FACES[c] for c in np.asarray(state))


def from_facelet_string(s: str) -> np.ndarray:
    s = s.strip()
    if len(s) != 54:
        raise ValueError("facelet string must have 54 chars from URFDLB")
    return np.array([FACE_IDX[ch] for ch in s], dtype=np.uint8)


# ----------------------------------------------------------------------------
# Rendering (terminal net)
# ----------------------------------------------------------------------------
_ANSI_BG = {0: 231, 1: 160, 2: 28, 3: 226, 4: 208, 5: 21}  # W R G Y O B (western scheme)


def status_line(text: str, end: bool = False):
    """Overwrite the current terminal line with `text`, clipped to the terminal width.
    Lines wider than the terminal wrap, and a carriage return can then no longer
    overwrite them (the mangled progress bars in the first -Quick run)."""
    import shutil
    w = max(20, shutil.get_terminal_size(fallback=(120, 30)).columns - 1)
    print("\r" + text[:w].ljust(w), end="\n" if end else "", flush=True)


def enable_ansi():
    if os.name == "nt":
        os.system("")  # turns on VT processing in Win10+ conhost


_NET_SIZES = {
    # cell width (chars), cell height (lines), gap between stickers (chars), gap lines, gap between faces
    "big": dict(cw=4, ch=2, hg=2, vg=1, fg=4),
    "small": dict(cw=1, ch=1, hg=1, vg=0, fg=3),
}


def _cell(c: int, color: bool, cw: int, size: str) -> str:
    c = int(c)
    if not color:
        return FACES[c] * cw
    if size == "small":
        return f"\x1b[38;5;{_ANSI_BG[c]}m\u25a0\x1b[0m"           # small filled square
    return f"\x1b[48;5;{_ANSI_BG[c]}m{' ' * cw}\x1b[0m"


def render_net(state, color: bool = True, size: str = "big") -> str:
    """Unfolded net with every one of the 9 stickers per face drawn separately:
             U
          L  F  R  B
             D
    size='big' : 4x2-char stickers with gaps (roughly square in a terminal)
    size='small': one glyph per sticker"""
    s = np.asarray(state)
    z = _NET_SIZES[size]
    cw, ch, hg, vg, fg = z["cw"], z["ch"], z["hg"], z["vg"], z["fg"]
    face_w = 3 * cw + 2 * hg
    blank_face = " " * face_w

    def face_line(f, r):
        if f is None:
            return blank_face
        base = 9 * FACE_IDX[f] + 3 * r
        return (" " * hg).join(_cell(s[base + k], color, cw, size) for k in range(3))

    lines = []
    for band in ([None, "U"], ["L", "F", "R", "B"], [None, "D"]):
        for r in range(3):
            for _ in range(ch):
                lines.append((" " * fg).join(face_line(f, r) for f in band).rstrip())
            if r < 2:
                lines.extend([""] * vg)
        lines.append("")
    return "\n".join(lines).rstrip("\n")


# ----------------------------------------------------------------------------
# Tracker
# ----------------------------------------------------------------------------
class CubeTracker:
    """Holds the current state and the full move history from a start state."""

    def __init__(self, state=None):
        self.start = SOLVED.copy() if state is None else np.asarray(state, dtype=np.uint8).copy()
        ok, why = is_legal(self.start)
        if not ok:
            raise IllegalState(why)
        self.state = self.start.copy()
        self.history: list[int] = []

    # --- mutation
    def apply(self, moves):
        if isinstance(moves, str):
            moves = parse_moves(moves)
        for m in moves:
            self.state = self.state[MOVE_PERMS[m]]
            self.history.append(int(m))
        return self

    def scramble(self, n: int, rng: np.random.Generator | None = None, prune: str = "face"):
        rng = rng or np.random.default_rng()
        lf = self.history[-1] // 3 if self.history else -1
        moves = random_moves(n, rng, prune, lf)
        self.apply(moves)
        return moves

    def undo(self, n: int = 1):
        for _ in range(min(n, len(self.history))):
            m = self.history.pop()
            self.state = self.state[MOVE_PERMS[MOVE_INV[m]]]
        return self

    def reset(self):
        self.state = self.start.copy()
        self.history.clear()
        return self

    # --- queries
    def is_solved(self) -> bool:
        return bool(np.array_equal(self.state, SOLVED))

    def reduced(self) -> list[int]:
        return reduce_moves(self.history)

    def solution(self) -> list[int]:
        """Inverse of the reduced path (valid only when start == SOLVED)."""
        return invert_moves(self.reduced())

    def metrics(self) -> dict:
        f = {k: v[0].item() for k, v in batch_features(self.state[None]).items()}
        f["path_len"] = len(self.history)
        f["reduced_len"] = len(self.reduced())  # upper bound on HTM distance (God's number = 20)
        f["solved"] = self.is_solved()
        return f

    def trajectory(self) -> list[dict]:
        """Every state along the history, step 0 = start."""
        rows = []
        s = self.start.copy()
        hist = []
        for step in range(len(self.history) + 1):
            if step:
                m = self.history[step - 1]
                s = s[MOVE_PERMS[m]]
                hist.append(m)
            f = {k: v[0].item() for k, v in batch_features(s[None]).items()}
            rows.append({
                "step": step,
                "move": MOVE_NAMES[hist[-1]] if hist else "",
                "reduced_len": len(reduce_moves(hist)),
                **f,
                "facelets": facelet_string(s),
            })
        return rows

    def export_csv(self, path):
        rows = self.trajectory()
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return path


# ----------------------------------------------------------------------------
# Export for Stage C (single source of truth for the front end)
# ----------------------------------------------------------------------------
def tables_doc() -> dict:
    """Everything a front end needs: conventions, solved state, sticker geometry,
    the 18 gather perms, and the cubie slot facelets."""
    return {
        "conventions": {
            "axes": "x: L(-1)->R(+1), y: D(-1)->U(+1), z: B(-1)->F(+1)",
            "faces": FACES,
            "facelet_order": "URFDLB, 9 each, row-major viewed from outside the face",
            "perm_form": "gather: new_state[i] = old_state[perm[i]]",
            "turn": "face X = clockwise seen from outside X = rotation by -90 deg about X's outward normal",
            "metric": "HTM",
        },
        "solved": SOLVED.tolist(),
        "facelets": [{"index": i, "pos": list(p), "normal": list(n)} for i, (p, n) in enumerate(GEO)],
        "moves": [
            {"name": MOVE_NAMES[m], "index": m, "face": FACES[MOVE_FACE[m]],
             "quarter_turns_cw": int(MOVE_AMT[m]), "inverse": int(MOVE_INV[m]),
             "perm": MOVE_PERMS[m].tolist()}
            for m in range(18)
        ],
        "corner_slots": {n: CORNER_FACELETS[i].tolist() for i, n in enumerate(CORNER_NAMES)},
        "edge_slots": {n: EDGE_FACELETS[i].tolist() for i, n in enumerate(EDGE_NAMES)},
    }


def tables_json() -> str:
    """Compact moves.json content (inlined into cube3d.html by make_viewer.py)."""
    return json.dumps(tables_doc(), separators=(",", ":"))


def export_tables(outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "facelet_map.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "face", "row", "col", "x", "y", "z", "nx", "ny", "nz"])
        for i, (p, n) in enumerate(GEO):
            w.writerow([i, FACES[i // 9], (i % 9) // 3, i % 3, *p, *n])
    with open(out / "moves.json", "w") as fh:
        json.dump(tables_doc(), fh, indent=1)
    return out


def verify_trajectory_csv(path) -> tuple[bool, str]:
    """Replay a trajectory CSV (from cube_repl 'save' or the 3D viewer's Export) from solved
    and check the 'facelets' column at every step. Parity check between Python and JS."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "move" not in rows[0] or "facelets" not in rows[0]:
        return False, "CSV needs 'move' and 'facelets' columns"
    s = SOLVED.copy()
    for i, row in enumerate(rows):
        if row["move"].strip():
            s = s[MOVE_PERMS[NAME_TO_MOVE[row["move"].strip()]]]
        if facelet_string(s) != row["facelets"].strip():
            return False, f"mismatch at row {i} (step {row.get('step', '?')}, move {row['move']!r})"
    return True, f"parity OK: {len(rows)} rows, final state {'SOLVED' if np.array_equal(s, SOLVED) else 'scrambled'}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="cube_core: export tables, verify a trajectory CSV, or demo")
    ap.add_argument("--export", metavar="OUTDIR", help="write facelet_map.csv + moves.json")
    ap.add_argument("--verify", metavar="CSV", help="replay a trajectory CSV and check every state")
    a = ap.parse_args()
    if a.export:
        p = export_tables(a.export)
        print(f"[export] wrote {p / 'facelet_map.csv'} and {p / 'moves.json'}")
    elif a.verify:
        ok, msg = verify_trajectory_csv(a.verify)
        print(("[verify] " if ok else "[verify] FAIL ") + msg)
        raise SystemExit(0 if ok else 1)
    else:
        enable_ansi()
        t = CubeTracker().apply("R U R' U'")
        print("R U R' U'\n" + render_net(t.state))
        print(t.metrics())
