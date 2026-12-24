"""
nets.py -- shared PyTorch pieces for depth_model.py, cost_to_go.py, solve.py.
Input encoding: one-hot of the 54 facelet colours -> 324 floats.
"""
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cube_core as cc


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def encode(S: torch.Tensor) -> torch.Tensor:
    """(B,54) integer colours -> (B,324) float one-hot."""
    return F.one_hot(S.long(), 6).flatten(1).float()


class ResBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.n1, self.l1 = nn.LayerNorm(h), nn.Linear(h, h)
        self.n2, self.l2 = nn.LayerNorm(h), nn.Linear(h, h)

    def forward(self, x):
        y = self.l1(F.relu(self.n1(x)))
        y = self.l2(F.relu(self.n2(y)))
        return x + y


class ResMLP(nn.Module):
    """324 -> hidden -> n_blocks residual blocks -> out."""

    def __init__(self, out_dim: int, hidden: int = 1024, blocks: int = 4):
        super().__init__()
        self.inp = nn.Linear(324, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, S):
        x = self.inp(encode(S))
        x = self.blocks(x)
        return self.out(F.relu(self.norm(x)))


class BNResBlock(nn.Module):
    """x -> relu(x + BN(W2 relu(BN(W1 x))))   (DeepCubeA residual block)"""

    def __init__(self, h):
        super().__init__()
        self.l1, self.b1 = nn.Linear(h, h), nn.BatchNorm1d(h)
        self.l2, self.b2 = nn.Linear(h, h), nn.BatchNorm1d(h)

    def forward(self, x):
        y = F.relu(self.b1(self.l1(x)))
        return F.relu(x + self.b2(self.l2(y)))


class WideNet(nn.Module):
    """DeepCubeA layout: 324 -> h1 -> hidden -> n_blocks BatchNorm residual blocks -> out.
    BatchNorm: train() uses batch statistics, eval() uses running ones. Targets, evals and the
    solver must therefore always run in eval() (load_model and cost_to_go do this)."""

    def __init__(self, out_dim: int, h1: int = 5000, hidden: int = 1000, blocks: int = 4):
        super().__init__()
        self.l1, self.b1 = nn.Linear(324, h1), nn.BatchNorm1d(h1)
        self.l2, self.b2 = nn.Linear(h1, hidden), nn.BatchNorm1d(hidden)
        self.blocks = nn.Sequential(*[BNResBlock(hidden) for _ in range(blocks)])
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, S):
        x = F.relu(self.b1(self.l1(encode(S))))
        x = F.relu(self.b2(self.l2(x)))
        return self.out(self.blocks(x))


def build_model(meta: dict) -> nn.Module:
    """Network from checkpoint meta. Files written before delta 7 have no 'arch' -> ResMLP."""
    arch = meta.get("arch", "mlp")
    if arch == "mlp":
        return ResMLP(meta["out_dim"], meta["hidden"], meta["blocks"])
    if arch == "wide":
        return WideNet(meta["out_dim"], meta["h1"], meta["hidden"], meta["blocks"])
    raise ValueError(f"unknown arch {arch!r} in checkpoint meta")


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def atomic_save(obj, path):
    """Write to a temp file, then swap: a crash mid-write cannot destroy the previous checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_model(path, model, meta: dict):
    atomic_save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_model(path, device=None):
    device = device or pick_device()
    ck = torch.load(path, map_location=device, weights_only=False)
    meta = ck["meta"]
    model = build_model(meta).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, meta


@torch.no_grad()
def predict(model, S_np: np.ndarray, device, bs: int = 16384) -> np.ndarray:
    """Batched forward pass on numpy states -> numpy outputs."""
    outs = []
    for a in range(0, len(S_np), bs):
        x = torch.from_numpy(np.ascontiguousarray(S_np[a:a + bs])).to(device)
        outs.append(model(x).float().cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0, 1))


PERMS_T_CACHE = {}


def perms_tensor(device) -> torch.Tensor:
    if device not in PERMS_T_CACHE:
        PERMS_T_CACHE[device] = torch.from_numpy(cc.MOVE_PERMS.astype(np.int64)).to(device)
    return PERMS_T_CACHE[device]


SOLVED_T_CACHE = {}


def solved_tensor(device) -> torch.Tensor:
    if device not in SOLVED_T_CACHE:
        SOLVED_T_CACHE[device] = torch.from_numpy(cc.SOLVED.astype(np.int64)).to(device)
    return SOLVED_T_CACHE[device]


class Progress:
    def __init__(self, total, label):
        self.total, self.label, self.t0, self.n, self._last = total, label, time.time(), 0, 0.0

    def step(self, k=1, note=""):
        self.n += k
        now = time.time()
        if now - self._last < 0.25 and self.n < self.total:
            return
        self._last = now
        frac = self.n / max(self.total, 1)
        el = now - self.t0
        eta = el / frac - el if frac > 0 else 0
        cc.status_line(f"  {self.label:<10} [{'#' * int(24 * frac):<24}] {self.n:,}/{self.total:,} "
                       f"{el:6.0f}s eta {eta:6.0f}s  {note}", end=self.n >= self.total)


def gpu_random_walk_states(n: int, kmin: int, kmax: int, gen: torch.Generator, prune: str, device,
                           return_moves: bool = False):
    """Same walk as cube_core.random_walk_states, generated on `device` (one gather per step).
    Returns (S (n,54) long, depth (n,) long, moves (n,kmax) long padded -1 or None)."""
    P = perms_tensor(device)
    S = solved_tensor(device).expand(n, 54).clone()
    depth = torch.randint(kmin, kmax + 1, (n,), generator=gen, device=device)
    last = torch.full((n,), -1, dtype=torch.long, device=device)
    M = torch.full((n, max(kmax, 1)), -1, dtype=torch.long, device=device) if return_moves else None
    for t in range(kmax):
        act = depth > t
        if prune == "face":
            f = torch.randint(0, 5, (n,), generator=gen, device=device)
            f = torch.where(last < 0, torch.randint(0, 6, (n,), generator=gen, device=device), f + (f >= last).long())
        else:
            f = torch.randint(0, 6, (n,), generator=gen, device=device)
        m = 3 * f + torch.randint(0, 3, (n,), generator=gen, device=device)
        S = torch.where(act[:, None], torch.gather(S, 1, P[m]), S)
        last = torch.where(act, f, last)
        if M is not None:
            M[:, t] = torch.where(act, m, M[:, t])
    return S, depth, M
