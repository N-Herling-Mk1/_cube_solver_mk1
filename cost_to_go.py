"""
cost_to_go.py -- learn J(s) ~ distance-to-solved by deep approximate value iteration (spec section 9.3).

  J_theta(s) <- min_a [ 1 + J_target(a.s) ],   J(solved) = 0

Training states: random walks from solved, depth ~ U{1..kmax}, generated in the loop (SYNTH).
The walk depth only decides WHICH states are visited; it is never a label.
Target refresh is LOSS-GATED (DeepCubeA criterion): every --check-every iterations the
target network is refreshed only if the mean loss over that window is below --refresh-loss,
or if --max-period iterations have passed since the last refresh (so it never stalls).
Each refresh lets values propagate about one move further out; plan for >= ~30 refreshes.
v1 refreshed on a fixed timer and let bootstrap error compound (MAE vs exact d rose
0.31 -> 0.55 in the first -Quick run).

Training states are generated on the GPU (one gather per walk step), so there is no CPU stall.

Networks (--arch):
  mlp   324 -> 1024 + 4 LayerNorm residual blocks, 8.7M parameters (the 400k model)
  wide  324 -> 5000 -> 1000 + 4 BatchNorm residual blocks, 14.7M parameters (DeepCubeA layout)

  python cost_to_go.py --arch wide --batch 10000 --probe          # speed + VRAM only, writes nothing
  python cost_to_go.py --arch wide --batch 10000 --iters 300000 --name ctg_wide --exact-table results/score_table_face_k5.npz
  ... same command plus --resume                                  # continue after Ctrl-C, crash or reboot

Outputs (in --out, default models/; <name> = --name, default ctg):
  <name>_model.pt       weights + meta, for solve.py --model (checkpointed at every eval)
  <name>_train.pt       full training state for --resume: target net, optimiser, LR position, RNG
  <name>_log.csv        per eval: loss, MAE vs exact d (table states), mean J by exact d, mean J by walk depth
An existing <name>_model.pt is never overwritten unless you pass --resume or --overwrite.
Measured (mlp, RTX 4070 SUPER, batch 4096): 400k iterations in 22,445 s = 17.8 iterations/s.
CPU works but is far slower.
"""
import argparse
import copy
import csv
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import cube_core as cc
import nets

WALK_EVAL_KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 40]


def bellman_targets(S, target_net, P, solved_t, amp, bs=90_000):
    """S (B,54) long on device -> (B,) targets min_a [1 + J(a.S)], 0 for solved S.
    Children are evaluated in chunks of `bs` to bound VRAM."""
    B = S.shape[0]
    children = S[:, P]                                        # (B,18,54)
    with torch.no_grad(), torch.autocast(device_type=S.device.type, dtype=torch.bfloat16, enabled=amp):
        Jc = torch.cat([target_net(c).float() for c in children.reshape(-1, 54).split(bs)])
        Jc = Jc.view(B, 18).clamp(min=0)
    Jc = torch.where((children == solved_t).all(-1), torch.zeros_like(Jc), Jc)
    tgt = (1.0 + Jc).min(dim=1).values
    return torch.where((S == solved_t).all(-1), torch.zeros_like(tgt), tgt)


def cosine_lr(it, start, end, lr, lr_min):
    """LR for iteration `it` (1-based) of a cosine that starts after iteration `start` and ends at `end`."""
    t = min(max(it - 1 - start, 0), end - start)
    return lr_min + (lr - lr_min) * (1 + math.cos(math.pi * t / max(1, end - start))) / 2


def train_step(model, target, opt, S, P, solved_t, amp, target_bs):
    tgt = bellman_targets(S, target, P, solved_t, amp, target_bs)
    with torch.autocast(device_type=S.device.type, dtype=torch.bfloat16, enabled=amp):
        pred = model(S).float().squeeze(1)
    loss = F.mse_loss(pred, tgt)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.item(), tgt


def probe(a, meta, dev, amp, n=40, warm=10):
    """Time real training steps and report peak VRAM. Writes no files."""
    P, solved_t = nets.perms_tensor(dev), nets.solved_tensor(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    model = nets.build_model(meta).to(dev).train()
    target = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    t_pool = time.time()
    pool, _, _ = nets.gpu_random_walk_states(a.batch * a.pool_iters, 1, a.kmax, gen, a.prune, dev)
    int(pool[0, 0])                                            # wait for the GPU
    t_pool = time.time() - t_pool
    pr = nets.Progress(warm + n, "probe")
    t0 = 0.0
    for i in range(warm + n):
        if i == warm:
            t0 = time.time()
        j = (i % a.pool_iters) * a.batch
        train_step(model, target, opt, pool[j:j + a.batch], P, solved_t, amp, a.target_bs)   # .item() syncs
        pr.step()
    ips = 1 / ((time.time() - t0) / n + t_pool / a.pool_iters)
    print(f"  batch {a.batch:,}: {ips:.2f} iterations/s   ({ips * a.batch:,.0f} states/s)")
    print(f"  --iters {a.iters:,} takes about {a.iters / ips / 3600:.1f} h     "
          f"12 h = {ips * 43200:,.0f} iters     24 h = {ips * 86400:,.0f} iters")
    if cuda:
        peak, total = torch.cuda.max_memory_reserved(dev) / 2**30, torch.cuda.get_device_properties(dev).total_memory / 2**30
        print(f"  peak VRAM {peak:.1f} of {total:.1f} GB")
        if peak > 0.85 * total:
            print("  WARNING: close to the limit. Windows then spills into system RAM and slows down instead of "
                  "failing.\n           Use a smaller --batch, --pool-iters or --target-bs.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=60_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--kmax", type=int, default=30, help="max walk depth for training states")
    ap.add_argument("--prune", choices=["face", "none"], default="face")
    ap.add_argument("--check-every", type=int, default=500, help="iterations between refresh checks")
    ap.add_argument("--refresh-loss", type=float, default=0.05, help="refresh target if window loss is below this")
    ap.add_argument("--max-period", type=int, default=2000, help="force a refresh after this many iterations")
    ap.add_argument("--pool-iters", type=int, default=100, help="iterations served by one generated state pool")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--arch", choices=["mlp", "wide"], default="mlp")
    ap.add_argument("--h1", type=int, default=5000, help="first layer of --arch wide")
    ap.add_argument("--hidden", type=int, default=0, help="default 1024 (mlp) or 1000 (wide)")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--target-bs", type=int, default=90_000, help="child states per target forward pass (VRAM)")
    ap.add_argument("--probe", action="store_true", help="measure speed and VRAM for these settings, then exit")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true", help="disable bf16 autocast on CUDA")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--exact-table", help="score_table_*.npz -> MAE against exact distance")
    ap.add_argument("--pause-at", type=int, default=0, help="save and exit cleanly at this iteration (LR schedule unchanged)")
    ap.add_argument("--resume", action="store_true", help="continue <name>_model.pt")
    ap.add_argument("--overwrite", action="store_true", help="start over even if <name>_model.pt exists")
    ap.add_argument("--name", default="ctg", help="output prefix: <name>_model.pt, _train.pt, _log.csv")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    dev = nets.pick_device(a.device)
    amp = dev.type == "cuda" and not a.no_amp
    torch.manual_seed(a.seed)
    hidden = a.hidden or (1000 if a.arch == "wide" else 1024)
    meta = {"kind": "cost_to_go", "arch": a.arch, "out_dim": 1, "hidden": hidden, "blocks": a.blocks}
    if a.arch == "wide":
        meta["h1"] = a.h1
    if a.probe:
        print(f"[cost_to_go] PROBE {a.arch}  device {dev}  amp={amp}  "
              f"params {nets.n_params(nets.build_model(meta)):,}  (no files written)")
        probe(a, meta, dev, amp)
        return

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck_path, tr_path, log_path = (out / f"{a.name}_{x}" for x in ("model.pt", "train.pt", "log.csv"))
    if ck_path.exists() and not (a.resume or a.overwrite):
        raise SystemExit(f"{ck_path} already exists. Use --name <new> for a separate run, "
                         f"--resume to continue it, or --overwrite to replace it.")
    if a.resume and not ck_path.exists():
        raise SystemExit(f"--resume: {ck_path} not found")

    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    start_iter, sched_start = 0, 0
    refreshes, gated, last_refresh = 0, 0, 0
    win_sum = win_n = 0.0
    if a.resume:
        want = meta
        model, meta = nets.load_model(ck_path, dev)
        diff = {k: (meta.get(k, "mlp" if k == "arch" else None), v) for k, v in want.items()
                if meta.get(k, "mlp" if k == "arch" else None) != v}
        if diff:
            raise SystemExit(f"--resume: {ck_path} has a different network than these flags (file, flags): {diff}")
        start_iter = int(meta.get("iters_done", 0))
        refreshes, gated = int(meta.get("refreshes", 0)), int(meta.get("refreshes_gated", 0))
        last_refresh = sched_start = start_iter
    else:
        model = nets.build_model(meta).to(dev)
    if start_iter >= a.iters:
        raise SystemExit(f"already at iteration {start_iter:,}; --iters is the TOTAL, so pass more than that")
    model.train()
    target = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    if a.resume:
        tr = torch.load(tr_path, map_location=dev, weights_only=False) if tr_path.exists() else None
        if tr is not None and tr["iter"] == start_iter:
            target.load_state_dict(tr["target"])
            opt.load_state_dict(tr["opt"])
            last_refresh, win_sum, win_n = tr["last_refresh"], tr["win_sum"], tr["win_n"]
            if tr["gen_device"] == dev.type:
                gen.set_state(tr["gen"].cpu())
            finished = start_iter >= tr["sched_end"]
            sched_start = start_iter if finished else tr["sched_start"]
            how = "full training state" + (", previous run was finished: LR schedule restarts" if finished else "")
        else:
            how = "weights only (no matching training state): fresh optimiser, LR schedule restarts"
        print(f"[cost_to_go] resumed {ck_path} at iter {start_iter:,} ({refreshes} refreshes so far), {how}")
    P = nets.perms_tensor(dev)
    solved_t = nets.solved_tensor(dev)
    print(f"[cost_to_go] {a.arch} -> {ck_path}  device {dev}  amp={amp}  batch {a.batch:,}  params {nets.n_params(model):,}  "
          f"walk depth 1..{a.kmax} (SYNTH, prune={a.prune})")
    print(f"              target refresh: check every {a.check_every}, refresh if loss < {a.refresh_loss} "
          f"or {a.max_period} iters since last")

    # ---- eval sets (fixed)
    ex_S = ex_d = None
    if a.exact_table:
        z = np.load(a.exact_table)
        d_all = np.argmax(z["counts"] > 0, axis=1)
        pick = rng.choice(len(d_all), size=min(len(d_all), 20000), replace=False)
        ex_S, ex_d = cc.unpack_states(z["packed"][pick]), d_all[pick]
        print(f"              exact-distance eval set: {len(ex_d):,} states, d in 0..{int(d_all.max())}")
    walk_ks = [k for k in WALK_EVAL_KS if k <= max(a.kmax, 30)]
    eval_rng = np.random.default_rng(12345)
    walk_sets = {k: cc.random_walk_states(1000, k, k, eval_rng, a.prune)[0] for k in walk_ks}

    log_rows = []
    if start_iter and log_path.exists():
        with open(log_path, newline="") as fh:
            log_rows = [r for r in csv.DictReader(fh) if int(r["iter"]) <= start_iter]

    def run_eval(it, loss_avg):
        model.eval()
        row = {"iter": it, "loss": round(loss_avg, 5), "lr": opt.param_groups[0]["lr"],
               "refreshes": refreshes, "refreshes_gated": gated, "last_refresh_iter": last_refresh,
               "secs": round(time.time() - t0, 1)}
        if ex_S is not None:
            J = np.clip(nets.predict(model, ex_S, dev)[:, 0], 0, None)
            row["MAE_vs_exact_d"] = round(float(np.abs(J - ex_d).mean()), 4)
            row["frac_round_eq_d"] = round(float((np.rint(J) == ex_d).mean()), 4)
            for d in range(int(ex_d.max()) + 1):
                m = ex_d == d
                row[f"J_mean_d{d}"] = round(float(J[m].mean()), 3) if m.any() else ""
        for k, S in walk_sets.items():
            row[f"J_mean_walk{k}"] = round(float(np.clip(nets.predict(model, S, dev)[:, 0], 0, None).mean()), 3)
        model.train()
        log_rows.append(row)
        with open(log_path, "w", newline="") as fh:
            keys = list(dict.fromkeys(k for r in log_rows for k in r))
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(log_rows)
        meta.update({"iters_done": it, "refreshes": refreshes, "refreshes_gated": gated, "batch": a.batch, "kmax_train": a.kmax, "prune": a.prune,
                     "trained_on": "SYNTH random-walk states, Bellman targets (DAVI)",
                     "last_eval": {k: v for k, v in row.items() if not k.startswith("J_mean")}})
        nets.atomic_save({"iter": it, "target": target.state_dict(), "opt": opt.state_dict(),
                          "last_refresh": last_refresh, "win_sum": win_sum, "win_n": win_n,
                          "sched_start": sched_start, "sched_end": a.iters,
                          "gen": gen.get_state(), "gen_device": dev.type}, tr_path)
        nets.save_model(ck_path, model, meta)
        msg = f"  [eval] iter {it:,}  refreshes {refreshes} ({gated} by loss gate)  loss {loss_avg:.4f}"
        if "MAE_vs_exact_d" in row:
            msg += f"  MAE vs exact d {row['MAE_vs_exact_d']:.3f}"
        msg += "  J(walk k): " + " ".join(f"{k}:{row[f'J_mean_walk{k}']:.1f}" for k in walk_ks if k in (1, 5, 10, 15, 20, 30) or k == walk_ks[-1])
        print(msg)

    t0 = time.time()
    model.train()
    pool, pool_pos = None, 0
    pr = nets.Progress(a.iters - start_iter, "DAVI")
    ev_sum = ev_n = 0.0
    stop = []

    def on_sigint(*_):                                             # finish the step, save, then exit
        if stop:
            raise KeyboardInterrupt
        stop.append(1)

    signal.signal(signal.SIGINT, on_sigint)
    try:
        for it in range(start_iter + 1, a.iters + 1):
            if pool is None or pool_pos + a.batch > len(pool):
                pool = S = None                                    # free the old pool before building the next
                pool, _, _ = nets.gpu_random_walk_states(a.batch * a.pool_iters, 1, a.kmax, gen, a.prune, dev)
                pool_pos = 0
            S = pool[pool_pos:pool_pos + a.batch]
            pool_pos += a.batch
            for grp in opt.param_groups:
                grp["lr"] = cosine_lr(it, sched_start, a.iters, a.lr, a.lr_min)
            lv, tgt = train_step(model, target, opt, S, P, solved_t, amp, a.target_bs)
            if not math.isfinite(lv):
                raise SystemExit(f"\nloss is {lv} at iter {it:,}: stopped, last checkpoint kept ({ck_path})")
            ev_sum += lv; ev_n += 1; win_sum += lv; win_n += 1
            if it % a.check_every == 0:
                hit = win_sum / max(win_n, 1) < a.refresh_loss
                if hit or it - last_refresh >= a.max_period:
                    target.load_state_dict(model.state_dict())     # includes BatchNorm running statistics
                    refreshes += 1
                    gated += hit
                    last_refresh = it
                win_sum = win_n = 0.0
            pr.step(note=f"loss {ev_sum / ev_n:.4f}  target {tgt.mean().item():.2f}  refresh #{refreshes}")
            if it == a.pause_at:
                stop.append(1)
            if it % a.eval_every == 0 or it == a.iters or stop:
                print()
                run_eval(it, ev_sum / max(ev_n, 1))
                ev_sum = ev_n = 0.0
            if stop and it < a.iters:
                print(f"[cost_to_go] stopped and saved at iter {it:,}. To continue: same command plus --resume")
                return
    except KeyboardInterrupt:
        print("\n[cost_to_go] stopped at once, nothing saved since the last eval. To continue: same command plus --resume")
        raise SystemExit(130)
    print(f"[cost_to_go] done: {ck_path}, {log_path}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
