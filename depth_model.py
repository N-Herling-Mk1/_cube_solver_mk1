"""
depth_model.py -- learned depth posterior P(k|s): the score for deep states (spec section 9.2).

Trains a residual MLP classifier state -> scramble depth k on a make_dataset.py samples file
(SYNTH). Uniform depth sampling in the dataset means the softmax estimates P(k|s).

  python depth_model.py --data data/cube_SYNTH_samples_k1-25_n200000_seed0.npz
  python depth_model.py --data ... --exact-table results/score_table_face_k5.npz --epochs 30

Streaming mode (recommended for the full model): no dataset file. Every batch is a fresh set of SYNTH
walks made on the GPU, so the model cannot memorise a fixed sample. Validation and test states are
drawn once, from separate seeds.
  python depth_model.py --stream-iters 60000 --batch 4096 --exact-table results/score_table_face_k5.npz

Outputs (in --out, default models/):
  depth_model.pt               weights + meta
  depth_model_eval.csv         per true depth k (TEST split): n, acc, acc+-1, mean k_hat, mean H(K|s), mean CE
  depth_model_log.csv          per epoch: train/val cross-entropy (bits), val accuracy
Printed summary: I(K;S) >= H(K) - CE_test  (a lower bound, in bits), and the exact-table KL check.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import cube_core as cc
import nets

LN2 = math.log(2)


def evaluate(model, X, y, device, bs=16384):
    """Returns per-row: log-probs (n, C) as numpy."""
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(X), bs):
            xb = torch.from_numpy(X[a:a + bs]).to(device)
            out.append(F.log_softmax(model(xb).float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="make_dataset.py samples .npz")
    ap.add_argument("--stream-iters", type=int, default=0, help="train on fresh walks for this many batches (no --data)")
    ap.add_argument("--kmin", type=int, default=1, help="streaming only")
    ap.add_argument("--kmax", type=int, default=25, help="streaming only")
    ap.add_argument("--eval-every", type=int, default=3000, help="streaming only: iterations per validation")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exact-table", help="score_table_*.npz for the exact KL check")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = nets.pick_device(a.device)
    if bool(a.data) == bool(a.stream_iters):
        raise SystemExit("give either --data FILE or --stream-iters N")
    if a.stream_iters:
        train = stream_train(a, dev)
    else:
        train = dataset_train(a, dev)
    model, Xte, yte, kmin, kmax, best_val, log_rows, t0 = train
    report(a, dev, model, Xte, yte, kmin, kmax, best_val, log_rows, t0)


def stream_train(a, dev):
    """Fresh SYNTH walks every step (same walk as make_dataset: depth ~ U{kmin..kmax}, prune=face)."""
    kmin, kmax = a.kmin, a.kmax
    C = kmax - kmin + 1
    held = {}
    for name, n, seed in (("val", 50_000, 1_000_001), ("test", 100_000, 1_000_002)):
        X, d, _ = cc.random_walk_states(n, kmin, kmax, np.random.default_rng(seed))
        held[name] = (X, d.astype(np.int64) - kmin)
    amp = dev.type == "cuda"
    model = nets.ResMLP(C, a.hidden, a.blocks).to(dev)
    print(f"[depth_model] STREAMING: SYNTH random walks, depth {kmin}..{kmax} ({C} classes)  device {dev}  amp={amp}")
    print(f"              {a.stream_iters:,} batches x {a.batch:,} = {a.stream_iters * a.batch / 1e6:.0f}M fresh states   "
          f"held out: val {len(held['val'][0]):,}, test {len(held['test'][0]):,}   params {nets.n_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.stream_iters)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pr = nets.Progress(a.stream_iters, "depth")
    log_rows, best_val, best_state, t0 = [], float("inf"), None, time.time()
    tot = n = pos = 0
    pool, per_pool = None, 100
    for it in range(1, a.stream_iters + 1):
        if pool is None or pos == per_pool:
            pool = None
            pool = nets.gpu_random_walk_states(a.batch * per_pool, kmin, kmax, gen, "face", dev)
            pos = 0
        sl = slice(pos * a.batch, (pos + 1) * a.batch)
        pos += 1
        model.train()
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            out = model(pool[0][sl])
        loss = F.cross_entropy(out.float(), pool[1][sl] - kmin)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
        n += 1
        pr.step(note=f"train CE {tot / n / LN2:.4f} bits")
        if it % a.eval_every == 0 or it == a.stream_iters:
            Xv, yv = held["val"]
            lp = evaluate(model, Xv, yv, dev)
            val_ce = float(-lp[np.arange(len(yv)), yv].mean() / LN2)
            log_rows.append({"iter": it, "train_CE_bits": tot / n / LN2, "val_CE_bits": val_ce,
                             "val_acc": float((lp.argmax(1) == yv).mean()), "secs": round(time.time() - t0, 1)})
            print(f"\n  iter {it:,}  train CE {tot / n / LN2:.4f}  val CE {val_ce:.4f} bits  "
                  f"val acc {log_rows[-1]['val_acc']:.4f}")
            tot = n = 0
            if val_ce < best_val:
                best_val = val_ce
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, *held["test"], kmin, kmax, best_val, log_rows, t0


def dataset_train(a, dev):
    z = np.load(a.data)
    print(f"[depth_model] data: {a.data}")
    print(f"              origin: {z['DATA_ORIGIN']}")
    X, depth, split = z["facelets"], z["depth"].astype(np.int64), z["split"]
    kmin, kmax = int(depth.min()), int(depth.max())
    C = kmax - kmin + 1
    y = depth - kmin
    tr, va, te = (split == 0), (split == 1), (split == 2)
    print(f"              rows {len(X):,}  train/val/test {tr.sum():,}/{va.sum():,}/{te.sum():,}  "
          f"depth classes {kmin}..{kmax} ({C})  device {dev}")

    model = nets.ResMLP(C, a.hidden, a.blocks).to(dev)
    print(f"              ResMLP hidden={a.hidden} blocks={a.blocks}  params={nets.n_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(tr.sum() / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch)

    Xtr = torch.from_numpy(X[tr]).to(dev)
    ytr = torch.from_numpy(y[tr]).to(dev)
    Xva, yva = X[va], y[va]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_rows = []
    best_val, best_state = float("inf"), None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        pr = nets.Progress(steps_per_epoch, f"epoch {ep}/{a.epochs}")
        tot, n = 0.0, 0
        for b in range(steps_per_epoch):
            idx = perm[b * a.batch:(b + 1) * a.batch]
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            n += len(idx)
            pr.step(note=f"train CE {tot / n / LN2:.4f} bits")
        lp = evaluate(model, Xva, yva, dev)
        val_ce = float(-lp[np.arange(len(yva)), yva].mean() / LN2)
        val_acc = float((lp.argmax(1) == yva).mean())
        log_rows.append({"epoch": ep, "train_CE_bits": tot / n / LN2, "val_CE_bits": val_ce, "val_acc": val_acc,
                         "secs": round(time.time() - t0, 1)})
        print(f"  epoch {ep:3d}  train CE {tot / n / LN2:.4f}  val CE {val_ce:.4f} bits  val acc {val_acc:.4f}")
        if val_ce < best_val:
            best_val = val_ce
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    return model, X[te], y[te], kmin, kmax, best_val, log_rows, t0


def report(a, dev, model, Xte, yte, kmin, kmax, best_val, log_rows, t0):
    # ---------------- test evaluation (per true depth)
    C = kmax - kmin + 1
    out = Path(a.out)
    lp = evaluate(model, Xte, yte, dev)
    P = np.exp(lp)
    ks = np.arange(kmin, kmax + 1)
    k_hat = P @ ks
    H_post = -(P * lp).sum(1) / LN2
    ce = -lp[np.arange(len(yte)), yte] / LN2
    pred = lp.argmax(1)
    rows = []
    for c in range(C):
        m = yte == c
        if not m.any():
            continue
        rows.append({"k": c + kmin, "n": int(m.sum()),
                     "acc": float((pred[m] == c).mean()), "acc_pm1": float((np.abs(pred[m] - c) <= 1).mean()),
                     "mean_k_hat": float(k_hat[m].mean()), "mean_H_post_bits": float(H_post[m].mean()),
                     "mean_CE_bits": float(ce[m].mean())})
    pk = np.bincount(yte, minlength=C) / len(yte)
    H_K = float(-(pk[pk > 0] * np.log2(pk[pk > 0])).sum())
    CE_test = float(ce.mean())
    print("\n  TEST " + ("(independent SYNTH walks)" if a.stream_iters else "(split by state hash)"))
    print("   k      n     acc   acc+-1   E[k|s]   H(K|s) bits")
    for r in rows:
        print(f"  {r['k']:2d} {r['n']:7,}  {r['acc']:.3f}   {r['acc_pm1']:.3f}   {r['mean_k_hat']:6.2f}   "
              f"{r['mean_H_post_bits']:.3f}")
    print(f"\n  H(K) = {H_K:.4f} bits   CE_test = {CE_test:.4f} bits   "
          f"=>  I(K;S) >= {H_K - CE_test:.4f} bits  (lower bound; vacuous if <= 0)")

    # ---------------- exact-table check (conditioned on k <= K)
    kl_msg = "skipped (no --exact-table)"
    if a.exact_table:
        from score_exact import ExactScore
        es = ExactScore(a.exact_table)
        K = min(es.kmax, kmax)
        sel = np.nonzero((yte + kmin) <= K)[0]
        kls = []
        cols = np.arange(kmin, K + 1) - kmin
        for i in sel:
            N = es.lookup(Xte[i])
            if N is None:
                continue
            Lx = (N / es.n_paths)[kmin:K + 1]
            if Lx.sum() <= 0:
                continue
            p_ex = Lx / Lx.sum()
            p_md = P[i, cols]
            p_md = p_md / p_md.sum()
            nz = p_ex > 0
            kls.append(float((p_ex[nz] * np.log2(p_ex[nz] / np.maximum(p_md[nz], 1e-12))).sum()))
        if kls:
            kl_msg = (f"mean KL(exact || model), conditioned on k<={K}: {np.mean(kls):.4f} bits "
                      f"(median {np.median(kls):.4f}, n={len(kls):,})")
        print("  " + kl_msg)

    meta = {"kind": "depth_classifier", "out_dim": C, "hidden": a.hidden, "blocks": a.blocks,
            "kmin": kmin, "kmax": kmax, "data": f"stream {a.stream_iters} x {a.batch}" if a.stream_iters else str(a.data), "best_val_CE_bits": best_val,
            "H_K_bits": H_K, "CE_test_bits": CE_test, "I_KS_lower_bound_bits": H_K - CE_test,
            "exact_check": kl_msg, "trained_on": "SYNTH random-walk scrambles"}
    nets.save_model(out / "depth_model.pt", model, meta)
    for name, data in (("depth_model_eval.csv", rows), ("depth_model_log.csv", log_rows)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    print(f"\n[depth_model] saved {out / 'depth_model.pt'}, depth_model_eval.csv, depth_model_log.csv "
          f"({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
