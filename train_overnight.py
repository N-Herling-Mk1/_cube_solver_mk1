"""
train_overnight.py -- the open training runs, unattended, in order. Safe to stop and re-run: finished steps are skipped.

  C:\\venvs\\cube\\Scripts\\python.exe train_overnight.py --hours 10

  1  D2  scramble-length model on fresh SYNTH walks
  2      50 random paths scored (SYNTH), page rebuilt
  3  J5  speed test of the wide network, then --iters chosen to fit --hours (written to models/ctg_wide_plan.json)
  4  J5  train to 60k iterations, benchmark (to beat: 68 of 100)
  5  J5  train to the end, benchmark (to beat: 87 of 100), page rebuilt
--hours covers step 3 to 5. Ctrl-C during training saves; run the same command again to continue.
"""
import argparse
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = "results/score_table_face_k5.npz"
CHECK = 60_000


def run(title, *args, capture=False):
    print(f"\n{'=' * 78}\n[{time.strftime('%H:%M')}] {title}\n  python {' '.join(map(str, args))}\n{'=' * 78}", flush=True)
    # Ctrl-C reaches the child directly; the parent must ignore it, or subprocess would kill the child mid-save
    old = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        r = subprocess.run([sys.executable, *map(str, args)], cwd=HERE, text=True, stdout=subprocess.PIPE if capture else None)
    finally:
        signal.signal(signal.SIGINT, old)
    if capture:
        print(r.stdout.replace("\r", "\n").strip().split("probe")[-1])
    if r.returncode:
        raise SystemExit(f"\nSTOPPED: '{title}' ended with code {r.returncode}. Fix it or send the output, then run this script again.")
    return r.stdout


def meta(path):
    p = HERE / path
    if not p.exists():
        return {}
    import torch
    return torch.load(p, map_location="cpu", weights_only=False)["meta"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=10, help="time for the wide network")
    ap.add_argument("--batch", type=int, default=10_000)
    ap.add_argument("--skip-depth", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only show what would run")
    a = ap.parse_args()
    d2 = str(meta("models/depth_model.pt").get("data", "")).startswith("stream 60000")
    paths = list((HERE / "results" / "paths").glob("*_overnight_summary.csv"))
    plan_p = HERE / "models" / "ctg_wide_plan.json"
    plan = json.loads(plan_p.read_text()) if plan_p.exists() else None
    done = meta("models/ctg_wide_model.pt").get("iters_done", 0)
    print(f"[overnight] D2 {'done' if d2 else 'to do'}   paths {'done' if paths else 'to do'}   "
          f"J5 at {done:,}" + (f" of {plan['iters']:,}" if plan else " (not planned yet)"))
    if a.dry_run:
        return
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU visible to PyTorch: run .\\install_torch.ps1 first")
    print(f"[overnight] GPU: {torch.cuda.get_device_name(0)}. Keep the laptop plugged in with sleep turned off.")
    if not d2 and not a.skip_depth:
        run("D2: scramble-length model", "depth_model.py", "--stream-iters", 60000, "--batch", 4096, "--exact-table", TABLE)
    if not paths:
        run("state paths", "state_entropy.py", "--paths", 50, "--kmax", 25, "--solve", "--tag", "overnight")
        run("page", "make_site.py")
    wide = ["cost_to_go.py", "--arch", "wide", "--name", "ctg_wide"]
    if plan is None:
        out = run("J5: speed test", *wide, "--batch", a.batch, "--probe", capture=True)
        ips = float(re.search(r": ([\d.]+) iterations/s", out).group(1))
        iters = int(ips * a.hours * 3600 * 0.93 // 2000 * 2000)           # 7% for evals and benchmarks
        if iters < 2 * CHECK:
            raise SystemExit(f"{a.hours:g} h is only {iters:,} iterations at {ips:.1f}/s; give at least {2 * CHECK / ips / 3600 / 0.93:.0f} --hours")
        plan = {"iters": iters, "batch": a.batch, "iters_per_s": ips}
        plan_p.write_text(json.dumps(plan, indent=2))
        print(f"[overnight] plan: {iters:,} iterations at {ips:.1f}/s, about {iters / ips / 3600:.1f} h")
    wide += ["--batch", plan["batch"], "--iters", plan["iters"], "--exact-table", TABLE]
    bench = ["solve.py", "--model", "models/ctg_wide_model.pt", "--bench", 100, "--kmax", 25, "--exact-table", TABLE, "--tag"]
    for goal, tag, beat in ((CHECK, "wide_60k", 68), (plan["iters"], "wide_final", 87)):
        done = meta("models/ctg_wide_model.pt").get("iters_done", 0)
        if done < goal:
            run(f"J5: train to {goal:,}", *wide, *(["--pause-at", goal] if goal < plan["iters"] else []), *(["--resume"] if done else []))
            done = meta("models/ctg_wide_model.pt").get("iters_done", 0)
            if done < goal:
                print(f"\n[overnight] stopped by you at {done:,}. Same command continues.")
                return
        if done == goal and not list((HERE / "models").glob(f"solve_bench_*_{tag}.csv")):
            run(f"J5 benchmark at {goal:,} (to beat: {beat} of 100)", *bench, tag)
    run("page", "make_site.py")
    print("\n[overnight] ALL DONE. Send the two J5 benchmark summaries and the D2 table.")


if __name__ == "__main__":
    main()
