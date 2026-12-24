"""
run_benchmarks.py -- the next four benchmarks, in order. Safe to stop and re-run: finished ones are skipped.

  C:\\venvs\\cube\\Scripts\\python.exe run_benchmarks.py

  hard_J4, hard_J5   100 SYNTH scrambles of 30-40 moves (seed 2), small search: old network against new
  port_eg            the old 100 scrambles, J4, large search with both weights + exact endgame   (genealogy S5)
  port_J5            the same with J5                                                            (genealogy S6)
Then it prints the comparisons and rebuilds the pages. Compare work by nodes, not time, when the old file came
from another PC.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = "results/score_table_face_k5.npz"
J4, J5 = "models/ctg_model.pt", "models/ctg_wide_model.pt"
HARD = ["--bench", 100, "--kmin", 30, "--kmax", 40, "--seed", 2]
PORT = ["--bench", 100, "--kmax", 25, "--N", 10000, "--max-nodes", 20000000, "--time-limit", 300, "--lam", "0.6,0.8", "--endgame"]
STEPS = [("hard_J4", J4, HARD), ("hard_J5", J5, HARD), ("port_eg", J4, PORT), ("port_J5", J5, PORT)]
OLD_PORT = "models/solve_bench_20261222_010201_port.csv"


def finished(tag, n=100):
    """Newest complete result for this tag, or None."""
    for m in sorted((HERE / "models").glob(f"solve_bench_*_{tag}_meta.json"), reverse=True):
        c = m.with_name(m.name.replace("_meta.json", ".csv"))
        if c.exists() and sum(1 for _ in open(c)) - 1 >= json.loads(m.read_text())["bench"]:
            return str(c.relative_to(HERE))
    return None


def call(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=HERE).returncode


def main():
    for p in (J4, J5, TABLE):
        if not (HERE / p).exists():
            raise SystemExit(f"{p} not found")
    for i, (tag, model, flags) in enumerate(STEPS, 1):
        if finished(tag):
            print(f"[{i}/{len(STEPS)}] {tag}: already done, skipped")
            continue
        print(f"\n{'=' * 78}\n[{i}/{len(STEPS)}] {time.strftime('%H:%M')}  {tag}\n{'=' * 78}", flush=True)
        rc = call("solve.py", "--model", model, *flags, "--exact-table", TABLE, "--tag", tag)
        if rc or not finished(tag):
            raise SystemExit(f"\nstopped during {tag}. Run the same command again: finished benchmarks are kept.")
    f = {t: finished(t) for t, _, _ in STEPS}
    for title, a, b in (("HARD SCRAMBLES: A = J4, B = J5", f["hard_J4"], f["hard_J5"]),
                        ("ENDGAME: A = without (desktop file, compare nodes not time), B = with", OLD_PORT, f["port_eg"]),
                        ("LARGE SEARCH: A = J4, B = J5", f["port_eg"], f["port_J5"])):
        print(f"\n--- {title}", flush=True)
        call("compare_bench.py", a, b)
    call("make_site.py")
    print("\n[benchmarks] ALL DONE. Send everything from the first '---' line down.")


if __name__ == "__main__":
    main()
