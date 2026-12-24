"""
compare_bench.py -- state-by-state diff of two solve.py benchmark files (same seed, same states).

  python compare_bench.py models\\solve_bench_A.csv models\\solve_bench_B.csv

Prints solved counts, mean length, total time and nodes for A and B, then every state where the
solution length or the solved flag differs. Stops if the two files hold different states.
"""
import csv
import sys


def load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    A, B = load(sys.argv[1]), load(sys.argv[2])
    if [r["facelets"] for r in A] != [r["facelets"] for r in B]:
        raise SystemExit("the two files hold different states (seed, --bench, --kmin or --kmax differ): not comparable")
    print(f"[compare] {len(A)} identical start states")
    both = [i for i in range(len(A)) if A[i]["solved"] == B[i]["solved"] == "1"]
    for name, R in (("A", A), ("B", B)):
        ln = [int(R[i]["sol_len"]) for i in both]
        print(f"  {name}: solved {sum(r['solved'] == '1' for r in R)}/{len(R)}   "
              f"mean length {sum(ln) / max(len(ln), 1):.3f} (states both solved: {len(both)})   "
              f"time {sum(float(r['secs']) for r in R) / 60:.1f} min   nodes {sum(int(r['nodes']) for r in R) / 1e6:.1f}M")
    d = {i: int(B[i]["sol_len"]) - int(A[i]["sol_len"]) for i in both}
    print(f"  B shorter on {sum(v < 0 for v in d.values())}, equal on {sum(v == 0 for v in d.values())}, "
          f"longer on {sum(v > 0 for v in d.values())}   net moves B - A: {sum(d.values()):+d}")
    same = sum(A[i].get("solution") == B[i].get("solution") for i in range(len(A)))
    print(f"  identical move sequences: {same}/{len(A)}")
    rows = [i for i in range(len(A)) if d.get(i, 0) != 0 or A[i]["solved"] != B[i]["solved"]]
    if rows:
        print("     i  reduced  len A  len B")
        for i in rows:
            print(f"  {A[i]['i']:>4}  {A[i]['reduced_len']:>7}  {A[i]['sol_len'] or 'fail':>5}  {B[i]['sol_len'] or 'fail':>5}")


if __name__ == "__main__":
    main()
