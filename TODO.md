# TODO

State on 2026-12-24. Replaces `TODO_transfer.md`.

## 1. Where things stand

| Piece | State |
|---|---|
| Engine, REPL, 3D viewer, tests | done. 18/18 tests. Move tables derived from geometry; Python/JS parity verified |
| Entropy score $S(s)$ (`state_entropy.py`), front page | done 2026-12-23. Exact to $d=10$, proven range beyond (spec §10) |
| Exact score table $N_k(s)$, $k\le5$ | done. `results\score_table_face_k5.npz`, 621,649 states; distance counts match the published HTM values |
| Entropy curve | quick settings only (`-Quick`) |
| Depth model $P(k\mid s)$ | done 2026-12-24 (D2). $I(K;S)\ge1.78$ of 4.64 bits; KL to exact 0.0001 bits for $k\le5$ |
| State paths | done 2026-12-24 (E3). 50 paths, exact to $k=11$ |
| Cost-to-go $J(s)$ | **J5, wide** (`models\ctg_wide_model.pt`, 162k iterations): 98/100 with the small search. J4 (`ctg_model.pt`): 87/100 |
| Solver (BWAS) | portfolio `--lam 0.6,0.8`, N=10k, 20M-node cap: **100/100** on the seed-1 benchmark, mean 11.64 moves, 24.8 s per state |
| External reference | `compare_twophase.py` (Kociemba two-phase). **At about equal wall-clock (25 s): mean 11.64 vs 11.64, a tie.** Our excess sits at reduced length 16–20 |

Key numbers and tables are in `A_cube_spec.md` §9.6.

## 2. First on a new PC

- [ ] `.\setup.ps1` (ends with 18/18 and 13/13)
- [ ] Baseline on this GPU. A different GPU or driver can change floating-point results:
  `C:\venvs\cube\Scripts\python.exe solve.py --bench 100 --kmax 25 --N 10000 --max-nodes 20000000 --time-limit 300 --exact-table results\score_table_face_k5.npz --lam 0.6,0.8 --tag port_newpc`
  then `C:\venvs\cube\Scripts\python.exe compare_bench.py models\solve_bench_20261222_010201_port.csv <new file>`.
  Expect 100/100 and a mean around 11.64. Timings will differ.

## 3. Next work, in order

1. [ ] **Benchmarks:** `C:\venvs\cube\Scripts\python.exe run_benchmarks.py`. Hard scrambles (J4 against J5), then S5 and S6 in the genealogy.
2. [ ] **Full entropy curve:** `.\run_pipeline.ps1 -Only 4`, to compare $H(S_k)$ with $\log_2 V(k)$ (spec §10).
3. [ ] **Better lower bound on $d$ beyond 10.** The bracket's low end stops at 11, so deep states span about 42–65 bits. Training cannot fix this; pattern databases can prove larger values.
4. [ ] **What made J5 better?** Width, batch size and BatchNorm changed together. Only worth a night each if we want to publish the comparison.
   Don't set the $\lambda=0.8$ node cap to 8M: it gives back 13 of the 27 moves the portfolio saves (spec §9.4).
5. [ ] **2×2×2 as a full check.** Its state space is small enough to enumerate, so $d$, $S$ and $P(k\mid s)$ are all exact and every learned score can be compared with the truth. The sessions saved in `cube_2_by_2/states` can't be reused: all moves are `null` and every snapshot in a session is identical.
6. [ ] Photo input: test on real photos and record how many stickers are misread.
7. [ ] Open spec decisions (§7): QTM, prune policy, depth prior.

## Versions and records

- **Code:** git tags, not folders. `git tag -a v0.2 -m "..."` after a working state.
- **Models:** one genealogy ID per run (J5, D2, ...) and one file name per run (`--name`). Record the result in `ml_genealogy.json`, then run `make_site.py`.
- Write the test before the run and the lesson after it.

## 4. Hazards learned the hard way

- **Never paste terminal output back into PowerShell.** It runs every line; it silently re-ran a 79-min training once.
- PS 5.1 strips inner double quotes passed to `python -c` → use script files, not `-c` with `"`.
- One-word splat bug class: wrap split results in `@( )`.
- GitHub rejects files over 100 MB and warns above 50 MB. `*_train.pt` is ignored for that reason; so is every `.pt` except `models/ctg_model.pt`.
- Delta zips: always `Expand-Archive` + `Unblock-File`, then check a marker with `Select-String`.
- `cost_to_go.py` no longer overwrites an existing model unless given `--resume` or `--overwrite` (delta 7). `--resume` still updates the file in place → `Copy-Item` a backup first. Pipeline stage 6 now stops if `ctg_model.pt` exists.
- Benchmark outputs are now timestamped/tagged and comparisons include the timeout. Older files from before delta 4/6 don't follow this.
