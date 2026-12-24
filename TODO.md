# TODO

State on 2026-12-23. Replaces `TODO_transfer.md`.

## 1. Where things stand

| Piece | State |
|---|---|
| Engine, REPL, 3D viewer, tests | done. 18/18 tests. Move tables derived from geometry; Python/JS parity verified |
| Exact score table $N_k(s)$, $k\le5$ | done. `results\score_table_face_k5.npz`, 621,649 states; distance counts match the published HTM values |
| Entropy curve | quick settings only (`-Quick`) |
| Dataset + depth model $P(k\mid s)$ | **quick only** (20k rows, $k\le12$, 3 epochs). Full run never done |
| Cost-to-go $J(s)$ | 400k DAVI iterations (`models\ctg_model.pt`). Error vs exact $d$ (for $d\le5$) is 0.010. **Plateau:** $J$(walk 30) ≈ 13.2 where the true value is ~18 |
| Solver (BWAS) | portfolio `--lam 0.6,0.8`, N=10k, 20M-node cap: **100/100** on the seed-1 benchmark, mean 11.64 moves, 24.8 s per state |
| External reference | `compare_twophase.py` (Kociemba two-phase). **At about equal wall-clock (25 s): mean 11.64 vs 11.64, a tie.** Our excess sits at reduced length 16–20 |

Key numbers and tables are in `A_cube_spec.md` §9.6.

## 2. First on a new PC

- [ ] `.\setup.ps1` (ends with 18/18 and 9/9)
- [ ] Baseline on this GPU. A different GPU or driver can change floating-point results:
  `C:\venvs\cube\Scripts\python.exe solve.py --bench 100 --kmax 25 --N 10000 --max-nodes 20000000 --time-limit 300 --exact-table results\score_table_face_k5.npz --lam 0.6,0.8 --tag port_newpc`
  then `C:\venvs\cube\Scripts\python.exe compare_bench.py models\solve_bench_20261222_010201_port.csv <new file>`.
  Expect 100/100 and a mean around 11.64. Timings will differ.

## 3. Next work, in order

1. [ ] **Score side, full size** (minutes, no code):
   `.\run_pipeline.ps1 -Only 3` (200k dataset) then `.\run_pipeline.ps1 -Only 5` (depth model, `--epochs 20`; raise to 60 if the per-depth table looks flat). Also `-Only 4` for the full entropy curve.
2. [ ] **Exact endgame, measure it** (code done). The baseline command from §2 plus `--endgame`, with `--tag port_eg`, then `compare_bench.py` against the new baseline.
3. [ ] **Wide $J$ network** (code done).
   - Speed and VRAM first (about a minute, writes nothing): `C:\venvs\cube\Scripts\python.exe cost_to_go.py --arch wide --batch 10000 --iters 300000 --probe`
   - Train: `C:\venvs\cube\Scripts\python.exe cost_to_go.py --arch wide --batch 10000 --iters 300000 --name ctg_wide --exact-table results\score_table_face_k5.npz`. Set `--iters` from the probe. On a laptop: mains power, sleep off.
   - Ctrl-C saves. Continue with the same command plus `--resume`.
   - **Check at about 60k iterations.** Once its values had built up, the 1024 network stayed at a loss of about 0.16–0.18 (0.169 at 60k, $J$(walk 30) = 12.2). If the wide one is also at 0.16 or higher, width is not the limit: stop there. If it is clearly lower (around 0.10 or below), let it finish.
   - Benchmark: the §2 command plus `--endgame --model models\ctg_wide_model.pt --tag wide`
4. [x] **Per-weight node cap** (code done: `--max-nodes 20000000,12000000`). **Don't use 8M:** it gives back 13 of the 27 moves the portfolio saves. Table in spec §9.4. Decide again after the endgame and wide-network runs.
5. [ ] **Score readout in the 3D page:** needs a local Flask server (Stage D).
6. [ ] Open spec decisions (§7): QTM, prune policy, depth prior, macrostate entropy $S_B$.

## 4. Hazards learned the hard way

- **Never paste terminal output back into PowerShell.** It runs every line; it silently re-ran a 79-min training once.
- PS 5.1 strips inner double quotes passed to `python -c` → use script files, not `-c` with `"`.
- One-word splat bug class: wrap split results in `@( )`.
- GitHub rejects files over 100 MB and warns above 50 MB. `*_train.pt` is ignored for that reason; so is every `.pt` except `models/ctg_model.pt`.
- Delta zips: always `Expand-Archive` + `Unblock-File`, then check a marker with `Select-String`.
- `cost_to_go.py` no longer overwrites an existing model unless given `--resume` or `--overwrite` (delta 7). `--resume` still updates the file in place → `Copy-Item` a backup first. Pipeline stage 6 now stops if `ctg_model.pt` exists.
- Benchmark outputs are now timestamped/tagged and comparisons include the timeout. Older files from before delta 4/6 don't follow this.
