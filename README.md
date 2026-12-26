# cube_tracker

How solved is a Rubik's cube? This project follows the path of states a 3×3×3 cube moves through and scores each state in bits of entropy. Start with the front page: open `index.html`.

1. **Interactive cube:** a 3D page (`cube3d.html`) and a terminal version (`cube_repl.py`).
2. **State scoring:** the entropy score $S(s)=\log_2\#\{s' : d(s')\le d(s)\}$, exact for any cube; plus a learned posterior $P(k\mid s)$ over scramble length.
3. **Learned solver:** a cost-to-go network $J(s)$ trained by approximate value iteration (the DeepCubeA method), used by a batch weighted A\* search. Every solution is replayed and checked.

Definitions, conventions and full results are in [`A_cube_spec.md`](A_cube_spec.md). What each model iteration taught us is in [`ML_GENEALOGY.md`](ML_GENEALOGY.md). Open work is in [`TODO.md`](TODO.md).

> **SYNTHETIC DATA.** All training and benchmark states are generated random scrambles from solved. No recorded human solves are used.

## Results so far

Same 100 scrambles throughout (seed 1, 1–25 random moves), RTX 4070 SUPER, 400k-iteration $J$, $N=10^4$, 20M-node cap.

| Solver | Solved | Mean moves | Mean time per state |
|---|---|---|---|
| Learned, $\lambda=0.6$ | 100/100 | 11.91 | 6.0 s |
| Learned, best of $\lambda=0.6,\ 0.8$ | 100/100 | 11.64 | 24.8 s |
| Kociemba two-phase, 25 s limit | 100/100 | 11.64 | 25 s |

**Wide network** (laptop RTX 4080, same scrambles): 100/100 solved, mean 11.57 moves, 17.1 s per state with both weights and the exact endgame. On 100 harder scrambles (30–40 moves) with a small search ($N=10^3$, 3M nodes) it solves 95; the older network solves 74.

**Exact distance and entropy:** `optimal.py` finds the proven shortest solution of any cube on the CPU, using a 2.2 GB table it builds once. Along 50 random scrambles the entropy rises about 3.7 bits per move for 16 moves and reaches 64.55 bits at 25 moves; a random cube averages 64.57.

- Solutions are valid but **not guaranteed optimal**. 41 of the 100 are at most 10 moves away, where the exact distance can be computed; all 41 were solved in the fewest possible moves.
- This compares equal wall-clock time, not equal compute (GPU against CPU).
- Known weakness: $J$ levels off near 13 on deep scrambles, where the true distance is about 18. It still ranks states well enough to solve them.

## Setup (Windows, PowerShell)

Needs Python 3.10+. Creates the venv `C:\venvs\cube`, installs the packages and runs both test files.

```powershell
Get-ChildItem -Recurse -File | Unblock-File
.\setup.ps1          # NVIDIA GPU
.\setup.ps1 -Cpu     # no NVIDIA GPU: works, but slowly
```

## Use

```powershell
$py = "C:\venvs\cube\Scripts\python.exe"
start .\index.html                       # front page (needs internet for three.js)
start .\cube3d.html                      # cube lab: 3D cube, ring map, photo input
.\start_lab.bat                          # cube lab with the trained solver (or double-click it)
& $py app.py --lan                       # also open them on your phone (same Wi-Fi, no password)
& $py train_overnight.py --hours 10      # all open training runs, unattended
& $py cube_repl.py                       # terminal cube; try: s 12, score, solve
& $py state_entropy.py --moves "R U F2 D' L B2 U R'"      # entropy at every step of a path
& $py optimal.py --moves "R U F2 D' L B2 U R' D2 F L2"   # proven shortest solution and exact entropy
& $py solve.py --moves "R U F2 D' L B2 U R'" --exact-table results\score_table_face_k5.npz --endgame
.\run_pipeline.ps1 -Only 3               # one pipeline stage (1-9, listed in the script)
```

## Files

| File | Role |
|---|---|
| `cube_core.py` | engine: moves derived from geometry, tracker, legality, features |
| `app.py`, `start_lab.bat` | local server: the pages plus the trained solver; the .bat starts it with a double-click |
| `train_overnight.py` | runs the open training steps in order; resumes where it stopped |
| `optimal.py` | proven shortest distance, exact entropy, number of shortest solutions |
| `exact_paths.py` | runs it on the scored paths and on the hard benchmark; resumes where it stopped |
| `run_benchmarks.py` | the next four benchmarks in order; resumes where it stopped |
| `cube_repl.py`, `cube3d.html` | terminal cube; cube lab (`make_viewer.py` builds it from `cube3d_template.html`) |
| `score_exact.py`, `entropy_walk.py` | exact score table, entropy curve |
| `state_entropy.py` | entropy score for a state, a path, or many random paths |
| `index.html` | front page; `make_site.py` rebuilds it from the results and `project_log.json` |
| `genealogy.html`, `ML_GENEALOGY.md` | machine learning genealogy, built by `make_site.py` from `ml_genealogy.json` |
| `make_dataset.py`, `depth_model.py` | SYNTH dataset, depth model $P(k\mid s)$ |
| `nets.py`, `cost_to_go.py` | networks, training of $J(s)$ |
| `solve.py` | solver and benchmark |
| `compare_twophase.py`, `compare_bench.py` | comparison with Kociemba two-phase; diff of two benchmark files |
| `test_cube_core.py`, `test_solver.py` | 18 engine tests, 13 solver, score and trainer tests |
| `models/` | trained $J$ (`ctg_wide_model.pt`, the best; `ctg_model.pt`, the older one), training logs, benchmark results |
| `results/` | exact score table ($d\le5$); entropy curve (quick settings only) |

Not tracked, rebuilt when needed: `data/` (including the 2.2 GB table of `optimal.py`), `twophase/` (about 10 min on the first `compare_twophase.py` run), and all other `.pt` files.

Credits: [`CREDITS.md`](CREDITS.md).
