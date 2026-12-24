# Machine learning genealogy

What each iteration changed, what it measured and what we learned.
Generated from `ml_genealogy.json` by `make_site.py`; edit the JSON, not this file.
All scrambles are synthetic (computer-generated).

## J: Solver network

Estimate how many moves a state is from solved, well enough to guide a search.

### J1: Fixed-timer training, 3k iterations

*superseded, 2026-12-18*

- **Changed:** First version: 1024-wide residual network, 8.7M parameters. Target network copied every 200 iterations, ready or not.
- **Measured:** Error on exact distances (0 to 5) was best at 0.31 after 1k iterations, then rose to 0.55–0.59.
- **Learned:** Copying the target before the network has caught up lets errors build on each other.

### J2: Loss-gated training, 60k iterations

*superseded, 2026-12-18, from J1*

- **Changed:** Target copied only when the loss is below 0.05, or after 2,000 iterations at the latest. Scrambles made on the GPU.
- **Measured:** Error 0.092. Mean prediction for 30-move scrambles 12.2. Solved 68 of 100 with search S1.
- **Learned:** The drift on easy states is gone. But the loss settles near 0.17, so in practice the 2,000-iteration limit triggers the copies, not the gate.
- **Evidence:** [`models/ctg_log.csv`](models/ctg_log.csv)

### J3: Resumed to 120k iterations

*superseded, 2026-12-18, from J2*

- **Changed:** Same network and settings. Learning rate restarted.
- **Measured:** Error 0.034. Mean prediction for 30-move scrambles 12.8.
- **Learned:** Easy states keep improving. Each learning-rate restart costs accuracy for a while (0.092 to 0.141) before it pays off.
- **Evidence:** [`models/ctg_log_120k.csv`](models/ctg_log_120k.csv)

### J4: Resumed to 400k iterations

*kept, 2026-12-19, from J3*

- **Changed:** Same network and settings. This is models/ctg_model.pt.
- **Measured:** Error 0.010. Mean prediction for 30-move scrambles 13.2, true value about 18. Solved 87 of 100 with search S1, the same scrambles as J2.
- **Learned:** The average prediction barely moved, yet 19 more cubes were solved. Search needs neighbouring states ranked correctly, not the right absolute number. Judge a network by solve rate, not by its average or its loss.
- **Evidence:** [`models/ctg_log.csv`](models/ctg_log.csv)

### J5: Wider network

*planned, from J4*

- **Changed:** 5000 then 1000 wide, batch normalisation, 14.7M parameters, batch 10,000, from scratch.
- **Test:** Same 100 scrambles with search S1. To beat: 68 solved at 60k iterations, 87 at the end.

## S: Search

Turn the network's estimates into short, checked solutions.

### S1: Small search

*superseded, 2026-12-19*

- **Changed:** Weighted A*, λ = 0.6, 1,000 states per step, at most 3M states.
- **Measured:** With J4: 87 of 100 solved, 1.5 s per cube.
- **Learned:** Fast, and still the best yardstick for comparing networks, because it leaves room to fail.

### S2: Large search

*superseded, 2026-12-19, from S1*

- **Changed:** 10,000 states per step, at most 20M states.
- **Measured:** 100 of 100 solved, mean 11.91 moves, 6.0 s per cube. Longer than Kociemba two-phase (5 s) on 18 of 100.
- **Learned:** The 13 failures came from too small a search, not from a useless network.
- **Evidence:** [`models/solve_bench_20261221_191705_big.csv`](models/solve_bench_20261221_191705_big.csv)

### S3: λ = 0.8

*superseded, 2026-12-21, from S2*

- **Changed:** Path length counts for more, so the search is less greedy.
- **Measured:** 91 of 100 solved. On those 91: shorter than S2 on 15, never longer.
- **Learned:** Better solutions, but it runs out of room on deep cubes. Neither weight wins alone.
- **Evidence:** [`models/solve_bench_20261221_232112_lam08.csv`](models/solve_bench_20261221_232112_lam08.csv)

### S4: Both weights, keep the shorter

*kept, 2026-12-22, from S3*

- **Changed:** Run λ = 0.6, then 0.8.
- **Measured:** 100 of 100 solved, mean 11.64 moves, 24.8 s per cube. Ties Kociemba two-phase at 25 s (11.64).
- **Learned:** Four times the time buys 27 fewer moves over 100 cubes. Capping λ = 0.8 at 8M states would give 13 of them back.
- **Evidence:** [`models/solve_bench_20261222_010201_port.csv`](models/solve_bench_20261222_010201_port.csv)

### S5: Exact endgame

*planned, 2026-12-23, from S4*

- **Changed:** Finish from the exact table as soon as a state within 5 moves is reached.
- **Test:** Same 100 scrambles as S4. Expect 100 solved, about the same length, 5 to 10 minutes less in total.

## D: Scramble-length model

Given a state, estimate how many random moves made it.

### D1: Quick run on a fixed dataset

*superseded, 2026-12-18*

- **Changed:** 20,000 synthetic scrambles of 1 to 12 moves, 3 passes.
- **Measured:** A state reveals at least 1.02 of 3.56 bits about its scramble length. 1.01 bits away from the exact answer on short scrambles.
- **Learned:** Far too little training to say anything about cubes. It only showed that the code runs.

### D2: Fresh scrambles, full run

*planned, from D1*

- **Changed:** New synthetic scrambles in every batch, 1 to 25 moves, 246M in total.
- **Test:** Gap to the exact answer on short scrambles, against 1.01 bits for D1.

## E: Entropy score

One number for how solved a state is.

### E1: Entropy of the scramble length

*kept, 2026-12-18*

- **Changed:** First idea was 'the entropy of a state'. Replaced by H(K|s): how unsure we are about the number of random moves behind it.
- **Measured:** Exact for states up to 5 moves from solved (621,649 states).
- **Learned:** A single state has no entropy. It needs a set of possibilities, and the choice of set is the definition.
- **Evidence:** [`results/score_table_face_k5.npz`](results/score_table_face_k5.npz)

### E2: Entropy of the distance ball

*kept, 2026-12-23, from E1*

- **Changed:** S = log2 of the number of states at most as far from solved. Distance is proven, never predicted.
- **Measured:** Exact up to 10 moves. About 3.7 bits per move up to 16 moves, then flat at 65.23.
- **Learned:** It ranks states exactly as distance does; what it adds is the scale. Beyond 10 moves the range is wide, because the proven low end stops at 11.
- **Evidence:** [`state_entropy.py`](state_entropy.py)
