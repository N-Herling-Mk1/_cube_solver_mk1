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

*superseded, 2026-12-19, from J3*

- **Changed:** Same network and settings. This is models/ctg_model.pt.
- **Measured:** Error 0.010. Mean prediction for 30-move scrambles 13.2, true value about 18. Solved 87 of 100 with search S1, the same scrambles as J2.
- **Learned:** The average prediction barely moved, yet 19 more cubes were solved. Search needs neighbouring states ranked correctly, not the right absolute number. Judge a network by solve rate, not by its average or its loss.
- **Evidence:** [`models/ctg_log.csv`](models/ctg_log.csv)

### J5: Wider network, 162k iterations

*kept, 2026-12-24, from J4*

- **Changed:** 5000 then 1000 wide, batch normalisation, 14.7M parameters, batch 10,000, from scratch. 9.3 hours on the laptop. This is models/ctg_wide_model.pt.
- **Measured:** With search S1 on the same 100 scrambles: 97 solved at 60k iterations (68 for J2), 98 at the end (87 for J4). Error 0.015. Loss 0.163 and mean prediction 13.4, about the same as J4.
- **Learned:** A clear win from the same amount of training data (1.6 billion states each). Loss and average prediction did not show it; only solving did. Width, batch size and normalisation changed together, so we cannot say which one helped. This test is nearly full, so the next comparison needs harder scrambles.
- **Test:** Same 100 scrambles with search S1. To beat: 68 solved at 60k iterations, 87 at the end.
- **Evidence:** [`models/ctg_wide_log.csv`](models/ctg_wide_log.csv)

### J6: J5 on harder scrambles

*kept, 2026-12-24, from J5*

- **Changed:** Nothing trained. New test: 100 synthetic scrambles of 30 to 40 moves, search S1, for J4 and J5.
- **Measured:** J5 solved 95, J4 solved 74. On the 72 both solved, J5 was longer on 14 and shorter on 6 (9 moves more in total).
- **Learned:** The gain holds on hard cubes. J5 gets lost less often, but its solutions with the small search are not shorter. This set has room to separate networks; the old one does not.
- **Evidence:** [`models/solve_bench_20261224_170758_hard_J5.csv`](models/solve_bench_20261224_170758_hard_J5.csv)

### J7: Graded against the truth

*kept, 2026-12-25, from J6*

- **Changed:** Nothing trained. True distance of the 100 hard cubes from the optimal solver.
- **Measured:** The cubes are 16 to 19 moves away, 17.75 on average. J5 solved 95 and wasted 1.42 moves on average, 16 of them shortest possible. J4 solved 74 and wasted 1.20, 14 shortest possible.
- **Learned:** Solving more cubes and solving them short are different skills. J5 is better at the first and no better at the second. J4 only has the easier cubes in its average, but on the 72 both solved J5 was also slightly longer.
- **Evidence:** [`results/hard_exact.csv`](results/hard_exact.csv)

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

*superseded, 2026-12-22, from S3*

- **Changed:** Run λ = 0.6, then 0.8.
- **Measured:** 100 of 100 solved, mean 11.64 moves, 24.8 s per cube. Ties Kociemba two-phase at 25 s (11.64).
- **Learned:** Four times the time buys 27 fewer moves over 100 cubes. Capping λ = 0.8 at 8M states would give 13 of them back.
- **Evidence:** [`models/solve_bench_20261222_010201_port.csv`](models/solve_bench_20261222_010201_port.csv)

### S5: Exact endgame

*superseded, 2026-12-24, from S4*

- **Changed:** Finish from the exact table as soon as a state within 5 moves is reached.
- **Measured:** 100 of 100 solved with exactly the same length on every cube. 15% fewer states searched (509 against 596 million).
- **Learned:** Free speed, no change in quality. The two runs were on different PCs, so only the number of states can be compared, not the time.
- **Test:** Same 100 scrambles as S4. Expect 100 solved, about the same length, 5 to 10 minutes less in total.
- **Evidence:** [`models/solve_bench_20261224_171644_port_eg.csv`](models/solve_bench_20261224_171644_port_eg.csv)

### S6: Large search with the wide network

*kept, 2026-12-24, from S5*

- **Changed:** S5 with J5 in place of J4.
- **Measured:** 100 of 100 solved, mean 11.57 moves (S5: 11.64), 17.1 s per cube (23.9 s). 39% fewer states searched. Shorter on 6 cubes, longer on 2.
- **Learned:** Cheaper and slightly shorter. Seven moves over 100 cubes is a small gain that could be luck. The clear change: λ = 0.8 now solves all 81 cubes it tries, where J4 failed on 9.
- **Test:** Same 100 scrambles as S4. To beat: mean 11.64 moves with all 100 solved.
- **Evidence:** [`models/solve_bench_20261224_175730_port_J5.csv`](models/solve_bench_20261224_175730_port_J5.csv)

### S7: Optimal solver

*kept, 2026-12-24, from S6*

- **Changed:** A classical search that rules out every shorter solution. No learning: a table of 2.2 billion patterns, all CPU cores (optimal.py).
- **Measured:** Agrees with all 142 distances we could already prove. A random cube took from 9 seconds to 2 minutes on 2 cores.
- **Learned:** Proof was closer than we thought: the table does the work, not the network. The learned solver still helps by supplying a short solution to start from.
- **Evidence:** [`optimal.py`](optimal.py)

## D: Scramble-length model

Given a state, estimate how many random moves made it.

### D1: Quick run on a fixed dataset

*superseded, 2026-12-18*

- **Changed:** 20,000 synthetic scrambles of 1 to 12 moves, 3 passes.
- **Measured:** A state reveals at least 1.02 of 3.56 bits about its scramble length. 1.01 bits away from the exact answer on short scrambles.
- **Learned:** Far too little training to say anything about cubes. It only showed that the code runs.

### D2: Fresh scrambles, full run

*kept, 2026-12-24, from D1*

- **Changed:** New synthetic scrambles in every batch, 1 to 25 moves, 246M in total.
- **Measured:** A state reveals at least 1.78 of 4.64 bits about its scramble length. On short scrambles (up to 5 moves) it is 0.0001 bits from the exact answer, against 1.01 for D1.
- **Learned:** The length can be read well up to about 6 moves. From about 14 moves on, uncertainty stays flat at 3.8 bits: the state no longer shows how long the scramble was. The check against exact answers only covers short scrambles.
- **Test:** Gap to the exact answer on short scrambles, against 1.01 bits for D1.
- **Evidence:** [`models/depth_model_eval.csv`](models/depth_model_eval.csv)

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

### E3: Entropy along 50 random paths

*superseded, 2026-12-24, from E2*

- **Changed:** Scored every state along 50 synthetic 25-move scrambles, with J4 and a small search for the upper end.
- **Measured:** Exact on every path up to 11 moves. Mean score 35.7 bits after 10 moves. After 25 moves the mean range is 41.6 to 65.1 bits.
- **Learned:** Early random moves are rarely wasted: 10 of them leave the cube 9.4 moves away on average. Beyond 11, only the upper end is informative. Training can lower that end; raising the low end needs a different method.
- **Evidence:** [`results/paths/paths_20261224_013240_SYNTH_overnight_summary.csv`](results/paths/paths_20261224_013240_SYNTH_overnight_summary.csv)

### E4: Exact entropy on every path

*kept, 2026-12-25, from E3*

- **Changed:** The 50 paths of E3 with the optimal solver, so every range becomes one number.
- **Measured:** All 1,300 states exact, in 3.5 hours. Mean score 60.25 bits after 17 moves, 63.46 after 20, 64.55 after 25. A random cube averages 64.57.
- **Learned:** A random scramble gains about 3.7 bits per move for 16 moves, then flattens. By 25 moves it scores like a random cube. The score keeps rising until about 20 moves, while the scramble length stops being readable at about 14.
- **Test:** No state left with a range. The mean score after 25 moves should be close to that of a random cube, about 65 bits.
- **Evidence:** [`results/paths/paths_20261224_013240_SYNTH_overnight_exact_summary.csv`](results/paths/paths_20261224_013240_SYNTH_overnight_exact_summary.csv)

### E5: Counting the ways home

*kept, 2026-12-25, from E4*

- **Changed:** S_path = log2 of the number of different shortest solutions. Turning two opposite faces in either order counts as one.
- **Measured:** Up to 4 moves away, always one shortest solution. At 10 moves 91% of states still have only one, at 15 moves 85%, at 17 moves 62%. Counted up to 17 moves; most at any distance from these paths: 10 solutions.
- **Learned:** The test from 3 paths was too strong: other solutions do appear, from 5 moves on. But one shortest way home is the rule, so this is not a second scale of how solved a cube is. It shows when the way back stops being unique.
- **Test:** In 3 trial paths, every state up to 15 moves had a single shortest solution. If that holds on 50 paths, this score is 0 for most of the way and only wakes up near 16 moves.
- **Evidence:** [`results/paths/paths_20261224_013240_SYNTH_overnight_exact_by_distance.csv`](results/paths/paths_20261224_013240_SYNTH_overnight_exact_by_distance.csv)
