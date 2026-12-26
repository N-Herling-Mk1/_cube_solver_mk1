# cube_tracker_mk1 — Stage A spec

3×3×3 state tracker → entropy of scrambling → dataset for solver models.
This is the lock-in reference for Stage B (Python) and Stage C (3D front end). Change it here first.

| Goal | Stage | Deliverable |
|---|---|---|
| (1) visual, interactive cube | B: terminal net (`cube_repl.py`) · C: 3D cube (`cube3d.html`) | the 3D page inlines the tables from `cube_core.py`, so there is one source of truth |
| (2) entropy / "how solved" | A: §4 (definitions) · B: `entropy_walk.py` | entropy curve $H(S_k)$; per-state scores defined in §4.3 |
| (3) dataset for solvers | B: `make_dataset.py` | `.npz` + `.csv` + manifest, labelled **SYNTH** |

---

## 1. Conventions

| Item | Definition |
|---|---|
| Axes | $x$: L $(-1)\to$ R $(+1)$, $y$: D $\to$ U, $z$: B $\to$ F |
| Faces | `U R F D L B` → 0…5 (Kociemba order). Colour $c$ means "home face $c$". |
| Facelets | 54 = 6 × 9, faces in URFDLB order, each **row-major as seen from outside**: U has B on top; D has F on top; R/F/L/B have U on top; B has R on its left. Centre of face $f$ = index $9f+4$. |
| Moves | HTM, 18 moves. Face turn $X$ = clockwise seen from outside $X$; $X2$, $X'$. Index $m = 3f + (a-1)$, $a\in\{1,2,3\}$ quarter turns. |
| Permutations | Gather form $s' = s[P]$. "A then B" $= P_A[P_B]$. |
| Derivation | Tables are computed from geometry (sticker = (cubie position, normal); a turn of face $\hat n$ applies $v \mapsto -(\hat n\times v) + \hat n(\hat n\cdot v)$ to the layer $p\cdot\hat n = 1$). Not hand-typed. |
| Validation | BFS reproduces the published HTM counts at depth 1, 2, 3: **18, 243, 3240**. |

Cubie slots use Kociemba order: corners `URF UFL ULB UBR DFR DLF DBL DRB`, edges `UR UF UL UB DR DF DL DB FR FL BL BR`.
- Corner twist $co_i\in\{0,1,2\}$ = position of the U/D-coloured sticker in the slot order (U/D sticker, then clockwise).
- Edge flip $eo_i\in\{0,1\}$: reference colour = the cubie's U/D colour, else its F/B colour; the slot's reference sticker = its U/D sticker, else its F/B sticker; $eo_i = 0$ if they match. U, D, R, L preserve EO; F and B quarter turns flip 4 edges (tested).

## 2. State space

A state is legal (reachable) iff the colour counts and centres are right, every slot holds a real cubie exactly once, and

$$\sum_i co_i \equiv 0 \pmod 3,\qquad \sum_i eo_i \equiv 0 \pmod 2,\qquad \operatorname{sgn}(cp) = \operatorname{sgn}(ep).$$

$$|G| = \frac{8!\,3^7\,12!\,2^{11}}{2} = 43{,}252{,}003{,}274{,}489{,}856{,}000,\qquad \log_2|G| \approx 65.23\ \text{bits}.$$

| Component | Count | Bits |
|---|---|---|
| corner permutation | $8!$ | 15.30 |
| corner twist | $3^7$ | 11.09 |
| edge permutation | $12!$ | 28.84 |
| edge flip | $2^{11}$ | 11.00 |
| parity constraint | $1/2$ | −1.00 |
| **total** | | **65.23** |

Storage: 54 colours (uint8), or 27 bytes packed (two colours per byte) for hashing and dedupe.

## 3. The scrambler (random walk)

Start at solved and draw moves uniformly at random. Two prune policies:

| `--prune` | Rule | Paths of length $k$ | $H(\text{path}_k)$ |
|---|---|---|---|
| `none` | 18 choices each step | $18^k$ | $k\log_2 18 = 4.170k$ |
| `face` (default) | never repeat the face just turned | $18\cdot 15^{k-1}$ | $\log_2 18 + (k-1)\log_2 15$ |

Under either rule every path of length $k$ is equally likely, so $H(\text{path}_k)$ is exact.
`face` removes $RR'$-type cancellations but not commuting redundancy ($U\,D\,U' = D$); `reduce_moves` handles that after the fact.

## 4. Entropy: what can be defined, and what can't

### 4.1 A single state has no entropy

Entropy belongs to a distribution. "How much entropy does *this* state have" has no answer until we say which random variable the state is a sample of. The tracked paths give us that random variable: the state after $k$ scramble moves, $S_k \sim P_k$. Everything below is built on $P_k$.

### 4.2 Population level: the entropy curve $H(S_k)$

$S_k$ is a function of the path, so

$$H(S_k) = H(\text{path}_k) - H(\text{path}_k \mid S_k).$$

The second term counts the **bits lost to path degeneracy**: distinct move sequences that land on the same state (cancellations, commutations, longer identities). Bounds:

$$H_2(S_k) \;\le\; H(S_k) \;\le\; \min\big(H(\text{path}_k),\ \log_2|G|\big),\qquad H_2 = -\log_2\textstyle\sum_s P_k(s)^2 .$$

As $k\to\infty$ the walk mixes and $H(S_k)\to\log_2|G|\approx 65.23$ bits (uniform on $G$). HTM is aperiodic (half turns are even, quarter turns odd), so the limit is uniform on all of $G$.
**QTM caveat:** every quarter turn is a 4-cycle of corners (odd), so corner parity = (number of quarter turns) mod 2. The QTM Cayley graph is bipartite, so the walk never forgets parity and its entropy saturates at $\log_2|G| - 1$.

### 4.3 State level: three well-defined scores

**(a) Surprisal** $I_k(s) = -\log_2 P_k(s)$. It is well defined, but it is the wrong tool deep in the walk. Once mixed, $P_k(s)\approx 1/|G|$ for *every* $s$, including solved, so $I_k(s)\approx 65.23$ bits for all states and the score says nothing about solvedness. All of its discriminating power lives before mixing.

**(b) Depth posterior: the "how scrambled" score.** Put a prior $\pi(k)$ on scramble depth (uniform on $\{k_{\min},\dots,k_{\max}\}$ in the dataset). Then

$$P(k\mid s) = \frac{P_k(s)\,\pi(k)}{\sum_{k'} P_{k'}(s)\,\pi(k')},\qquad \hat k(s) = \mathbb E[K\mid s],\qquad H(K\mid S=s) = -\sum_k P(k\mid s)\log_2 P(k\mid s).$$

$H(K\mid S=s)$ is a per-state entropy that is actually defined: how uncertain the depth that produced $s$ is. Averaged over states,

$$I(K;S) = H(K) - H(K\mid S)$$

is how much information a state carries about how scrambled it is. It falls toward 0 as walks mix: deep scrambles become indistinguishable from each other.
**This links goals (2) and (3).** With uniform depth sampling, a softmax classifier trained on (state → depth) from `make_dataset.py --mode samples` estimates $P(k\mid s)$ directly. Exact $P_k(s)$ is only available for $k \lesssim 5$–6 (`entropy_walk.py` exact regime). Past that, the learned model *is* the score.

**(c) Distance to solved** $d(s)$, the optimal HTM move count, with $\max_s d(s) = 20$ (God's number; 26 in QTM). It is what a solver needs, and it is **not** $\hat k(s)$. Scramble depth $k$ and `reduced_len` are only upper bounds on $d(s)$, so a regressor trained on $k$ learns $\mathbb E[K\mid s]$, not $d$. The standard fix is bootstrapped cost-to-go (value iteration, as in DeepCubeA / autodidactic iteration):

$$J(s) \leftarrow \min_{a}\big[1 + J(a\cdot s)\big],\qquad J(\text{solved}) = 0,$$

trained on random-walk states with the walk only supplying *which states to visit*, not the label.

### 4.4 Estimation regimes (`entropy_walk.py`)

| Regime | Range | What is exact / estimated |
|---|---|---|
| Exact DP over $P_k$ | $k\le 5$ default (6 feasible, several GB) | $H$, $H_2$, support, $P_k(\text{solved})$, $H(\text{path}\mid S_k)$ |
| Monte Carlo, $N$ walks | any $k$ | **Plug-in $H$ is capped at $\log_2 N$.** It is meaningless once samples stop colliding (HTM depth counts grow ~×13 per move: by $k\approx 7$ a million samples are nearly all distinct). |
| Collision estimator | any $k$ | $\widehat{\sum P^2} = \#\text{equal pairs}/\binom N2$ gives $H_2$ out to $\approx\log_2\binom N2$ (≈ 39 bits at $N=10^6$). With zero collisions it reports a rule-of-three **lower bound** on $H_2$ and flags it. |

Every $k$ therefore gets a bracket $[H_2,\ \min(H_\text{path},\log_2|G|)]$ on Shannon $H$. Beyond ~39 bits nothing sampled can resolve $H$. The curve between ~39 and 65.23 bits is bounded, not measured.

### 4.5 Cheap observables (not entropies)

Reported by the tracker and the dataset as features. Don't call them entropy in write-ups.

| Feature | Meaning | Solved |
|---|---|---|
| `misplaced` | non-centre stickers off their home face (of 48) | 0 |
| `corners_solved / _placed` | right cubie in slot, oriented / any orientation (of 8) | 8 / 8 |
| `edges_solved / _placed` | same (of 12) | 12 / 12 |
| `face_mix_bits` | $\sum_f H(\text{colour histogram of face } f)$, colour mixing | 0 |
| `reduced_len` | free-reduced path length, upper bound on $d(s)$ | 0 |

Open idea (Stage A, not built): a Boltzmann-style macrostate entropy $S_B = \log_2\Omega(\text{macrostate})$, e.g. $\Omega(\#\text{solved corners},\#\text{solved edges})$ = number of legal states with those counts. It can be computed combinatorially and would give a non-learned "how disordered" score with a real counting meaning.

## 5. Dataset spec (`make_dataset.py`)

**Origin: SYNTHETIC.** Every row is a generated random-walk scramble from solved. The file names carry `SYNTH`; the npz carries a `DATA_ORIGIN` string; every csv row has `data_origin=SYNTH`; the manifest states it.

| Field | Type | Note |
|---|---|---|
| `facelets` | (N,54) uint8 | model input (one-hot to 54×6 downstream) |
| `depth` | int8 | scramble length $k$ (label for §4.3b) |
| `moves` | (N,kmax) int8, −1 pad | the scramble |
| `reduced`, `reduced_len` | int8 | free-reduced scramble, upper bound on $d(s)$ |
| solution (csv) | str | inverse of `reduced`: valid, not optimal |
| `split` | uint8 0/1/2 | **by state hash** (80/10/10): an identical state can't be in two splits |
| `state_dup_count` | int32 | how often this exact state occurs in the file |
| `walk_id` (+ step in walks mode) | int64 | trajectory provenance |
| features | §4.5 | |

Modes: `samples` (one state per row, $k\sim U\{k_{\min}..k_{\max}\}$) or `walks` (every state along each trajectory).
Leakage note: splitting by state stops exact duplicates crossing splits. Walks mode still puts *neighbouring* states (one move apart) in different splits. If that matters for a model, split walks mode by `walk_id` instead, and accept that solved/near-solved states then repeat across splits.

## 6. Stage C: 3D cube (`cube3d.html`), built

- Three.js page generated by `make_viewer.py` from `cube3d_template.html`. The move perms, sticker geometry and slot tables are **inlined from `cube_core.tables_doc()`**, so no move logic is re-derived in JS. A turn is the gather perm; the layer rotation is cosmetic (rotate, snap back, recolour from the permuted state).
- Controls: 18 move buttons, keys `u r f d l b` (Shift = $'$, `2` then a face = half turn, Backspace = undo), sequence box, scramble (animated or instant), undo, solve (= inverse of the reduced path), reset, speed slider, mouse orbit/zoom.
- Panel: live §4.5 features, raw / reduced / inverse paths, and a 2D net showing all 9 stickers per face.
- Parity checks in both directions: **Export CSV** → `python cube_core.py --verify file.csv`; **Load + Verify CSV** replays a `cube_repl.py save` file in the browser and checks every state.
- Verified headless before delivery: JS state, `reduceMoves` and features match Python on random sequences; the end pose of each of the 18 animations matches the recoloured state.
- Needs internet on first load (three.js from jsDelivr, fonts from Google). Fully offline use would need three.js vendored locally (not done).

**Cube lab additions (2026-12-23).**
- **Ring map.** One family of three concentric circles per axis, centred on a unit triangle, radius $1-0.17\,\ell$ for layer $\ell\in\{-1,0,1\}$. A sticker lies on exactly two layers' rings, so it is placed where those circles cross. $27$ circle pairs $\times\,2$ crossings $=54$ stickers; the inner crossing is the U/R/F sticker, the outer one its D/L/B partner. Checked: each quarter turn is exactly 3 of 12 steps along its circle. Idea credited in `CREDITS.md`.
- **Photos.** Six photos, any order and rotation, processed in the browser. Each sticker is the median of a small patch; colours are assigned with exactly 9 per colour (Hungarian algorithm, starting from the six centres). All $4^6$ rotations are tried and only legal cubes are kept. Tested on **synthetic** renders only: 11 of 12 cubes read perfectly, the twelfth had 2 wrong stickers. Real photos are untested.
- **Help.** Two arrows give the holding position (white centre up, green centre in front). A translucent small cube animates one move: the one pointed at, else the one turning, else the next in the solution. The direction words are checked against the move tables for all 12 quarter turns.
- **Solver.** Up to 7 moves in the page itself. Deeper needs `app.py`; every answer is replayed in the page before it is accepted.
- **Bug fixed in `is_legal`.** A mirrored corner (right colours, wrong way round) was accepted. Moves can never produce one, so earlier results are unaffected; a misread photo can.

## 7. Open decisions for Steve

1. Metric: HTM (current) or add QTM. QTM halves the reachable set per parity (§4.2).
2. Scramble prune policy for the dataset: `face` (current) or `none`, or full canonical sequences.
3. Depth prior $\pi(k)$ and range (currently uniform, 1–25).
4. Solver target: decided: both, see §9 ($\hat k$ = score, $J$ = solver heuristic).
5. Macrostate entropy: decided and built, with macrostate = distance ball (§10). The solved-corner/solved-edge version of §4.5 is not built.

## 8. Files and run order

Requires Python 3.10+ and numpy (`C:\venvs\cube`). The models also need a CUDA build of PyTorch (`install_torch.ps1`).

| File | Role |
|---|---|
| `cube_core.py` | engine: geometry-derived moves, tracker, legality, features, export, CSV verify |
| `cube_repl.py` | terminal cube; `score` / `solve` commands once the table/models exist |
| `make_viewer.py`, `cube3d_template.html` → `cube3d.html` | 3D cube (§6) |
| `entropy_walk.py` | $H(S_k)$ curve (§4.4) |
| `make_dataset.py` | SYNTH dataset (§5) |
| `score_exact.py` | exact $N_k(s)$ table, $\mathcal L(k\mid s)$, exact $d(s)$ for $d\le K$ (§9.1) |
| `nets.py` | shared PyTorch model / encoding |
| `depth_model.py` | $P(k\mid s)$ classifier (§9.2) |
| `cost_to_go.py` | $J_\theta(s)$ by DAVI (§9.3) |
| `solve.py` | batch weighted A* + greedy baseline, benchmark (§9.4); `--tag`, timestamped never-overwritten output |
| `compare_twophase.py` | external reference: Kociemba two-phase on the same states (§9.6) |
| `state_entropy.py` | per-state entropy score $S$, along a path or over random paths (§10) |
| `make_site.py`, `index_template.html`, `project_log.json` → `index.html` | front page, rebuilt from the results |
| `ml_genealogy.json`, `genealogy_template.html` → `genealogy.html`, `ML_GENEALOGY.md` | what each model and search iteration changed, measured and taught (same `make_site.py`) |
| `compare_bench.py` | state-by-state diff of two benchmark files |
| `test_cube_core.py` | 18 checks; run first |
| `test_solver.py` | 13 solver, score and trainer checks (needs torch) |
| `run_pipeline.ps1` | stages 1–9 in order, `-From`, `-Only`, `-Quick` |
| `install_torch.ps1` | CUDA PyTorch into the venv |
| `setup.ps1` | first run on a new PC: venv, packages, PyTorch, tests |

```
.\run_pipeline.ps1 -Quick       # minutes: proves every stage runs on your machine
.\run_pipeline.ps1              # full run (stage 6, DAVI, dominates: ~1 h on a 4070 SUPER; stops if models\ctg_model.pt exists)
python cube_repl.py             # then: s 12, score, solve
python make_viewer.py           # 3D cube
python cube_core.py --verify trajectory.csv
```

Approximate cost: `score_exact --kmax 5` builds in seconds (621,649 states, ~9 MB). `make_dataset` holds $n(k_{\max}{+}1)\cdot 54$ bytes of walks (≈ 280 MB at defaults). `entropy_walk --exact-kmax 6` needs a few GB; 7 is not practical.

## 9. Scoring and solver pipeline

Three outputs, each with its own validity check. Everything trains on SYNTH random-walk states (same walk as §3, `--prune face`).

### 9.1 Exact score table (`score_exact.py`), shallow states

Stores the path counts $N_k(s)$ for every state reachable in $k \le K$ moves ($K=5$ default; 6 is feasible). For a state in the table:

$$\mathcal L(k\mid s) = \frac{N_k(s)}{N_\text{paths}(k)},\qquad I_k(s) = -\log_2\mathcal L(k\mid s),\qquad P_{\le K}(k\mid s) = \frac{\mathcal L(k\mid s)\,\pi(k)}{\sum_{k'\le K}\mathcal L(k'\mid s)\,\pi(k')} .$$

$P_{\le K}$ is the depth posterior **conditioned on** $k\le K$. The full posterior over $k\le 25$ is not computable exactly, because $N_k(s)$ for $k>K$ is unknown.
**Exact distance for free:** an optimal HTM solution never turns the same face twice in a row, so the face-pruned walk reaches $s$ at $k=d(s)$. Hence $d(s) = \min\{k : N_k(s)>0\}$, exactly, for every $d(s)\le K$. These are the only ground-truth distance labels in the project; both models are checked against them.

### 9.2 Depth classifier (`depth_model.py`): the deep-state score

Residual MLP, input one-hot $54\times 6$, softmax over $k\in\{k_{\min}..k_{\max}\}$, cross-entropy on the `make_dataset` samples. With uniform depth sampling the softmax estimates $P(k\mid s)$. Per state it reports

$$\hat k(s) = \mathbb E[K\mid s],\qquad H(K\mid S=s) = -\sum_k \hat P(k\mid s)\log_2 \hat P(k\mid s).$$

Reports (test split only; the split is by state hash):
- per true depth: accuracy, ±1 accuracy, mean $\hat k$, mean $H(K\mid S=s)$. This shows where the score saturates.
- $I(K;S) \ge H(K) - \mathrm{CE}_\text{test}$ in bits. Test cross-entropy upper-bounds $H(K\mid S)$, so this is a **lower bound** on how much depth information a state carries.
- exact check: mean $\mathrm{KL}\big(P_{\le K}\,\|\,\hat P \text{ renormalised to } k\le K\big)$ on test states with depth $\le K$.

### 9.3 Cost-to-go $J_\theta(s)$ (`cost_to_go.py`): the solver heuristic

Deep approximate value iteration (DAVI, as in DeepCubeA):

$$J_\theta(s) \leftarrow \min_{a\in\mathcal A}\big[1 + J_{\theta^-}(a\cdot s)\big],\qquad J(\text{solved}) = 0,$$

with $\theta^-$ a frozen target network. **Refresh is loss-gated** (DeepCubeA criterion): every `--check-every` iterations, refresh only if the window loss is below `--refresh-loss` (0.05), or if `--max-period` (2000) iterations have passed. v1 refreshed on a fixed timer; in the first `-Quick` run the MAE against exact $d$ rose from 0.31 to about 0.55 as bootstrap error compounded. Training states are random walks of depth $U\{1..k_{\max}\}$, generated in the loop (SYNTH). **The walk depth is never used as a label**: it only chooses which states to visit. This is what makes $J$ estimate distance $d(s)$ rather than $\mathbb E[K\mid s]$.
Checks logged every eval: MAE of $J_\theta$ against exact $d(s)$ (table states), and mean $J_\theta$ by walk depth (it should rise, then flatten near the mean distance of a random state, ~18).

**What the 400k log shows (2026-12-23 review).** The loss settled at 0.16–0.18 and stayed above the 0.05 gate, so after the first few thousand iterations the refreshes were forced by the timer (206 refreshes in 400k iterations, about one per 2000). Mean $J$ on 30-move walks went 12.2 (60k) → 12.8 (120k) → 13.2 (400k), so its level is nearly flat. **That is not the same as no progress:** on the same 100 scrambles ($\lambda=0.6$, $N=1000$, 3M-node cap) the solve rate rose from 68 (60k) to 87 (400k). Search depends on how $J$ ranks sibling states, not on its absolute level, so networks are compared by solve rate at that setting, not by mean $J$ or loss. A likely mechanism: if $J_{\theta^-}$ has error of spread $\sigma$ on the 18 children, then $\mathbb E[\min]$ sits about $1.8\sigma$ below their mean (independent Gaussian errors), and once $1.8\sigma\approx1$ the $+1$ per move is cancelled and deep values stop rising. That happens at $\sigma\approx0.55$, against an RMS loss of $\sqrt{0.16}=0.4$. This is an estimate, not a proof; the test is whether a network with lower loss also has a higher plateau. It concerns the level of $J$ only.

**Networks (`--arch`).** `mlp`: 324→1024, 4 LayerNorm residual blocks, 8,749,057 parameters (the 400k model). `wide`: 324→5000→1000, 4 BatchNorm residual blocks, 14,663,001 parameters (DeepCubeA layout). BatchNorm requires `eval()` for targets, evals and search. The log now separates loss-gated from forced refreshes (`refreshes_gated`).

**Checkpoints.** `--name` sets the prefix. `<name>_model.pt` is what `solve.py --model` loads; `<name>_train.pt` holds target network, optimiser, LR position and RNG for `--resume`. An existing model is never overwritten without `--resume` or `--overwrite`. Ctrl-C saves, then exits.

### 9.4 Search (`solve.py`)

**Portfolio:** `--lam 0.6,0.8` runs BWAS once per weight with the same caps, keeps the shortest verified solution, and stops early once a solution equals the exact $d$. `len_lam<w>` is recorded per weight: empty means failed, `skip` means not needed. `--max-nodes` takes one cap, or one per weight.

**Exact endgame (`--endgame`, off by default).** Let $K$ be the table depth (5). Any generated state with $d(s)\le K$ gives a complete solution of length $g(s)+d(s)$. Table states are queued with $f=\lambda g+d$ and never expanded; when one reaches the front of the queue, the search returns the shortest complete solution seen. A state outside the table has $d\ge K+1$, so it is dropped if $g+K+1$ is not below the current best. This does not make the search optimal: solution lengths can differ from the plain search in either direction.

**Cap for $\lambda=0.8$, from the recorded runs** (9 states fail at 20M nodes; 15 are shortened, 27 moves saved in total). Computed by truncating the recorded $\lambda=0.8$ runs, time assumed proportional to nodes:

| Cap | Moves given back | $\lambda=0.8$ time |
|---|---|---|
| 8M | 13 of 27 | 19 min |
| 12M | 7 of 27 | 24 min |
| 15M | 3 of 27 | 27 min |
| 20M (current) | 0 | 31 min |


Batch weighted A*: $f(s) = \lambda\, g(s) + J_\theta(s)$. Each iteration expands the $N$ lowest-$f$ nodes, skipping children that turn the same face as the parent's last move. Defaults $\lambda=0.6$, $N=1000$, with node and time budgets. Also a greedy baseline: always step to the child with the lowest $J_\theta$.
**Every solution is replayed and verified.** $J_\theta$ is learned, not admissible, so a solution is valid but optimality is **not** claimed. Its length is an upper bound on $d(s)$, compared against $d(s)$ where the table has it.
Benchmark output per state: walk depth, `reduced_len`, exact $d$ (if known), solved?, solution length, nodes, seconds.

### 9.5 Hardware

PyTorch, CUDA if available. `score_exact` and the REPL readout are numpy-only; the models need torch in the venv.
Measured on an RTX 4070 SUPER: DAVI (`mlp`, batch 4096) took 22,445 s for 400k iterations = 17.8 iterations/s. For any other setting use `cost_to_go.py --probe`, which times real steps and reports peak VRAM. Training states are generated on the GPU. `--resume` extends a finished run.

### 9.6 External reference (`compare_twophase.py`)

Kociemba's two-phase solver (`pip install RubikTwoPhase`) runs on the facelet string of every benchmark row. Its conventions were checked identical to ours (facelet layout and move numbering) on 300 random sequences, and the script repeats that check before every run. Two-phase is **not optimal**; it returns the shortest solution found within `--timeout` seconds. So the test is one-sided:
- $\ell_\text{ours} > \ell_\text{ref}$: ours is provably suboptimal, by at least the difference;
- otherwise: inconclusive about optimality.

Per state, $\min(\ell_\text{ours}, \ell_\text{ref}, \text{reduced scramble})$ is the tightest upper bound on $d(s)$ available. Exact $d$ exists only for $d\le5$.

Measured (400k-iteration $J$, the same 100 seed-1 states throughout, $N=10^4$, 20M-node cap):

| Run | Solved | Mean time | Notes |
|---|---|---|---|
| $\lambda=0.6$ | 100/100 | 6.0 s | vs two-phase at 5 s: ours longer 18, tie 73, ours shorter 9. Mean length 11.91 vs 11.74. Excess 1.56 on average, at most 4. 16 of the 18 have reduced length ≥ 16 |
| $\lambda=0.8$ | 91/100 | 12.3 s | All 9 failures hit the node cap (~90 s, reduced length 15–25). On the 91 common states vs $\lambda=0.6$: shorter 15, equal 76, longer 0 |
| $\lambda=0.8$ on the 18 "ours longer" states | | | fixed (≤ two-phase) 10, improved 1, unchanged 1, unsolved 6 |

**Portfolio `--lam 0.6,0.8`** (run 2026-12-22, `solve_bench_20261222_010201_port.csv`): 100/100 solved, mean length 11.64 (11.91 for $\lambda=0.6$ alone), 15 states shortened, 27 moves saved, 24.8 s per state. $\lambda=0.8$ ran on 81 states (19 skipped because already exact) and solved 72.

| Two-phase timeout | Ours longer | Tie | Ours shorter | Mean ours vs ref | 16–20 | 21–30 |
|---|---|---|---|---|---|---|
| 5 s | 7 | 76 | 17 | 11.64 vs 11.76 | 17.75 vs 17.96 | 17.77 vs 18.38 |
| **25 s (≈ equal wall-clock)** | 10 | 78 | 12 | **11.64 vs 11.64** | 17.75 vs 17.71 | 17.77 vs 17.92 |

**Current claim:** at roughly equal wall-clock time on the RTX 4070 SUPER machine, the learned solver matches pure-Python Kociemba two-phase on mean solution length over these 100 states. Band differences are within noise ($n$ = 13–24). The machines differ (GPU vs CPU threads), so this is equal wall-clock, not equal compute. The two-phase reference is not deterministic (wall-clock timeout): its mean moved 11.74 → 11.76 between identical 5 s runs. Below reduced length 11 everything ties, and solutions are optimal on all 19 states with $d\le5$. The remaining excess sits at reduced length 16–20, where $J$ flattens.

**Streaming training (default in pipeline stage 5 since 2026-12-23).** `depth_model.py --stream-iters N` draws fresh SYNTH walks for every batch, so the model cannot memorise a fixed file. Test states come from a separate seed. The test cross-entropy therefore still upper-bounds $H(K\mid S)$, and $H(K)-\mathrm{CE}_\text{test}$ is still a lower bound on $I(K;S)$, up to sampling error.

### 9.7 Overnight run, 2026-12-24 (RTX 4080 Laptop)

**Wide network (J5).** 162k iterations at batch 10,000, 9.3 h, $1.62\times10^9$ SYNTH states (J4: $1.64\times10^9$). Same 100 scrambles, $\lambda=0.6$, $N=1000$, 3M-node cap:

| Network | Iterations | Solved |
|---|---|---|
| 1024 (J2) | 60k | 68 |
| 1024 (J4) | 400k | 87 |
| wide (J5) | 60k | 97 |
| wide (J5) | 162k | 98 |

Final loss 0.163 and mean $J$ on 30-move walks 13.4, both about the same as J4. So the question in §9.3, whether lower loss lifts the plateau, stays open: the loss did not get lower. What improved is the ranking of states. Width, batch size and normalisation changed together, so the gain cannot be assigned to one of them. The gap between 97 and 98 is within noise, and the benchmark is close to its ceiling.

**Depth model (D2).** 246M fresh walks, $k\in1..25$. $\mathrm{CE}_\text{test}=2.8625$, $H(K)=4.6436$, so $I(K;S)\ge1.78$ bits. Mean KL to the exact posterior for $k\le5$: 0.0001 bits. $H(K\mid s)$ rises from 0.17 bits at $k=1$ to 3.8 at $k=14$ and stays there. The remaining 0.8 bits below $H(K)$ is mostly the knowledge that the scramble was not short.

**State paths (E3).** 50 SYNTH paths of 25 moves. Every state exact up to $k=11$; at $k=10$, mean $d=9.42$ and mean $S=35.7$ bits. At $k=25$: $11\le d\le19.0$ and $41.6\le S\le65.1$ bits (means).

## 10. State entropy: "how solved is this state?" (`state_entropy.py`)

**Definition.** A single state has no entropy (§4.1), so assign it a macrostate: *at most $d(s)$ moves from solved*. Its Boltzmann entropy is

$$S(s)=\log_2 V(d(s)),\qquad V(d)=\#\{s' : d(s')\le d\},\qquad \text{solved}\,\%=100\left(1-\frac{S(s)}{\log_2|G|}\right).$$

$S=0$ only for the solved cube, and $S(20)=\log_2|G|\approx65.23$. The fraction of cubes at least as close to solved as $s$ is $2^{\,S(s)-65.23}$. $V(d)$ uses the counts from cube20.org: exact for $d\le15$, estimates for $16$–$20$. For $d\ge18$, $V$ is counted down from $|G|$, because the rounded estimates sum to slightly more than $|G|$.

**What it adds over $d$, honestly.** $S$ is a monotone function of $d$: about 3.7 bits per move up to $d\approx16$, then flat. It ranks states exactly as $d$ does. What it adds is the scale: bits, comparable with $H(S_k)$ in §4.2, and the right saturation. $d=17$, $18$ and $19$ differ by two moves but by only 1.7 bits, because almost every state lives there.

**Link to the population curve.** After $k$ moves the state lies within distance $k$, so $H(S_k)\le\log_2 V(k)$.

**How $d(s)$ is obtained.** Always as a proven bracket $lo\le d\le hi$, never as the network's raw estimate:
- $d\le10$: exact. $d(s)\le 5+j$ if and only if some state within $j\le5$ moves of $s$ is in the $d\le5$ table.
- otherwise $lo=11$; $hi$ is the length of a verified solution (the reduced path, or with `--solve` the learned solver's).
- along a path $|d(s_t)-d(s_u)|\le|t-u|$, which tightens both ends.

**Two different scores.** $S(s)$ asks how rare it is to be this close to solved. $H(K\mid s)$ (§4.3b) asks how uncertain the scramble length is. Report them separately.

**Browser version** (`index.html`): the same bracket with a $d\le4$ table and a 3-move expansion, so exact to $d\le7$. Checked against Python on 60 random states.

### 10.1 Exact distance for any state (`optimal.py`)

Iterative deepening over HTM moves with the phase-1 sub-goal of the two-phase algorithm as lower bound: twist $\times$ flip $\times$ slice $=2187\cdot2048\cdot495\approx2.2\times10^9$ patterns, exact distance stored in one byte each (maximum 12). The bound is the maximum over the three axes, plus one if all three are equal and nonzero, because the last move of a solution stays inside at least two of the three sub-groups. If no solution of length $n$ exists for all $n<d$, then $d$ is proven.

Checks (`optimal.py --check`): 142 distances $\le10$ against the meet-in-the-middle method; 200 path counts against $N_{d}(s)$ of the exact table; path counts of deeper states against the sum over neighbours one step closer; $d(s)=d(s^{-1})$ on 6 deep scrambles.

### 10.2 Path entropy

$$S_{\text{path}}(s)=\log_2\#\{\text{shortest solutions of } s\}$$

Turning two opposite faces in either order counts as one solution (`n_routes`). Counting both orders (`n_paths`, the number of different state sequences) mostly measures how many such pairs a solution contains: in a trial of 3 paths nearly every count was a power of two. With `n_routes`, every trial state up to $d=15$ had exactly one shortest solution, so $S_{\text{path}}$ was expected to be 0 for most of a scramble (measured in §10.3: nearly, but not strictly). $S$ and $S_{\text{path}}$ therefore answer different questions: how far, and whether the way back is unique.

### 10.3 Results on 50 SYNTH paths, all exact (2026-12-25)

| Step $k$ | mean $d$ | mean $S$ (bits) | mean $H(K\mid s)$ (bits) |
|---|---|---|---|
| 5 | 4.74 | 18.27 | 0.92 |
| 10 | 9.42 | 35.71 | 3.22 |
| 15 | 14.14 | 53.26 | 3.88 |
| 17 | 16.08 | 60.25 | 3.86 |
| 20 | 17.28 | 63.46 | 3.79 |
| 25 | 17.66 | 64.55 | 3.78 |

**Check against theory.** A uniformly random state has $\mathbb E[S]=\sum_d \frac{N(d)}{|G|}\log_2V(d)=64.57$ bits and $\mathbb E[d]=17.70$. The paths reach 64.55 and 17.66 at $k=25$.

**The two scores flatten at different places.** $H(K\mid s)$ is flat from $k\approx14$, $S$ from $k\approx20$. In between, the state still moves away from solved although it no longer shows how many moves were made.

**Shortest solutions.** Share of states with exactly one: 100% for $d\le4$, 91% at $d=10$, 85% at $d=15$, 62% at $d=17$. These are states met on random walks, not a uniform sample at each distance.

**Learned solver against the truth**, 100 hard SYNTH scrambles, small search: true $d$ is 16 (2), 17 (22), 18 (75), 19 (1). J5 solves 95 with 1.42 extra moves on average; J4 solves 74 with 1.20.
