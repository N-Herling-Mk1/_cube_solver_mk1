# Credits

**2D ring map** (cube lab). The view of the cube as 54 dots on nine crossing circles follows
[RubiksCubeControlWpf](https://github.com/AdamWhiteHat/RubiksCubeControlWpf) by Adam White, who in turn credits an
animated GIF from [this Reddit post](https://www.reddit.com/r/Damnthatsinteresting/comments/yzq15g/now_the_legendary_rubiks_cube_is_easy_to/).
That repository had no license file when checked on 2026-12-23, so no code or images from it are used here. Our version is
computed from the sticker geometry in `cube_core.py`.

**State counts by distance:** [cube20.org](https://cube20.org/), Rokicki, Kociemba, Davidson and Dethridge.

**Training method and wide network layout:** DeepCubeA (Agostinelli, McAleer, Shmakov and Baldi, 2019).

**Optimal solver** (`optimal.py`): iterative deepening with pattern tables after Korf (1997), and the sub-goal table and three-axis bound after Reid (1997) and Kociemba. The code is our own.

**Reference solver:** Kociemba's two-phase algorithm, via the `RubikTwoPhase` package.

**3D rendering:** three.js. **Formulas:** KaTeX. **Fonts:** Orbitron and Share Tech Mono, from Google Fonts.
