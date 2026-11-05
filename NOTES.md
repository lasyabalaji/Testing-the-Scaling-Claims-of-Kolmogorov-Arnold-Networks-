# NOTES — running log

Decisions, deviations from the paper, surprises, and every time I consulted pykan's source.
Newest phase at the bottom. Every number here came from code that actually ran.

---

## Hardware this project runs on (matters for "laptop-feasible")

| | |
|---|---|
| CPU | Intel Core i3-10110U @ 2.10 GHz — **2 physical cores, 4 threads** |
| RAM | 8 GB total (~1 GB free during development) |
| OS | Windows 11 Home 26200 |
| Disk | project on F: (NTFS, local) |
| GPU | none used (CPU-only by design) |

This is a low-end 2-core laptop. It is the binding constraint on Phase 2 (the grid sweep up
to G=1000) and on the `--quick` 10-minute budget. Measured reference point: pykan's
`KAN[2,5,1]`, grid=5, 1000 train points, **30 LBFGS steps took 16.4 s** (~1.8 steps/s).
The paper's full recipe is 1800 steps per model per function, so a single full-recipe model
is roughly 15–20 minutes here. Phase 2 planning has to start from that number.

---

## Phase 0 — Setup (completed 2026-10-05)

### What was built
```
ML_PROJECT/
  CLAUDE.md  NOTES.md  .gitignore
  requirements.txt           core deps (all pinned)
  requirements-optional.txt  related-work extras, kept separate on purpose
  run_all.py                 single entry point: --quick / --full
  make_figures.py            rebuilds figures+tables from saved results
  .venv/                     Python 3.13.5 virtual environment
  papers/                    KAN_ICLR2025_camera_ready.pdf
  src/                       (empty until Phase 1)
  experiments/
    phase0_setup.py          the feasibility script
    check_pysr.py            PySR/Julia check, run by hand (see below)
  results/  figures/  data/
```
- `run_all.py` and `make_figures.py` exist from Phase 0 because CLAUDE.md's "the TA will
  run this project" section says to build for that from the start. Phase 0 is wired into
  the `PHASES` registry; later phases are commented-out slots.
- `--quick` writes to `results/quick/` and `figures/quick/`, `--full` to `results/` and
  `figures/`. Separate directories so a fast TA run can never overwrite the numbers the
  report cites.
- `run_all.py` appends measured wall-clock per phase to `results/runtimes.json`, and
  `make_figures.py` turns that into `results/runtimes_table.md`. The README's run-time
  table will therefore be measured, not guessed.
- **requirements.txt is split in two.** Core deps are what `run_all.py` needs; the
  related-work tools (fastkan, efficient-kan, pysr, torchvision) live in
  `requirements-optional.txt`. Reason: those three need `git` and a 1.3 GB Julia download,
  and a failure there must not block the TA's core install.
- After all pinning, `pip check` reports **"No broken requirements found."**
- Renamed `Claude.MD` → `CLAUDE.md`. Windows is case-insensitive so the old name worked
  locally, but it would be ignored on Linux/macOS and on a case-sensitive checkout.
- Copied the paper PDF from `../ML6140-Project/` into `papers/` as
  `KAN_ICLR2025_camera_ready.pdf`, since CLAUDE.md names `papers/` as the primary source.

### Feasibility result (the proposal artifact)
From `results/phase0_feasibility.txt`:
- pykan `KAN[2,5,1]`, grid=5, k=3, LBFGS, 30 steps, seed 0, 1000 train / 1000 test from U[-1,1]^2,
  target f(x,y) = exp(sin(pi*x) + y^2).
- **210 trainable parameters**, 16.4 s wall-clock.
- Test RMSE **0.0795 → 0.002074** (train 0.0790 → 0.001930). Loss decreases: **yes**.
- California housing: **20640 rows x 8 features** — matches the expected shape. Cached to
  `data/california_housing.npz` so later phases never need the network.
- Optional tools all verified working: **fastkan 0.0.1**, **efficient-kan 0.1.0** (both pass a
  forward-pass smoke test), **pysr 1.5.10** (Julia backend OK, recovers `y = 2*x0`).

### Determinism and run times — measured
Running `run_all.py --full` twice gave **identical** numbers (test RMSE 0.002074 both times),
which is the determinism guarantee the TA section requires.

| mode | phase 0 wall-clock |
|---|---|
| `--quick` (15 LBFGS steps) | 11.3 s |
| `--full` (30 LBFGS steps) | 30.9 s |

Phase 0 uses 31 s of the 600 s quick-mode budget, so there is plenty of headroom — but
phases 1–3 are the expensive ones and have not been written yet.

### Surprises / problems hit, and how they were resolved

**1. torch 2.14.1 does not run on this machine — this is why torch is pinned to 2.6.0.**
`import torch` died with `OSError: [WinError 1114] A dynamic link library (DLL)
initialization routine failed. Error loading ...\torch\lib\c10.dll`. Reproducible, not a
memory blip. Probed each DLL in `torch/lib` individually: `c10.dll` is the first to fail, so
it is failing inside its own init routine rather than missing a dependency. The machine has
VC++ redistributable **14.36.32522**; recent torch wheels want 14.40+ and installing a new
redistributable needs admin rights. **Resolution: `torch==2.6.0+cpu`, which imports and runs
fine.** If the TA's machine has a current VC++ runtime, a newer torch would also work — but
2.6.0 is what every number in this project was produced with.

**2. pykan's wheel declares no dependencies.** `pip install pykan` succeeded but
`import kan` failed on `ModuleNotFoundError: No module named 'yaml'`. Installed `pyyaml` and
`tqdm` explicitly; both are now pinned in `requirements.txt`. Worth knowing because the TA
would hit the same wall.

**3. efficient-kan silently broke the environment.** Installing it from GitHub pulled
`torchvision>=0.18.0`, which upgraded torch back to the broken 2.14.1 and killed every
import. Fixed by reinstalling `torch==2.6.0` and pinning **`torchvision==0.21.0`** (the
version that matches torch 2.6.0), so efficient-kan's dependency is satisfied without
touching torch. Verified after pinning: `torch 2.6.0+cpu` and `torchvision 0.21.0+cpu`
coexist, and `pip check` is clean. Both alternative KANs pass a forward-pass smoke test
(`FastKAN([2,5,1])` and `efficient_kan.KAN([2,5,1])` on a (4,2) input → (4,1)).
Lesson for later phases: after installing anything new, re-check `import torch`.

**4. PySR version conflict — using 1.5.10, not the latest.** `pysr==2.6.2` requires
`sympy>=1.14.0`, but `torch==2.6.0` pins `sympy==1.13.1`. These cannot both be satisfied.
Since torch is the backbone of the project and PySR is only an optional related-work
baseline, I let pip resolve a PySR compatible with sympy 1.13.1, which gave
**`pysr==1.5.10`**.

**5. PySR works, but its first run costs ~8 minutes and 1.3 GB.** The cold bootstrap
(download Julia + precompile SymbolicRegression.jl) took **464 s** and left ~1.25 GB in
`~/.julia` and `.venv/julia_env`. During precompilation free RAM on this 8 GB machine fell
to ~315 MB. Once cached, the whole check runs in **22.2 s** and correctly recovers
`y = 2*x0` as `x0 + x0`.

Two config traps hit on the way, both now fixed and commented in `experiments/check_pysr.py`:
- `population_size=15` crashes with ``AssertionError: `tournament_selection_n` must be less
  than `population_size` `` — PySR's default `tournament_selection_n` is 15. Leave
  `population_size` at its default.
- `procs=0, multithreading=False` is deprecated in PySR >= 1.0; the current spelling is
  `parallelism="serial"` (which `deterministic=True` also requires).

**6. The PySR check had to be moved out of the main Phase 0 script.** `import pysr` boots
Julia, so on a cold machine `phase0_setup.py` would have sat silent for ~8 minutes and
looked hung to the TA. So `phase0_setup.py` no longer imports pysr at all: it reports the
installed version from `importlib.metadata` and reads the backend verdict from
`results/phase0_pysr_check.json`, which the separate `experiments/check_pysr.py` writes.
Run that one once, by hand. fastkan and efficient_kan are still genuinely imported and
given a forward-pass smoke test, because they are cheap.

### Deviations from the paper (Phase 0)
- **30 LBFGS steps for the demo**, not the paper's 1800. Phase 0 only has to show the loss
  goes down; 1800 steps would cost ~15 min for a throwaway check. Not a reported result.
- **1000 train / 1000 test from U[-1,1]^2.** The paper's Appendix N does not state set sizes
  for the scaling experiment; this is the default CLAUDE.md records from Appendices D, G, L.
- **Grid points sampled randomly, not on a uniform grid** (pykan's `create_dataset` default).
  Deliberate: Appendix X warns the loss can jump when the grid size approaches the number of
  training points per dimension if the data sits on a uniform grid.
- **`torch.use_deterministic_algorithms(False)`.** The CPU spline and LBFGS ops used here are
  already deterministic, and the strict flag makes some torch CPU kernels raise instead of
  running. Seeds for torch and numpy are still set in one place (`set_seeds` in
  `experiments/phase0_setup.py`), and re-running the script reproduces the same numbers.

### Reported both mean- and median-based RMSE from the start
Even in the Phase 0 demo I record `test_rmse_mean` and `test_rmse_median`. Phase 2 needs both
because the paper admits the [2,1,1] KAN scales closer to G^-3 under mean RMSE while the
median-based version gets nearer G^-4 (Appendix L, Figure 19). Logging both now avoids
re-running everything later.

### pykan consulted
*(Nothing yet — no from-scratch code written in Phase 0. Every entry below must name the
file/function, why I looked, and what I learned.)*

- **Phase 0:** used the public API only (`kan.KAN`, `kan.create_dataset`, `model.fit`) as a
  black box to prove the install works. Did not read pykan's internals.

### Open questions carried into Phase 1
- The paper's 1800-step LBFGS recipe costs ~15–20 min per model on this CPU. Phase 2's full
  grid sweep over 9 grid sizes x 5 functions x 3 seeds is not feasible as literally specified.
  Needs a reduced-but-honest plan, agreed before Phase 2 starts, and recorded as a deviation.
- `model.speed()` must be called before any custom-loop timing comparison (CLAUDE.md), which
  Phase 0 did not need because it used `model.fit()`. Phase 3's wall-clock comparison must not
  forget this.

---

## Phase 1 — KAN from scratch

### Step 1: spline unit tests (completed 2026-10-30)
Code: `src/kan_scratch.py` (spline part only: `make_grid`, `bspline_basis`, `spline_eval`,
`fit_spline_coeffs`), tests in `tests/test_splines.py`. Results in
`results/phase1_spline_tests.json`, plot in `figures/phase1_spline_convergence.png`.
`pytest tests/test_splines.py`: **4 passed**. All in float64, seed 0.

- **Grid:** G intervals on [-1,1] plus k extra knots on each side, giving G+k basis functions.
  Basis evaluated by the Cox–de Boor recursion (standard textbook B-spline math).
- **(a) Partition of unity:** max |sum_i B_i(x) − 1| over 20001 points on [-1,1] is
  ≤ 4.4e-16 for every k ∈ {1,2,3}, G ∈ {3,5,10,50,100}, i.e. round-off.
- **(b) Polynomial reproduction (G=5):** degrees 0..k reproduced to ≤ 2.4e-15. A negative
  control, degree k+1, is **not** reproduced (k=3, x^4: error 9.0e-4), so the test can fail.
- **(c) Convergence, sup-norm error of a least-squares cubic fit (10000 random fit points),
  x-axis = G:**

  | G | sin(pi x) | J0(20x) |
  |---|---|---|
  | 5 | 4.64e-3 | 7.94e-1 |
  | 10 | 2.37e-4 | 3.18e-1 |
  | 20 | 1.37e-5 | 1.60e-2 |
  | 50 | 3.67e-7 | 2.50e-4 |
  | 100 | 2.39e-8 | 1.41e-5 |

  Slopes: sin(pi x) **−4.05** (G 5–100). J0(20x) **−4.38** over G 20–100 (range fixed before
  looking: J0(20x) has ~6 zeros per side, so G<20 cannot resolve it); −3.84 over all G.
  Both are consistent with the G^-(k+1) = G^-4 rate for cubic splines. The J0 slope is a bit
  steeper than −4 because G=20 is still only partly in the asymptotic regime (3 points in the
  fit). Its largest error sits at x ≈ 0, where J0(20x) bends most sharply — expected, since the
  error constant scales with the 4th derivative.
- **(d) Grid extension** on the paper's schedule, refitting a random coarse spline by least
  squares on the finer grid:
  - Nested grids (5→10, 10→20, 50→100): change ≤ 2.6e-15. The refit is exact, as it should be,
    because the coarse spline lies inside the fine spline space.
  - Non-nested grids (3→5, 20→50): relative sup change 0.82% and 0.31%. Expected, because the
    fine space can't represent the coarse spline exactly. **Worth noting for Phase 2:** the
    paper's schedule has two non-nested steps, so grid extension there slightly changes the
    function, not just its resolution.

### Deviations (Phase 1, Step 1)
- Fit points for the 1D tests are 10000 random U[-1,1] points (not 1000). These test the
  spline space itself, so data is kept plentiful, keeping data scarcity out of the rate.
- Added `pytest==9.1.1` to `requirements.txt` so the TA can run the tests.

### pykan consulted (Phase 1, Step 1)
- None. The spline code comes from the Cox–de Boor recursion and the paper's description of the
  grid (G=5 → −1, −0.6, …, 1.0, extended by k points per side).

### Steps 2–4: KAN layer, hand-checks (implementation done 2026-10-30; full run finished 2026-11-01)

**What was built**
- `src/kan_scratch.py`: `KANLayer` and `KAN`, written from Eq. 5 and Eq. 15–17 (Appendix I).
  Edge phi(x) = w_b·silu(x) + w_s·Σ c_i B_i(x). Init per Appendix I: w_s = 1,
  c ~ N(0, 0.1²), w_b Xavier-uniform. Grid update = uniform grid over [min, max] of each layer's
  inputs (Sec 2.5). Grid extension = least-squares refit onto the finer grid (Eq. 18).
  Parameter count = E·(G+k+2) (coefficients + w_b + w_s per edge); for [2,5,1] that is
  15(G+5), whose leading term is the paper's "15G".
- **Fast spline evaluation (`spline_eval`)**: only the k+1 non-zero basis functions per point
  (find the interval, then run Cox–de Boor on the 2k+2 local knots). Cost no longer grows with
  G. Measured: 0.84 s/step at G=100 vs 2.74 s/step for the dense version. Tested equal to the
  dense evaluation to 1e-12 for values AND gradients (`tests/test_kan.py`).
- `src/train.py`: shared loop. LBFGS settings, grid-update schedule, plateau stop, time budget.
- `src/functions.py`: the 5 toy functions; fixed data seeds (train seed 0, test seed 1).
- `src/mlp.py`: MLP baseline (tanh / silu / gauss activations).
- `tests/test_kan.py`: 5 more tests (local = dense, gradients, param count, nested extension
  keeps output, grid update covers data). **All 9 tests pass.**

**Hand-check 1 (full, 200 LBFGS steps, [2,5,1], G=5):** test RMSE mine vs pykan:
seed 0: 9.12e-4 vs 1.09e-3; seed 1: 7.56e-4 vs 7.20e-4; seed 2: 8.39e-4 vs 1.38e-3.
Same order of magnitude on every seed; mine is within the seed-to-seed spread of pykan's.
Remaining differences in setup (on purpose: I follow the paper, pykan uses its own defaults):
pykan initialises w_s = 1/sqrt(in_dim) and spline noise uniform·0.3/G, and uses a percentile grid.

**Diagnosis done during development (quick mode, 50 steps/grid), important for the report:**
in hand-check 2 the mean-based test RMSE rose sharply for G ≥ 50 (e.g. [2,1,1] G=100: 3.7e-2)
while the median-based RMSE kept falling (4e-6). Cause: 4 test points at the function's maximum
(x ≈ 0.5, |y| ≈ 1) give hidden activations just outside the hidden layer's grid (−0.357 vs
training max −0.364). At G=100 the grid cells are only 0.0075 wide, so the spline extrapolates
wildly there. Those 4 points carry 99.99999% of the squared test error. **pykan shows the same
effect** on the same data/schedule ([2,5,1], G=100: mean test RMSE 2.3e-2 with its default grid,
1.6e-2 with a uniform grid; mine 4.3e-2), so it's a property of the method, not a bug. This is
the "boundary effect" that Appendix L names to explain why mean-RMSE scaling is closer to G^-3.

**Hand-check 2, full (interpolation threshold; 2026-11-01, 1 seed, 200 LBFGS steps per grid,
G = 3…1000, 1000 train / 1000 test, x-axis = G).** Files: `results/phase1_handcheck2*.csv/json`,
`figures/phase1_handcheck2_threshold.png`. Run time 39.5 min.
- **Parameter count:** mine = E·(G+k+2) = 15(G+5) for [2,5,1]; the paper's "15G" is its leading
  term (e.g. G=100: 1575 vs 1500). Setting 15(G+5) = 1000 gives G ≈ 62 (paper's estimate: 67).

  | G | [2,5,1] train | test (mean) | test (median) | [2,1,1] train | test (mean) | test (median) |
  |---|---|---|---|---|---|---|
  | 3 | 1.33e-3 | 1.62e-3 | 8.26e-4 | 1.54e-2 | 1.55e-2 | 7.73e-3 |
  | 5 | 6.82e-4 | 7.62e-4 | 4.33e-4 | 5.97e-3 | 6.04e-3 | 3.28e-3 |
  | 10 | 2.07e-4 | 2.70e-4 | 1.37e-4 | 2.84e-4 | 3.80e-4 | 1.04e-4 |
  | 20 | 1.35e-4 | **2.65e-4** | 1.06e-4 | 1.80e-5 | 3.98e-4 | 7.45e-6 |
  | 50 | 8.16e-5 | 1.99e-3 | **1.04e-4** | 5.44e-6 | 4.90e-3 | 1.50e-6 |
  | 100 | 4.62e-5 | 1.43e-2 | 1.09e-4 | 2.44e-6 | 3.67e-2 | 6.87e-7 |
  | 200 | 1.25e-5 | 8.66e-2 | 1.18e-4 | 1.32e-6 | 2.00e-1 | 7.14e-7 |
  | 500 | 1.85e-6 | 1.93e-1 | 1.17e-4 | 4.99e-7 | 3.76e-1 | **6.60e-7** |
  | 1000 | 5.95e-8 | 1.97e-1 | 1.16e-4 | 1.50e-7 | 4.42e-1 | 6.99e-7 |

- **Train RMSE falls at every G** (to 6e-8 at G=1000): the optimizer keeps working; the test
  curve is not limited by training.
- **Median-based test RMSE of [2,5,1] bottoms out at G = 50** and then rises slightly, which
  matches the paper's observed ~50 and sits just below the predicted 62–67. Past the threshold,
  train keeps falling while the median test error stays flat: classic interpolation regime.
- **Mean-based test RMSE bottoms out much earlier (G = 10–20)** and then rises by 3 orders of
  magnitude. This is the boundary effect from the development diagnosis (a handful of test
  points just outside a hidden layer's grid range), not overfitting of the bulk: the median
  barely moves. So "where test loss is best" depends on mean vs median; the paper's G ≈ 50
  agrees with the median view.
- **[2,1,1]** (E = 3, threshold 3(G+5)=1000 → G ≈ 328): median test keeps falling until G ≈ 100
  and is flat from there (6.6–7.1e-7), i.e. it saturates before the threshold. Over G 3→50 the
  median falls ~5000×. The mean again bottoms out at G = 10.

**Base ablation, full ([2,5,1], G=5, 200 LBFGS steps, seed 0).** File:
`results/phase1_base_ablation.json`, `figures/phase1_base_ablation.png`.
- With silu base: test RMSE 9.12e-4 (N=150, 164.5 s). Without: 9.25e-4 (N=135, 168.4 s).
- Curves: without the base, RMSE is actually *lower* in the first 20 steps (step 5: 8.1e-3 vs
  1.9e-2) and the two meet by step 100.
- **So on this small problem, with LBFGS, the base makes no measurable difference.** Appendix G
  says the base helps training; that is not reproduced here. Likely reasons: [2,5,1] is shallow
  (2 layers), and LBFGS is far less sensitive to poor conditioning than first-order optimizers.
  Kept as a finding; not investigated further (outside the instructor-approved scope).

### Deviations (Phase 1, Steps 2–4)
- **Grid-refit sample points** = the layer's inputs plus a uniform sweep of 4(G+k) points over
  the new grid range. Eq. 18 only says x ~ p(x). With data alone, large G leaves basis functions
  with no samples, so least squares can't pin them down.
- **Optimizer is rebuilt after every grid update/extension.** LBFGS's curvature memory refers to
  the old coefficients.
- **Grid-update frequency** (not in the paper): every 5 steps during the first 50 steps of each
  stage. This is pykan `fit()`'s default, matched for a fair hand-check.
- **float64 everywhere** (pykan also set to float64 in the hand-check). Errors reach ~1e-7,
  close to float32's resolution for outputs of size ~e².
- **Hand-check 2 full uses 1 seed** (like the paper's Figure 19); [2,1,1] gets 5 seeds in Phase 2.

### pykan consulted (Phase 1, Steps 2–4) — every look at pykan's source
1. `kan/MultKAN.py` `fit()` (lines ~1408–1570): **why:** the paper gives no LBFGS settings or
   grid-update frequency (CLAUDE.md reason (c), matching settings for a fair comparison).
   **Learned:** LBFGS(lr=1, history_size=10, line_search_fn="strong_wolfe",
   tolerance_grad=1e-32, tolerance_change=1e-32, tolerance_ys=1e-32); grid update every
   stop_grid_update_step/grid_update_num = 50/10 = 5 steps for the first 50 steps.
2. `kan/LBFGS.py` constructor: **why:** same as 1. **Learned:** max_iter=20 per step (same as
   torch's LBFGS), so "one step" means the same amount of work in both.
3. `kan/KANLayer.py` `__init__` (lines ~44–112): **why:** to explain any hand-check mismatch
   (reason (b)). **Learned:** pykan inits scale_sp = 1/sqrt(in_dim) (paper says w_s = 1) and
   coefficient noise uniform·noise_scale/G, with noise_scale=0.3 by default (paper says
   N(0, 0.1²)). I kept the paper's values.
4. `kan/KANLayer.py` `forward()` (lines ~130–167): **why:** to read per-edge activations for
   the edge-function plot (reason (c)). **Learned:** returns postacts with shape (batch, out, in).
5. `kan/MultKAN.py` `update_grid_from_samples` and `KANLayer.update_grid_from_samples`
   (`get_grid`, lines ~169–203): **why:** debugging the boundary-effect mismatch (reason (b)).
   **Learned:** pykan's grid is grid_eps·uniform + (1−grid_eps)·percentile with grid_eps=0.02,
   i.e. 98% data-percentile based, with margin 0. **This differs from the paper's Sec 2.5,
   which describes a uniform grid over [min, max].** I kept the paper's uniform grid.
6. `MultKAN.refine()` fails after `speed()` (IndexError on `spline_preacts`) unless one forward
   pass with save_act=True runs first. Found while running pykan in the diagnosis; only affects
   the diagnostic script, not my code.
- Nothing was copied. My code's structure (local basis evaluation, per-layer refit with a sweep,
  one `fit()` for KAN and MLP) differs from pykan's.

---

## Phase 2 — Scaling reproduction (full run finished 2026-11-01, 17:36)

Code: `experiments/phase2_scaling.py`. Results: `results/phase2_table.md` (slope tables),
`results/phase2_slopes.json`, `results/phase2_kan_stages.csv`, `results/phase2_mlp_runs.csv`,
`results/phase2_runs/` (one JSON per run). Figures: `figures/phase2_scaling.png`,
`figures/phase2_mean_median_edges.png`. 400 runs (25 KAN, 375 MLP) on 2 cores; the last 383
(after a restart) took 4.6 h.

**Setup (every run):** domain [-1,1]^d, 1000 random train / 1000 random test points, one fixed
test set per function, float64, seeds 0–4. KANs: grid extension over G = 3…1000, 200 LBFGS steps
per grid (1800 total), grid update as in Phase 1. MLPs: depth {2,3,4} × width {5,10,20,50,100},
tanh (plus SiLU on exp_sin), LBFGS 600 steps. Parameter count: KAN N = E·(G+5).
Metrics: RMSE, both sqrt(mean sq. error) ("mean") and sqrt(median sq. error) ("median").

**Fit-range rule (decided by rule, not by eye):** G ≥ min_G (20 for J0(20x), from the Phase 1
resolution argument; 3 otherwise), N ≤ 1000 (= n_train), seed-averaged TRAIN RMSE still falling,
no divergence. Stricter variant: N ≤ 250 (in `phase2_table.md`).

### Results: all 5 seeds (the unfiltered numbers)

| function | shape | fit range G | slope vs N, mean RMSE | slope vs N, median RMSE | MLP tanh frontier slope |
|---|---|---|---|---|---|
| J0(20x) | [1,1] | 20–500 | +0.89 [0.79, 1.01] | **−4.39 [−4.42, −4.35]** | −1.19 [−1.30, −1.07] |
| exp(sin πx + y²) | [2,1,1] | 3–200 | +0.15 [−0.15, 0.64] | −1.81 [−2.80, −0.83] | −1.27 [−1.33, −1.21] |
| xy | [2,2,1] | 3–100 | −0.51 [−0.99, −0.01] | −1.23 [−2.32, −0.39] | −0.67 [−1.25, −0.15] |
| f5 | [4,2,1,1] | 3–50 | −0.87 [−2.03, 0.20] | −1.17 [−2.47, 0.08] | −0.66 [−0.73, −0.59] |
| f5 | [4,4,2,1] | 3–20 | −1.62 [−2.34, −0.65] | −2.16 [−2.86, −1.01] | (same MLPs) |

### Finding 1: many seeds get stuck (optimization, not approximation, limits the error)
Train RMSE per seed differs by 1–4 orders of magnitude for the multi-layer KANs:
- exp_sin [2,1,1]: seeds 3, 4 stuck from the start (train RMSE 0.59 / 0.63 at G=3 vs 0.015 for
  the other three, which reproduce hand-check 2 almost exactly).
- f5 [4,2,1,1]: seeds 0, 1, 3 stuck (train ≈ 0.25 at G=3 vs 0.004).
- f5 [4,4,2,1]: seed 4 stuck (0.13 vs 0.003 at G=3).
- xy [2,2,1]: seeds 1, 2, 4 plateau at train ≈ 2–6e-4 for G=10–50, seed 3 at ~1e-5, while seed 0
  reaches 1e-7.
- J0 [1,1] (one edge, no hidden layer): all 5 seeds identical.
Theorem 2.1 is about the best coefficients existing; it says nothing about LBFGS finding them.
Averaging stuck and good seeds flattens the slope, which is why the all-seed slopes are far from −4.

**Added after seeing this (stated as such):** a second table using only "converged" seeds,
defined on TRAIN error only: a seed is kept if its train RMSE is within 10× of the best seed's
at every G in the fit range (`STUCK_FACTOR` in the code). Test error is never used to pick seeds.
**10 of 25 KAN runs fail this test** (all of them multi-layer).

| function | shape | seeds kept | slope vs N, mean | slope vs N, median | slope vs N, train |
|---|---|---|---|---|---|
| J0(20x) | [1,1] | 5/5 | +0.89 [0.79, 1.01] | −4.39 [−4.42, −4.35] | −4.28 [−4.31, −4.24] |
| exp_sin | [2,1,1] | 3/5 | +0.26 [−0.19, 1.10] | −2.72 [−2.93, −2.31] | −2.66 [−2.85, −2.29] |
| xy | [2,2,1] | 1/5 | −0.82 (1 seed) | −3.11 (1 seed) | −3.08 (1 seed) |
| f5 | [4,2,1,1] | 2/5 | −2.42 [−2.79, −2.06] | −2.96 [−3.31, −2.62] | −3.02 [−3.38, −2.66] |
| f5 | [4,4,2,1] | 4/5 | −2.08 [−2.42, −1.61] | −2.72 [−2.94, −2.49] | −2.63 [−2.76, −2.45] |

### Finding 2: the boundary effect dominates mean-based RMSE
- Mean-based test RMSE rises after its best G for every function (best test G: J0 50, others 20),
  long before the interpolation threshold (J0 995, exp_sin 328, xy 162, [4,2,1,1] 86, [4,4,2,1] 33),
  while train RMSE keeps falling. Median-based test RMSE does not rise much (flat or still falling).
- Where the error sits (`phase2_mean_median_edges.png`, bottom row): for J0(20x) at G ≥ 100,
  ~100% of the squared test error comes from the 10% of test points with |x| > 0.9. For the other
  functions, 60–99% of it comes from the 18–32% of points in that edge band.
- Cause (same as the Phase 1 diagnosis): the grid is placed over the TRAINING range, so test
  points just outside it are extrapolated, and with tiny cells the spline extrapolates wildly.
- This is the paper's own explanation in Appendix L (boundary effects; median closer to G^−4).
  For J0 the median slope is −4.39 while the mean slope is positive.

### Finding 3: where −4 is reached
- **Only J0(20x) [1,1] reaches the reference** (median −4.39 [−4.42, −4.35], train −4.28) over
  G = 20–500. It is a single 1D spline (no composition, all seeds identical), so it behaves like
  the Phase 1 least-squares spline test (−4.38).
- Every multi-layer KAN gives about −2.6 to −3.1 (median or train, converged seeds), i.e. closer
  to G^−3, the rate the paper reports for [2,1,1] with mean RMSE (Appendix L). None reaches −4.
- exp_sin, converged seeds: median RMSE falls steeply from G=10 to 50 and then flattens at ~1e-6
  from G=100 (`phase2_kan_stages.csv`), which lowers the fitted slope. No tested explanation yet.

### Finding 4: KAN vs MLP (paper-style sweep, NOT matched N; Phase 3 does matched N/time)
- Best test RMSE (geo-mean over seeds), KAN all seeds / converged seeds vs best MLP (tanh):
  J0: 1.05e-4 / same (N=55) vs 9.8e-4 (D4W20, N=901).
  exp_sin: 3.1e-3 / 1.2e-4 (N=75) vs 1.15e-3 (D4W20, N=921).
  xy: 7.3e-5 / 1.1e-6 (N=150) vs 5.3e-4 (D2W10, N=41).
  f5: [4,4,2,1] 1.1e-3 / 2.8e-4 (N=650) vs 5.5e-2 (D4W20, N=961).
- With stuck seeds included, the MLP beats the KAN on exp_sin (1.15e-3 vs 3.1e-3). Converged
  KANs win everywhere, by ~10× (J0, exp_sin) to ~200–1000× (xy, f5).
- MLP frontier slopes are −0.66 to −1.27; MLPs level off around 1e-3 on J0/exp_sin, and bigger
  MLPs don't help on xy (only 2 configs on the frontier). Sharma & Kaplan's (k+1)/d with k=1 gives
  −2 (d=1), −1 (d=2), −0.5 (d=4); tanh isn't piecewise linear, so that is only a rough reference.
  exp_sin (−1.27) and f5 (−0.66) are near it; J0 (−1.19) is shallower than −2.
- SiLU MLP on exp_sin: slope −0.72 [−0.76, −0.68], best 1.20e-3 (D4W50): no better than tanh.

### Comparison with the paper (ground truth 3)
- Fig. 5 shows KAN test RMSE close to the N^−4 line for all five functions. I reproduce this only
  for J0(20x), and only with median-based RMSE. Multi-layer KANs give ≈ −3 (converged seeds,
  median) and much flatter with all seeds or mean RMSE.
- Appendix L / Fig. 19: [2,1,1] closer to G^−3 with mean RMSE, closer to G^−4 with the median.
  Same direction here (median steeper than mean), but my mean slope is flat because my fit range
  reaches G=200, where the boundary effect is large.
- Possible reasons for the gap (not tested): the paper doesn't say how many seeds Fig. 5 uses or
  whether it shows the best run; it doesn't say how the fit range is chosen; my grid is uniform
  over the data range (paper Sec 2.5), whereas pykan's default uses data percentiles.

### Deviations (Phase 2)
- **Function 4 (100-dim) not run** (CLAUDE.md: core = 1, 2, 3, 5).
- **Function 5:** ran [4,2,1,1] and [4,4,2,1] (the paper gives three shapes); formula from the
  text (with π and 1/2), not Fig. 5's label.
- **MLP steps 600, not 1800** (measured: 600 → 1800 steps improves test RMSE by only 0.8% / 2.8%,
  at 3× the cost; see STATUS.md).
- **MLP depths {2,3,4}**, not {2,3,4,5} as CLAUDE.md suggested. Set in an earlier session; the
  reason wasn't recorded. It cuts the MLP sweep by a quarter. Limitation: depth-5 MLPs untested.
- **SiLU MLPs only on exp_sin** (CLAUDE.md: "also try SiLU for one function").
- **Train/test sizes 1000/1000**, random U[-1,1]^d (the paper doesn't state them for Fig. 5).
- **Plateau stop:** a stage stops once the training loss changes by < 1e-12 (relative) for 20
  steps (LBFGS has converged; more steps repeat the same value). No MLP run stopped early;
  28 of 225 KAN grid stages did: J0 at G = 10, 20, 500, 1000 (all seeds), and a few stages at
  G ≥ 100 for xy (1 seed) and f5 (4 runs). Inside the fit ranges this affects only J0 at G = 20
  and 500, where the loss had already stopped changing, so the slopes aren't affected.
- **Fit range by rule** (above); J0's G ≥ 20 cut-off and the converged-seeds table were added
  when analysing the full run (the cut-off reuses the Phase 1 rule).

### pykan consulted (Phase 2)
- None.

---

## Phase 3 — Matched comparison + Adam stress test (full run finished 2026-11-01, 19:40)

Code: `experiments/phase3_fair.py`. Results: `results/phase3_table.md`, `results/phase3_summary.json`,
`results/phase3_matched_params.csv`, `results/phase3_matched_time.csv`, `results/phase3_adam_runs.csv`,
`results/phase3_runs/`. Figures: `figures/phase3_matched_params.png`, `phase3_matched_time.png`,
`phase3_adam_vs_lbfgs.png`. 200 runs, 2.1 h. Functions exp(sin πx + y²) ([2,1,1]) and xy ([2,2,1]);
same data, domain and test set as Phase 2; 5 seeds; test RMSE = sqrt(mean sq. error), geo-mean
over seeds, unless stated.

The **paper's comparison** (same depth/width, Table 6) is only quoted in `phase3_table.md` (P),
never mixed with mine. Same depth/width does not mean the same N.

### M1: matched parameter count (KAN = Phase 2 run at G; MLP depth 3 tanh, width chosen so N matches, LBFGS 600 steps)

| function | N (KAN/MLP) | KAN all seeds | KAN converged seeds | MLP |
|---|---|---|---|---|
| exp_sin | 45 / 51 | 6.9e-3 | 3.8e-4 | 5.4e-3 |
| exp_sin | 75 / 67 | 3.1e-3 | 1.2e-4 | 3.2e-3 |
| exp_sin | 165 / 177 | 6.4e-3 | 3.9e-4 | 2.0e-3 |
| exp_sin | 315 / 301 | 2.7e-2 | 4.0e-3 | 1.7e-3 |
| xy | 90 / 85 | 1.1e-4 | 3.0e-6 | 7.8e-4 |
| xy | 150 / 151 | 7.3e-5 | 1.1e-6 | 6.8e-4 |
| xy | 330 / 337 | 8.5e-5 | 2.6e-6 | 6.9e-4 |
| xy | 1230 / 1255 | 6.2e-4 | 2.6e-4 | 5.9e-4 |

(full table: `phase3_table.md`; converged seeds = exp_sin 0,1,2; xy 0 only, same rule as Phase 2.)
- **xy:** the KAN wins at matched N from N ≈ 60 to ≈ 630 even with all seeds (2–9×); with the
  one converged seed, by up to ~600×.
- **exp_sin, all seeds:** KAN ≈ MLP at N ≤ 75, and the MLP wins from N ≈ 165 on. Converged seeds:
  the KAN wins by 5–28× for N = 30–165.
- **Large N:** the MLP wins from N ≈ 315 (exp_sin) and N ≈ 3000 (xy; at N ≈ 1230 they tie), because
  the KAN's mean test RMSE blows up (boundary effect, Phase 2 Finding 2). The MLP's error barely
  changes with N (≈ 1e-3 / 6e-4).
- So the KAN advantage at matched N is real but **confined to small N, and depends on not getting
  stuck**: with all seeds it holds on xy, not on exp_sin.

### M3: matched N AND matched time
- The MLP converges well within the KAN's time: 600 LBFGS steps take ~40 s on average; the KAN
  needs 41 s (exp_sin) / 64 s (xy) to finish just its first grid (G=3), and 221 s / 317 s on average
  to reach the G values in the table. So the "MLP stopped at the KAN's time" column equals
  the 600-step column everywhere except exp_sin G=3 (6.03e-2 vs 5.95e-2): at matched N the time
  budget practically never limits the MLP, so matching time as well doesn't change the M1 picture.

### M2: matched wall-clock (from the Phase 2 error-vs-time curves; MLP config chosen by TRAIN RMSE)

| function | budget | KAN all seeds | KAN converged | MLP (chosen) |
|---|---|---|---|---|
| exp_sin | 10 s | 7.0e-2 | 1.6e-2 | 1.3e-3 (D4W20) |
| exp_sin | 100 s | 6.9e-3 | 3.8e-4 | 1.2e-3 (D4W50) |
| exp_sin | 300 s | 9.2e-2 | 2.3e-2 | 1.2e-3 (D4W50) |
| xy | 10 s | 2.3e-3 | 1.1e-3 | 5.4e-4 (D2W10) |
| xy | 100 s | 3.4e-4 | 2.9e-5 | 5.3e-4 (D2W10) |
| xy | 300 s | 1.2e-4 | 1.5e-5 | 5.3e-4 (D2W10) |

- **Short budgets (≤ 30 s): the MLP wins on both functions.** The KAN is still on its coarse grids.
- **exp_sin:** with all seeds the MLP wins at every budget; only the converged seeds beat it, and
  only around 100 s.
- **xy:** the KAN wins at 100–300 s (all seeds 1.6–4×, converged 18–36×).
- At long budgets the KAN gets worse again: the KAN run follows the full grid schedule, and by
  then it is at G ≥ 200 where the boundary effect dominates. I don't pick the KAN's best G by test
  error (that would use the test set); picking by train error would pick the largest G.
- Training cost per step: KAN [2,1,1] ≈ 0.2 s/LBFGS step at G=3 vs ≈ 0.06–0.07 s for the matched
  MLPs (1 thread). Consistent in direction with the paper's admission that KANs train slower.

### S: stress condition, Adam + fixed grid (Appendix B) vs LBFGS + grid extension
Each G trained from scratch with Adam (lr 1e-3, full batch, 10000 steps), grid size fixed (grid
position still updated to the data range during the first 50 steps, as everywhere).

| function | G | N | Adam train | Adam test | LBFGS+ext test (Phase 2) |
|---|---|---|---|---|---|
| exp_sin | 5 | 30 | 4.3e-2 | 5.1e-2 | 3.8e-2 |
| exp_sin | 20 | 75 | 1.6e-1 | 2.2e-1 | 3.1e-3 |
| exp_sin | 100 | 315 | 6.7e-1 | 1.9e+0 | 2.7e-2 |
| xy | 5 | 60 | 7.2e-4 | 7.4e-4 | 3.3e-4 |
| xy | 20 | 150 | 5.4e-2 | 8.4e-2 | 7.3e-5 |
| xy | 100 | 630 | 5.7e-2 | 4.3e-1 | 1.8e-4 |

- **With Adam on a fixed grid the KAN gets WORSE as G grows**: test slopes vs N over G = 3–100 are
  +1.41 [0.97, 1.77] (exp_sin) and +2.59 [2.41, 2.78] (xy), vs −0.40 / −0.51 for LBFGS + grid
  extension (all seeds, mean RMSE). The train error rises too, so this is an optimization failure,
  not overfitting.
- Curves: at G=50 Adam's train RMSE flattens at 0.74 (exp_sin, seed 0) after ~5000 steps and stays
  there; at G=5 it is still falling at step 10000 (not converged). Best Adam KAN: G=5 for both.
- Adam MLPs (depth 3, same optimizer): best test RMSE 5.0e-3 (exp_sin, W100) and 6.8e-4 (xy, W100),
  frontier slopes −0.36 / −0.21. **Under Adam the MLP beats the KAN on exp_sin (5.0e-3 vs 5.1e-2)
  and roughly ties on xy (6.8e-4 vs 7.4e-4).**
- **Answer to research question (b):** no, the KAN scaling does not survive Adam on a fixed grid;
  it reverses. The paper's scaling results depend on LBFGS + grid extension (coarse-to-fine
  training), which the paper itself says (end of Sec 4, Appendix B).

### Deviations / limitations (Phase 3)
- **Matched-N MLP depth fixed at 3** (width varied to match N). The Phase 2 sweep (all depths) is the
  broader MLP comparison.
- **Adam: one learning rate (1e-3), 10000 steps, not tuned.** Appendix D's 10000 steps per grid size.
  Small-G runs hadn't converged at 10000 steps, and a smaller lr or longer training might help at
  large G; untested. This is a limitation of the stress test.
- **Matched time uses Phase 2's curves** (no extra training). Timings are with 1 torch thread per run
  and 2 runs in parallel on a 2-core laptop, so absolute seconds are machine-specific.
- **Converged-seeds columns** added after Phase 2's analysis, same train-error rule.

### pykan consulted (Phase 3)
- None.

---

## Phase 4 — Catastrophic forgetting (optional; full run finished 2026-11-01, 20:06; +1 diagnostic 20:15)

Code: `experiments/phase4_forgetting.py`. Results: `results/phase4_forgetting.csv/.json`,
`results/phase4_runs/` (40 runs: 8 models × 5 seeds). Figure: `figures/phase4_forgetting.png`.
Run time 1548.6 s for the first 35 runs + 82 s for the 5 diagnostic runs.

**Setup (Appendix Q, Fig. 21–22):** 5 Gaussian peaks (centres −0.8…0.8, σ = 0.05, height 1) on
[−1,1]; 1000 random training points split into 5 regions, shown one region at a time (5 phases,
left to right); LBFGS 100 steps per phase; KAN grids fixed on [−1,1] (no grid update, since moving
the grid to the current region would itself erase the others). Error = RMSE on each region of a
2001-point grid. **Forgetting** of region i = RMSE_i after phase 5 − RMSE_i right after phase i,
averaged over regions 1–4 (0 = nothing forgotten). Mean ± std over 5 seeds.

| model | N | forgetting | RMSE when learned | final RMSE, all regions |
|---|---|---|---|---|
| KAN [1,1] G=200 (paper's Fig. 21 model) | 205 | 0.17 ± 0.05 | 3.9e-4 | 0.17 |
| KAN [1,1] G=200, no silu base | 204 | 0.22 ± 0.02 | 2.1e-4 | 0.23 |
| **KAN [1,1] G=200, w_s and w_b frozen** (diagnostic) | 203 | **8.2e-5 ± 5e-5** | 2.0e-5 | 1.6e-4 |
| KAN [1,5,5,1] G=200 (Fig. 22) | 7175 | 0.05 ± 0.01 | **0.44 (never fits)** | 0.48 |
| KAN [1,5,5,1] G=10 (Fig. 22) | 525 | 0.41 ± 0.06 | 3.7e-4 | 0.42 |
| MLP [1,64,64,1] tanh | 4353 | 9.1 ± 7.2 | 1.9e-3 | 10.4 |
| MLP [1,200,1] gauss, local activation (my test) | 601 | 16.6 ± 15.6 | 2.7e-3 | 17.1 |
| MLP [1,64,64,1] gauss, local activation (my test) | 4353 | 3.5 ± 1.8 | 2.1e-3 | 3.3 |

**Findings**
- **KAN [1,1] forgets ~50× less than the tanh MLP** (0.17 vs 9.1), and the figure shows it keeps every
  earlier peak's shape (Fig. 21's qualitative claim reproduced). But it is not zero: earlier peaks
  get taller with each phase (up to ~1.5 in the no-base version).
- **Cause, found with a diagnostic added after the first run:** w_s and w_b are single numbers per
  edge that scale the whole edge function, i.e. global parameters. Retuning them on a new region
  rescales the old peaks. With both frozen at their initial values (only the local spline
  coefficients train), forgetting drops to 8e-5, i.e. effectively zero. So the no-forgetting
  property belongs to the local spline coefficients on a fixed grid; the paper's redundant
  trainable scales (Eq. 15, Appendix I) partly break it. The silu base is a second global part,
  but removing it alone doesn't help (0.22), because w_s still rescales.
- **Deeper KAN (Fig. 22):** [1,5,5,1] at G=10 forgets 0.41, more than [1,1] (0.17): the deep KAN
  partially loses the effect, as Fig. 22 shows. At G=200 the deep KAN never fits even its current
  region in 100 LBFGS steps (RMSE 0.44 while learning), so its low "forgetting" (0.05) means
  nothing: there was nothing to forget.
- **My original test (local activations in an MLP):** MLPs with Gaussian units exp(−z²) still forget
  badly (3.5 and 16.6, vs 9.1 for tanh). So "local activation" in this simple form does NOT prevent
  forgetting. Likely reason (consistent with the frozen-scale result): a Gaussian unit is local in
  z = w·x + b, but w and b are trainable and shared by all inputs, so training on a new region moves
  every unit; KAN splines are local in the INPUT itself, with fixed grid positions. This refines the
  authors' caveat (Appendix Q: "local activation functions rather than the KAN architecture"):
  what matters is fixed, input-space locality of the trainable parameters, which a plain
  Gaussian-activation MLP does not have.
- Related work: Yu et al. (2024) report KANs forget MORE than MLPs in class-incremental learning on
  real data. Consistent with the deeper-KAN result here: the toy effect needs a shallow KAN.

### Deviations (Phase 4)
- Settings the paper doesn't give: peak centres/width, 1000 train points, 100 LBFGS steps per phase,
  fixed grid (see docstring). The paper's Fig. 21 uses its own pykan defaults, which I didn't consult.
- The "scales frozen" model was added after seeing the first full run (stated as such). It's a
  diagnostic for the cause, grounded in the paper's own description of w_s, w_b as redundant.
- Only 100 LBFGS steps per phase; the [1,5,5,1] G=200 KAN might fit with more steps (untested).

### pykan consulted (Phase 4)
- None.

---

## Phase 5 — Final outputs (2026-11-01)

- `run_all.py --quick` measured on an idle CPU: **4.1 min** for all 5 phases (budget 10 min), all OK.
  No trimming needed.
- Full-run times recorded in `results/runtimes.json` (total ≈ 9.4 h). Phases 1, 2 and 4 ran in more
  than one sitting; each part is listed in the `note` field. The Phase 1 number for hand-check 1
  is the sum of its measured training times (it was run on 2026-10-30, outside `run_all.py`).
- Figures re-built from saved results with `make_figures.py` (both modes, ~30 s each).
- **Submission package also contains `tests/`**, beyond CLAUDE.md's list: Phase 1 and
  `make_figures.py` import `tests/test_splines.py` (ground truth 0), so leaving it out would break
  the TA's `run_all.py --quick` and `make_figures.py`.
- Excluded from the package: the venv, `__pycache__/`, the paper PDF, `CLAUDE.md`, `STATUS.md`,
  `status.py`, `REPORT_NOTES.md`, the proposal files, `data/`, `model/` (pykan checkpoints from
  Phase 0), `requirements-optional.txt` and the run log `results/full_run_phases2-4.log`.
