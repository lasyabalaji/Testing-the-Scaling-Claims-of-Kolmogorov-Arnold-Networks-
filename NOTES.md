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
  NOTES.md  .gitignore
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
- `run_all.py` and `make_figures.py` exist from Phase 0 because the project plan's "the TA will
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
- Renamed the project-plan file to an all-caps name. Windows is case-insensitive so the old name worked
  locally, but it would be ignored on Linux/macOS and on a case-sensitive checkout.
- Copied the paper PDF from `../ML6140-Project/` into `papers/` as
  `KAN_ICLR2025_camera_ready.pdf`, since the project plan names `papers/` as the primary source.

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
  for the scaling experiment; this is the default the project plan records from Appendices D, G, L.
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
- `model.speed()` must be called before any custom-loop timing comparison (the project plan), which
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
   grid-update frequency (the project plan reason (c), matching settings for a fair comparison).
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
- **Function 4 (100-dim) not run** (the project plan: core = 1, 2, 3, 5).
- **Function 5:** ran [4,2,1,1] and [4,4,2,1] (the paper gives three shapes); formula from the
  text (with π and 1/2), not Fig. 5's label.
- **MLP steps 600, not 1800** (measured: 600 → 1800 steps improves test RMSE by only 0.8% / 2.8%,
  at 3× the cost; see STATUS.md).
- **MLP depths {2,3,4}**, not {2,3,4,5} as the project plan suggested. Set in an earlier session; the
  reason wasn't recorded. It cuts the MLP sweep by a quarter. Limitation: depth-5 MLPs untested.
- **SiLU MLPs only on exp_sin** (the project plan: "also try SiLU for one function").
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
- **Submission package also contains `tests/`**, beyond the project plan's list: Phase 1 and
  `make_figures.py` import `tests/test_splines.py` (ground truth 0), so leaving it out would break
  the TA's `run_all.py --quick` and `make_figures.py`.
- Excluded from the package: the venv, `__pycache__/`, the paper PDF, the project plan, `STATUS.md`,
  `status.py`, `REPORT_NOTES.md`, the proposal files, `data/`, `model/` (pykan checkpoints from
  Phase 0), `requirements-optional.txt` and the run log `results/full_run_phases2-4.log`.

---

## Post-checkpoint: response to the checkpoint feedback (2026-11-23)

Feedback received:
- **[major]** "Don't drop the failed fits or hide the cost of restarts when comparing methods.
  Those failures seem part of the result here."
- **[minor]** "Good that the approximation-rate claim is now qualified. Keep one bounded
  grid/optimizer comparison and explain what limits the observed rate."

### What changed in the code (done 2026-11-23, analysis on the saved checkpoint runs; no retraining)
- **New `experiments/failures_restarts.py`** (runs at the end of Phase 3's aggregation, so
  `run_all.py` and `make_figures.py` both rebuild it). Outputs: `results/failures_restarts.md/.json`,
  `results/failure_rates.csv`, `figures/failures_every_seed.png`, `figures/restarts_matched_time.png`.
- **One failure rule for every model family** (KAN LBFGS, KAN Adam, MLP LBFGS, MLP Adam): a run
  fails at a configuration if it diverged or its TRAIN RMSE is > 10× the best seed's at that same
  configuration. It's the same 10× threshold the checkpoint used (picked then, after first seeing
  stuck runs), now **frozen** for the rerun. Train error only. The worst/best train-RMSE ratio is
  listed for every configuration, so a reader can apply a different threshold. For the stuck KAN
  configurations the ratio is in the hundreds to hundreds of thousands, so the count barely
  depends on the exact threshold.
- **Restarts are now a separate method with their cost charged.** I changed the checkpoint plan
  ("best of 3 restarts, picked by training error"): best-of-R no longer *replaces* the single-run
  numbers. It is reported **next to** them, with cost = R × one run's training time. In the
  matched wall-clock comparison, the R restarts share one budget T (T/R each). It's estimated from
  the 5 saved seeds by taking all C(5,R) subsets, so no extra training was needed.
- **The "converged seeds" columns were removed from every KAN-vs-MLP table and plot** (Phase 3 M1/M2).
  Phase 2 keeps its converged-seeds table only as a labelled diagnostic ("never compare against MLPs").
- **Bounded optimizer check:** the Adam stress test sweeps exactly lr ∈ {1e-4, 1e-3, 1e-2}. For
  each model size it uses the lr with the lowest train RMSE, for KANs and MLPs alike. Nothing else
  is added. (Code ready; the new lrs are not run yet, see "Still to do".)
- **Boundary fix (code ready, not run yet):** `fit(..., input_domain=(-1, 1))` keeps the first
  layer's grid covering [-1, 1] during grid updates. Hidden layers still follow their activations.
  New KAN runs carry `grid_keeps_domain: true` and a `_dom` file suffix. Until they exist, every
  aggregation falls back to the checkpoint runs, prints a warning, and writes which version it
  used into each table.

### Results from the saved checkpoint runs (all 5 seeds; `results/failures_restarts.md`)

**1. Failures are mostly a KAN property** (failed runs / all runs, pooled over sizes and grids):

| family | bessel | exp_sin | product | four_var |
|---|---|---|---|---|
| KAN, LBFGS + grid extension | 0/45 (0%) | 20/45 (44%) | 30/45 (67%) | 41/90 (46%) |
| MLP, LBFGS (Phase 2 sweep) | 2/75 (3%) | 1/150 (1%) | 0/75 (0%) | 0/75 (0%) |
| MLP, LBFGS, matched N | – | 4/45 (9%, only widths 3) | 0/45 | – |
| KAN, Adam fixed grid (lr 1e-3) | – | 10/30 (33%) | 1/30 (3%) | – |
| MLP, Adam (lr 1e-3) | – | 0/25 | 0/25 | – |

- The single-edge [1,1] KAN never fails. Every KAN with a hidden layer does, often.
- Failures are mostly decided at the start: exp_sin seeds 3 and 4 and four_var [4,2,1,1] seeds 0, 1 and 3
  are already stuck at G=3, and grid extension never rescues them.

**2. Matched parameter count, with restart cost** (test RMSE, geo-mean; cost = total training seconds):
- exp_sin, G=20 (N=75 vs 67): single run KAN 3.14e-3 vs MLP 3.21e-3 (a tie). Best of 3:
  KAN 1.08e-4 (511 s) vs MLP 2.42e-3 (90 s). KAN wins 22× in error, at 5.7× the compute.
- product, G=20 (N=150 vs 151): single run KAN 7.30e-5 vs MLP 6.80e-4. KAN already wins
  without restarts. Even with best of 3, P(the kept run is a failure) = 40%.
- At large G (≥ 100 for exp_sin, ≥ 500 for product) the MLP wins even against KAN best-of-3.

**3. Matched wall-clock with restarts paid from the same budget** (`figures/restarts_matched_time.png`):
- exp_sin: the MLP wins at every budget except T = 300 s, where KAN best-of-2 (2.79e-4) and
  best-of-3 (3.81e-4) beat the MLP (1.16e-3). The single KAN run at 300 s is much worse (9.2e-2).
  **Caveat:** part of this is not the restart itself. Each restart at T/R stops earlier in the
  fixed grid schedule (G = 20 or 10 instead of 200), which happens to be closer to the
  best-test G. The fixed schedule overshoots, and restarts cut it short.
- product: the MLP wins for T ≤ 30 s and at 1000 s (the KAN has reached G=1000 and overfits).
  The KAN wins at 100–300 s (single run 1.2e-4 vs 5.3e-4 at 300 s; best of 2: 3.6e-5).

**4. What limits the observed rate** (slopes vs N in RMSE units, same fit range as Phase 2):

| function | train, all seeds | train, best seed | test mean | test median | failed in range | sq. error in edge band (share of points) |
|---|---|---|---|---|---|---|
| bessel [1,1] | −4.28 | −4.33 | +0.89 | −4.39 | 0% | 100% (10%) |
| exp_sin [2,1,1] | −1.90 | −2.85 | +0.15 | −1.81 | 40% | 84% (18%) |
| product [2,2,1] | −1.33 | −3.08 | −0.51 | −1.23 | 67% | 73% (18%) |
| four_var [4,2,1,1] | −1.58 | −3.38 | −0.87 | −1.17 | 60% | 61% (32%) |
| four_var [4,4,2,1] | −2.30 | −2.74 | −1.62 | −2.16 | 20% | 65% (32%) |

Reading, from the largest effect to the smallest:
1. **Boundary extrapolation** sets the mean-based test RMSE. For bessel, train and median slopes are
   −4.3 to −4.4, but the mean test slope is +0.9: 100% of the squared error comes from the 10% of
   test points in the edge band, and mean/median test RMSE ≈ 3.5 × 10^6 at G=500. The
   approximation is fine and the error comes from extrapolation. This is what the pending
   grid-domain fix addresses.
2. **Optimization failures** (stuck seeds) account for the gap between the all-seed train slope
   and the best-seed train slope: −1.3 vs −3.1 for product, −1.9 vs −2.9 for exp_sin. They are
   a property of training multi-layer KANs with this recipe, not noise.
3. **Even the best seed stays at about −2.7 to −3.4 for KANs with a hidden layer**, against −4.3 for the 1D
   spline test and the [1,1] KAN. Possible reasons: the fit range starts at G=3 (pre-asymptotic)
   and ends near the data limit; 200 LBFGS steps per grid may not reach the ideal coefficients
   that Theorem 2.1 assumes; and the paper itself reports ≈ G^−3 for [2,1,1] (Appendix L). The
   best-seed slope is a minimum over 5 seeds, so it is optimistic and has no CI.

### Still to do (needs long runs; run in a separate PowerShell window, one after the other)
1. Phase 2 KAN rerun with the boundary fix: 25 KAN jobs. The MLP jobs are reused, since the grid doesn't affect
   them. ≈ 2.9 h with 2 workers (from saved run times: 5.7 h single-worker).
2. Phase 3: Adam KANs with the fix at lrs 1e-4, 1e-3 and 1e-2 (180 jobs), plus Adam MLPs at 1e-4
   and 1e-2 (100 jobs). ≈ 4 h with 2 workers. Matched MLPs are reused.
3. Then `make_figures.py`, update these notes with the new numbers (does the boundary fix close
   the mean-vs-median gap? does the failure rate change?), and update README, REPORT_NOTES and the
   submission package.

### pykan consulted (post-checkpoint)
- `kan/MultKAN.py`, `refine()` and `initialize_from_another_model()`: **why:** `refine()` crashed
  with IndexError after `model.speed()`. **Learned:** refine fits the new grid to cached
  activations (`spline_preacts`), which `speed()` stops saving, so the pykan check sets
  `save_act = True` and runs one forward pass before each `refine()`. Used only in
  `experiments/pykan_stuck_check.py` (reference runs); nothing copied into `src/`.
- 2026-11-26, design-level comparison of pykan 0.2.8 (`KANLayer.py`: `__init__`, `forward`,
  `update_grid_from_samples`, `initialize_grid_from_parent`; `spline.py`: `curve2coef`, `extend_grid`;
  `MultKAN.py`: `__init__`, `fit`) with `src/kan_scratch.py` and `src/train.py`. **Why:** debug a mismatch
  (pykan gets stuck less often than mine on product: 3/10 vs 4/5, and its best train RMSE is about 7x lower).
  Nothing copied; no code changed. **Same in both:** Eq. 15 edge = w_b*silu + w_s*spline, sums at nodes,
  uniform grid on [-1,1] with k extra knots per side, least-squares refit, LBFGS (lr 1, history 10,
  strong Wolfe, tolerances 1e-32), grid update every 5 steps for the first 50 steps.
  **Differences (candidate causes, untested):**
  1. *Grid placement:* pykan's grid update uses `grid_eps = 0.02`, i.e. 98% percentile-based (more knots
     where data is dense) and grid extension keeps that non-uniform shape. Mine stays uniform over
     [min, max] (paper Sec 2.5 says uniform). Most likely cause for hidden layers, whose activations are
     not uniformly spread.
  2. *Initialisation:* pykan's spline starts as near-zero noise (uniform, scale 0.3/G, fitted by least
     squares), w_s = 1/sqrt(in_dim), w_b ~ U(-1,1)/sqrt(in_dim). Mine follows Appendix I literally:
     c ~ N(0, 0.1^2), w_s = 1, w_b Xavier. So my splines start larger.
  3. *Optimizer after a grid update:* pykan keeps the same LBFGS object (its curvature history spans the
     update); mine rebuilds LBFGS after each update (reasoning in `src/train.py`).
  4. *Refit sample points:* pykan uses the training activations only; mine adds a uniform sweep.
  5. pykan has extra node/subnode affine parameters, but they are frozen at scale 1 / bias 0 by default
     (`affine_trainable=False`), so they don't change the function.
  **Follow-up test of difference 1** (`experiments/pykan_grid_check.py`, `run_all.py --phase 7`): official
  pykan on product with ONLY `grid_eps = 1.0` (uniform grid, like mine) changed, same data, seeds 0–9,
  G = 3, 5, 10, 20, same failure rule. Grounded in the paper: Sec 2.5 describes a uniform grid. My own
  code is not changed; this is a diagnosis, not a tuning step. Results: `results/pykan_grid_check.md`.

### Ground-truth check queued: does official pykan get stuck too?
`experiments/pykan_stuck_check.py`: pykan [2,1,1] on exp_sin and [2,2,1] on xy, 10 seeds, the
same data and test set, G = 3, 5, 10, 20, 200 LBFGS steps per grid. It reports the failure rate
under the same rule as `failures_restarts.py`. If pykan fails about as often as my KAN, the
stuck seeds belong to the method, not to my implementation, and the gap to the paper's
"close to N^-4" is a replication finding, not a bug. Runs after the overnight queue (~40 min).

### Final post-checkpoint runs and scope decision (2026-11-23, evening)
**What was rerun with the boundary fix (all 5 seeds):** J0(20x) [1,1], exp_sin [2,1,1], product [2,2,1].
**Skipped, by the user's decision to finish quickly** (this is recorded as a limitation in the report):
- **four_var with the fix.** Its numbers stay from the checkpoint version, and every table labels
  them that way (`pick_grid_version` uses one version per group, never a mix inside a group).
  Why that is reasonable: on the two other KANs with a hidden layer the fix changed nothing
  beyond the CIs (below), and four_var also has hidden layers. Two four_var runs with the fix
  that had already finished (`*_dom.json`) are kept but not used, because the set is incomplete.
- **The Adam learning-rate sweep.** The stress test uses only lr = 1e-3 (Adam KANs are from the
  checkpoint grid version). The code for 1e-4 and 1e-2 is in place. Limitation: "Adam was tested
  at one learning rate, so a flat Adam slope may partly be a bad lr."
- **Kept:** the official pykan check (`run_all.py --full --phase 6`). It is the only run that
  answers a new question.

**Boundary fix, before → after** (`results/boundary_fix_comparison.md`; mean-RMSE test slope vs N):

| KAN | before | after | best test RMSE before → after | conclusion |
|---|---|---|---|---|
| J0(20x) [1,1] | +0.89 [0.79, 1.01] | **−3.47** [−3.54, −3.39] | 1.1e-4 → **2.2e-7** | extrapolation was the whole problem |
| exp_sin [2,1,1] | +0.15 [−0.15, 0.64] | +0.17 [−0.13, 0.64] | 3.1e-3 → 3.6e-3 | no change |
| product [2,2,1] | −0.51 [−0.99, −0.01] | −0.39 [−0.82, 0.14] | 7.3e-5 → 5.4e-5 | no change |

The same seeds get stuck before and after the fix (exp_sin: 3 and 4; product: 1–4). For KANs
with a hidden layer, the fix doesn't touch what limits them. Untested hypothesis for the
remaining edge errors there: the fix holds only the FIRST layer's grid on [−1,1]; hidden layers
follow their training activations, so a test point can still land outside a hidden layer's grid.

**Final failure rates** (all runs, same rule for every model family): KAN LBFGS + grid extension: J0 0%,
exp_sin 51%, product 64%, four_var 46%. MLP LBFGS: 0–3% (9% only for the 3-wide matched MLPs).
KAN Adam: exp_sin 33%, product 3%. MLP Adam: 0%.

**Final "what limits the rate"** (`results/failures_restarts.md` §3): train slope all seeds vs best seed:
exp_sin −1.73 vs −2.94, product −1.38 vs −3.13, four_var [4,2,1,1] −1.58 vs −3.38,
[4,4,2,1] −2.30 vs −2.74, J0 −4.27 vs −4.31. Order of the limits: (1) stuck seeds (largest for
KANs with a hidden layer), (2) extrapolation at the domain edge (fixed for J0; 61–76% of squared error
still in the edge band for KANs with a hidden layer), (3) even the best seed is at −2.7 to −3.4 for KANs with a hidden layer.

**Final matched comparison with restarts** (`results/failures_restarts.md` §2):
- exp_sin, G=20 (N 75 vs 67): single run KAN 3.6e-3 vs MLP 3.2e-3 (tie). Best of 3: KAN 2.1e-4
  (711 s) vs MLP 2.4e-3 (90 s): 11× lower error at ~8× the compute.
- product, G=20 (N 150 vs 151): single run KAN 5.4e-5 vs MLP 6.8e-4 (KAN 13× better). Best of 3:
  4.0e-6 vs 5.6e-4. P(kept run failed) is still 40%.
- Matched wall-clock, restarts paid from the budget: exp_sin MLP wins at every budget except
  T = 300 s (KAN best of 2: 8.1e-4 vs MLP 1.2e-3). product: MLP wins at T ≤ 30 s, KAN wins at
  300 s (1.5e-4 vs 5.3e-4).
- **Timing caveat:** the post-fix KAN runs took 1.4–1.7× longer per G than the checkpoint runs
  (e.g. product G=20: 424 s vs 252 s cumulative). Cause not isolated: other jobs ran on the
  laptop during part of the rerun, and the fix could also change LBFGS's line-search work. The
  matched-time results therefore lean against the KAN somewhat. The direction of every
  conclusion above is the same as with the checkpoint timings.

**Paper vs mine:** `results/paper_comparison.md` (auto-built by make_figures.py, fixed verdict rules).

### Result: official pykan vs my KAN, failure rate (`results/pykan_stuck_check.md`, 2026-11-23, 21:38)
Official pykan 0.2.8, defaults, 10 seeds; same data, test set and G = 3, 5, 10, 20, 200 LBFGS steps per grid.

| function | G | pykan failed | my KAN failed | best train RMSE pykan / mine | test RMSE all seeds pykan / mine |
|---|---|---|---|---|---|
| exp_sin [2,1,1] | 3 | 8/10 | 2/5 | 1.8e-2 / 1.5e-2 | 3.1e-1 / 6.8e-2 |
| exp_sin [2,1,1] | 20 | 9/10 | 2/5 | 4.0e-5 / 1.8e-5 | 5.9e-2 / 3.6e-3 |
| product [2,2,1] | 3 | 1/10 | 0/5 | 6.6e-5 / 1.6e-4 | 2.1e-4 / 6.2e-4 |
| product [2,2,1] | 20 | 3/10 | 4/5 | 8.3e-8 / 6.0e-7 | 5.5e-6 / 5.4e-5 |

- **exp_sin:** the official code gets stuck MORE often than mine (pykan's stuck seeds sit at train RMSE
  ≈ 0.6, the same plateau as my stuck seeds). So the stuck runs are a property of the method and
  the paper's recipe (LBFGS + grid extension from G=3), not a bug in my code. The paper doesn't
  report how many runs fail, so Fig. 5's "close to N^-4" can only come from runs that train well.
- **product:** pykan fails less (3/10 vs 4/5) and its best and typical errors are ~7-10× lower.
  An implementation difference contributes here. Known differences, all logged in "pykan
  consulted" (Phase 1): pykan's grid mixes 2% uniform with 98% data-percentile placement (mine:
  uniform, per paper Sec 2.5), its w_s init is 1/sqrt(in_dim) (mine: 1, per Appendix I), and its
  spline noise init is uniform·0.3/G (mine: N(0, 0.1²), per Appendix I). Which one matters is
  **not tested** (no time). My choices follow the paper's text. pykan's are the authors' code.
- Uncertainty: 5 vs 10 seeds, so the failure rates are rough (4/5 vs 3/10 is not a decisive gap).
  The 10× error gap on product is consistent across G.
- For the report: the "stuck runs" finding holds for the official code too (decisively on
  exp_sin), and on xy my implementation is somewhat worse than the official one. Both should be
  stated.

### Final runs: the two skipped items, completed (2026-11-26, 16:56–23:26)
Run with `run_all.py --full --phase 2` then `--phase 3`, then `make_figures.py`; all exit code 0.
Every KAN result now uses the final code (first-layer grid kept on [−1,1]); no table mixes versions.
The two limitations recorded on 2026-11-23 ("four_var not rerun", "Adam at one lr") are closed.

**1. four_var with the boundary fix** (8 runs, ~30 min each with 2 in parallel). Slopes vs N, RMSE, all seeds:

| shape | fit G | mean: before → after | median: before → after | best-seed train | failed (all G) |
|---|---|---|---|---|---|
| [4,2,1,1] | 3–50 | −0.87 → **−1.34** [−2.43, −0.25] | −1.17 → **−1.55** [−2.78, −0.33] | −3.32 | 23/45 (51%) |
| [4,4,2,1] | 3–20 | −1.62 → **−1.50** [−2.08, −0.94] | −2.16 → **−2.59** [−3.03, −2.16] | −2.92 | 15/45 (33%) |

- The fix helps [4,2,1,1] a little (best test RMSE 9.4e-3 → 1.8e-3); [4,4,2,1] is unchanged within CIs.
  Both stay far from −4. MLP frontier −0.66: mean vs mean, [4,4,2,1] scales clearly better, [4,2,1,1]'s
  CI includes the MLP's slope.
- Pooled over both shapes, 38/90 runs fail (42%; was 46%). Hidden-layer KANs overall: 42–64%.
- Best-seed train slopes of hidden-layer KANs: −2.9 to −3.3 (was −2.7 to −3.4).
- Edge band (10–32% of test points) carries 52–82% of the squared error at the largest G.

**2. Adam learning-rate sweep** (lr ∈ {1e-4, 1e-3, 1e-2}; 280 runs; lr = 1e-3 rerun with the fix so Adam and
LBFGS KANs use the same code). The lr is chosen per model size by TRAIN RMSE (no test-set selection); for
KANs it is 1e-2 at almost every G. Slopes vs N over the common G = 3–100:

| function | KAN Adam (mean test) | KAN Adam (train) | LBFGS + ext. (mean test) | MLP Adam frontier |
|---|---|---|---|---|
| exp_sin | **+1.98** [1.64, 2.24] (lr 1e-3 only: +1.41) | +1.59 | −0.33 | −0.25 |
| product | **+2.83** [2.61, 3.07] (lr 1e-3 only: +2.59) | +2.05 | −0.39 | −0.23 |

- The best lr (mostly 1e-2) makes small grids much better (exp_sin G = 5: 1.1e-2, better than LBFGS's
  3.8e-2), but at large grids every lr fails about equally (exp_sin G = 50–100: test RMSE 1.1–1.9 for
  all three lrs), so the slope gets steeper in the wrong direction. Tuning the lr does not rescue Adam on
  a fixed grid: the limitation "maybe a bad lr" is answered.
- Failure rates (same 10× rule): KAN-Adam 20% (exp_sin), 9% (xy); MLP-Adam 1%, 4%.
- Conclusion unchanged and stronger: the paper's scaling needs LBFGS + grid extension.

**3. pykan with a uniform grid** (`results/pykan_grid_check.md`, `run_all.py --full --phase 7`; 10 seeds, 23:27–23:52).
Tests difference 1 from the 2026-11-26 code comparison (grid placement) as the reason pykan beats my KAN on xy.

| G | pykan default grid: failed / test RMSE | pykan uniform grid: failed / test RMSE | my KAN: failed / test RMSE |
|---|---|---|---|
| 5 | 3/10 / 3.7e-5 | 3/10 / 4.2e-5 | 3/5 / 2.6e-4 |
| 10 | 3/10 / 5.1e-6 | 4/10 / 4.1e-6 | 4/5 / 8.7e-5 |
| 20 | 3/10 / 5.5e-6 | 4/10 / 2.2e-6 | 4/5 / 5.4e-5 |

- **Grid placement does not explain the gap:** with a uniform grid like mine, pykan fails about as often and
  is as accurate (slightly better at G = 10–20). The remaining candidates are the initialisation scale
  (pykan: near-zero spline, w_s = 1/sqrt(in_dim)) and keeping LBFGS's history across grid updates. Not tested.
- My code is unchanged: this is a diagnosis. The report states the gap as a limitation of my implementation.

### pykan consulted (2026-11-27): does the official GitHub repo contain the Figure 5 / MLP experiments?
- **Why:** to check whether the authors' MLP settings (depths, widths) for Fig. 5 are published, so depth-5
  MLPs could be matched to them. Read only; nothing copied.
- **What is there:** the `kan/` package (including a generic `MLP.py` class), `tutorials/`, `docs/` and
  `hellokan.ipynb`. No scripts or results for Fig. 5, and no MLP sweep. The only scaling material is a
  stale notebook copy, `docs/.ipynb_checkpoints/Example_8_scaling_-checkpoint.ipynb`: KAN [2,1,1] on
  exp(sin πx + y²), ONE seed, G = 5…100 with grid extension, 50 LBFGS steps per grid, train sizes
  100…3000; it says "roughly display N^-4 scaling", and its training-RMSE plot is shown first.
- **Learned:** the MLP depths/widths for Fig. 5 are not available anywhere, so my sweep (depths 2–4) stays a
  documented choice. The official scaling demo uses a single seed and no MLP baseline, which fits the
  critique that Fig. 5 reflects best-case runs and that failure rates are not reported.
- Same check for function 4 (100-dim): no file in the repo defines or runs it. `kan/experiment.py` only has a
  generic prune/refine runner, and `kan/experiments/experiment1.ipynb` fits xy on [-10,10] (an unrelated
  symbolic-activation demo). So function 4 has no official code or results to compare against.
