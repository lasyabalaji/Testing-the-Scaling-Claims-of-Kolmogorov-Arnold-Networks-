# KANs from scratch: when do the scaling laws hold?

Replication and critique of Liu et al., *"KAN: Kolmogorov-Arnold Networks"*, ICLR 2025
(arXiv:2404.19756). CS6140 Machine Learning course project (Track 1), Sree Lasya Balaji.

## Question

Theorem 2.1 of the paper gives an **upper bound** on approximation error that falls as G^−4
(cubic splines, grid size G); for a fixed KAN shape this is N^−4 in the parameter count N.
The paper reports that KANs almost reach this rate on five toy functions (Figure 5).

1. In what regime do measured test-RMSE slopes approach the reference rate of −4?
2. Does KAN's advantage over MLPs hold (a) at **matched parameter count and wall-clock time**,
   and (b) when trained with **Adam on a fixed grid** instead of LBFGS + grid extension?

## Approach

- **My own KAN** (`src/kan_scratch.py`), written from the paper's equations (Eq. 5, 15–18) and
  standard B-spline math. The official `pykan` is used only as a reference to check against
  (`experiments/phase1_kan_scratch.py`); every look at its source is logged in `NOTES.md`.
- **Ground truths:** (0) spline unit tests, (1) my KAN vs pykan on identical inputs, (2) the −4
  bound as a reference, (3) the paper's Figure 5 / Figure 19 behavior, (4) MLP baselines, kept
  as two separate comparisons, (5) the interpolation threshold G ≈ 1000/15, (6) official pykan
  run on the cases where my results differ from the paper (does it also fail to train?).
- **Fixed setup everywhere:** domain [−1,1]^d, 1000 random train / 1000 random test points (the
  same test points for every run that is compared), float64, seeds fixed.
- Slopes are fit on log-log axes over the stated grid range below the interpolation threshold,
  using ALL 5 seeds (stuck/failed runs included, never dropped), with 95% bootstrap CIs over
  seeds. All slopes are RMSE.

## Key results

![Phase 2 scaling](figures/phase2_scaling.png)

*Test RMSE vs parameter count N (geo-mean over 5 seeds). Dashed black line: the N^−4
theoretical upper-bound rate (a reference, not a prediction). Shaded: the slope-fit regime.*

**Scaling slopes** (test RMSE vs N, 95% bootstrap CI over 5 seeds, **every seed counted**; full
tables in `results/phase2_table.md`, failure analysis in `results/failures_restarts.md`, every
paper claim vs my result in `results/paper_comparison.md`).

| function | KAN shape | fit range G | mean RMSE | median RMSE | train, all seeds / best seed | runs failed | MLP (tanh) frontier |
|---|---|---|---|---|---|---|---|
| J0(20x) | [1,1] | 20–500 | **−3.47** [−3.54, −3.39] | **−4.41** [−4.44, −4.39] | −4.27 / −4.31 | 0% | −1.19 |
| exp(sin πx + y²) | [2,1,1] | 3–200 | +0.17 [−0.13, 0.64] | −1.65 [−2.61, −0.69] | −1.73 / −2.94 | 51% | −1.27 |
| xy | [2,2,1] | 3–100 | −0.39 [−0.82, 0.14] | −1.24 [−2.29, −0.42] | −1.38 / −3.13 | 64% | −0.67 |
| exp(½(sin π(x₁²+x₂²) + sin π(x₃²+x₄²))) | [4,2,1,1] | 3–50 | −1.34 [−2.43, −0.25] | −1.55 [−2.78, −0.33] | −1.87 / −3.32 | 51% | −0.66 |
| same | [4,4,2,1] | 3–20 | −1.50 [−2.08, −0.94] | −2.59 [−3.03, −2.16] | −2.58 / −2.92 | 33% | −0.66 |

All KAN runs use the final code (first-layer grid kept on [−1,1]).
"Failed" = train RMSE > 10× the best seed's at the same configuration (same rule for MLPs: 0–3% fail in the Phase 2 sweep, 9% for the matched-N MLPs on exp(sin πx + y²)).

**Main findings**

1. **The −4 rate is reached by the single-spline KAN with median RMSE, and nearly with mean RMSE**: J0(20x), median −4.41 and mean −3.47, once
   the first-layer grid is kept on the whole domain [−1,1]. Before that fix, its mean test error
   *rose* with G (+0.89), because test points just outside the training range were extrapolated.
2. **KANs with a hidden layer don't reach −4.** They fail to train in 42–64% of runs (MLPs: 0–3%), the
   failure is mostly decided early (G=3 for exp_sin and four_var, G=5–10 for xy), and within the fit range grid
   extension never rescues it. Even the best seed reaches only −2.9 to −3.3 (train), close to the ~G^−3 the
   paper itself admits for [2,1,1] (Appendix L). The boundary fix helps four_var [4,2,1,1] a little
   (mean slope −0.87 → −1.34) and changes nothing beyond the CIs for the others.
3. **Interpolation threshold:** for [2,5,1], median test error is best at G = 50, as in the paper
   (my count N = 15(G+5) predicts G ≈ 62).
4. **Matched parameter count (failed runs included; restarts charged):** xy: the KAN beats a
   same-N MLP even as a single run (G=20: 5.4e-5 vs 6.8e-4). exp(sin πx + y²): a single run ties
   (3.6e-3 vs 3.2e-3); best of 3 restarts wins (2.1e-4) but costs ~8× the MLP's training time.
   **Matched wall-clock (restarts paid from the same budget):** on exp(sin πx + y²) the MLP wins at
   every budget (except best of 2 at 300 s); on xy the MLP wins up to 30 s, the KAN wins at 100 to 300 s as a single run, and at 1000 s only with 3 restarts.
5. **Official pykan also fails to train:** on exp(sin πx + y²) 9 of 10 pykan runs get stuck (mine: 2
   of 5), so stuck runs belong to the method, not to my code. On xy pykan fails less than mine (3/10 vs
   4/5) and reaches ~10× lower error (`results/pykan_stuck_check.md`). It is not the grid placement: pykan with a
   uniform grid like mine fails about as often and is as accurate (`results/pykan_grid_check.md`), which leaves
   the initialisation scale or LBFGS's history across grid updates (untested).
6. **Stress test, Adam + fixed grid (one bounded comparison; lr ∈ {1e-4, 1e-3, 1e-2} chosen per size by
   train RMSE):** KAN error *grows* with grid size (slopes +1.98 and +2.83 vs −0.33 and −0.39 with
   LBFGS + grid extension; train error grows too), while Adam MLPs still improve (−0.25, −0.23).
   Tuning the learning rate does not rescue it. The paper's scaling depends on LBFGS + grid extension.
7. **Forgetting (optional):** a [1,1] KAN forgets ~50× less than an MLP; with its global scales
   w_s, w_b frozen it forgets nothing. MLPs with Gaussian (local) activations still forget.

Full write-up of every result, deviation from the paper and pykan consultation: `NOTES.md`.

## Repository layout

```
src/            kan_scratch.py (my KAN), mlp.py, functions.py (toy functions), train.py
tests/          test_splines.py, test_kan.py (also run by Phase 1; make_figures.py uses test_splines.py)
experiments/    one script per phase (phase0_setup.py ... phase4_forgetting.py), plus
                failures_restarts.py, boundary_fix_compare.py, pykan_stuck_check.py, paper_comparison.py
run_all.py      single entry point (--quick / --full)
make_figures.py rebuilds every figure and table from saved results
results/        full-run outputs (CSV/JSON/MD); results/quick/ for quick mode
figures/        full-run figures (PNG); figures/quick/ for quick mode
NOTES.md        every decision, deviation from the paper and pykan consultation
```

## How to run

Tested with Python 3.13.5 on Windows 11, CPU only, in a brand-new virtual environment.

**Windows note:** torch has very deep file paths. If Windows long-path support is off (the
default), `pip install` fails with `OSError: [Errno 2] No such file or directory` when the project
folder's path is long. Unzip to a short path (e.g. `C:\kan\`) or enable long paths.

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt     # Windows
# .venv/bin/python -m pip install -r requirements.txt           # Linux/macOS

python run_all.py --quick     # reduced version of every experiment -> results/quick/, figures/quick/
python make_figures.py        # rebuild all report figures/tables from saved full results (~1 min)
python run_all.py --full      # the complete experiments behind the report (many hours, see below)
python -m pytest tests/       # spline + KAN unit tests (ground truth 0), a few seconds
```

Seeds are fixed everywhere: a repeated quick run gives identical errors (checked in a fresh
environment). Only wall-clock times, and the Phase 3 numbers that are read off at a time budget,
change from run to run.

`--quick` and `--full` write to different folders, so a quick run never overwrites the saved
full-run numbers. `--full` resumes: each finished model run is saved as its own file and is
skipped next time. Run one phase with `--phase N`.

### Measured run times

Measured on a 2-core Intel i3 laptop with 8 GB RAM (Windows 11, CPU only), from
`results/runtimes.json` (table: `results/runtimes_table.md`):

| command | time |
|---|---|
| `python run_all.py --quick` (phases 0–4, 6, 7) | **6.6 min** in a brand-new venv, 2026-11-26 (phase 0: 22 s, 1: 134 s, 2: 96 s, 3: 71 s, 4: 38 s, 6 (pykan check): 18 s, 7 (pykan uniform grid): 15 s) |
| `python make_figures.py` | ~1 min (54 s in the fresh-venv test) |
| `python run_all.py --full` | **≈ 14 h** from scratch (phase 1: 56 min, 2: ~6 h, 3: ~5.5 h, 4: 27 min, 6: 58 min, 7: 25 min); measured in several sittings, details in `results/runtimes.json` |

Phases 1, 2 and 4 of the full run were done in more than one sitting; the parts are listed in
`results/runtimes_table.md`. `--full` is not needed to check the report: its outputs are saved in
`results/` and `figures/`.
