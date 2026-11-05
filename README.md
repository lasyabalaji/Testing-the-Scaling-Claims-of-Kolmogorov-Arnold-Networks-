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
  as two separate comparisons, (5) the interpolation threshold G ≈ 1000/15.
- **Fixed setup everywhere:** domain [−1,1]^d, 1000 random train / 1000 random test points (the
  same test points for every run that is compared), float64, seeds fixed.
- Slopes are fit on log-log axes only over the regime where training converged and G is below
  the interpolation threshold, with 95% bootstrap CIs over 5 seeds. All slopes are RMSE.

## Key results

![Phase 2 scaling](figures/phase2_scaling.png)

*Test RMSE vs parameter count N (geo-mean over 5 seeds). Dashed black line: the N^−4
theoretical upper-bound rate (a reference, not a prediction). Shaded: the slope-fit regime.*

**Scaling slopes** (test RMSE vs N, 95% bootstrap CI over seeds; full tables in
`results/phase2_table.md`). "Converged" = seeds whose *train* RMSE stays within 10× of the best
seed's (test error is never used to pick seeds).

| function | KAN shape | fit range G | median RMSE, all seeds | median RMSE, converged seeds | mean RMSE, all seeds | MLP (tanh) frontier |
|---|---|---|---|---|---|---|
| J0(20x) | [1,1] | 20–500 | **−4.39** [−4.42, −4.35] | −4.39 (5/5 seeds) | +0.89 | −1.19 |
| exp(sin πx + y²) | [2,1,1] | 3–200 | −1.81 [−2.80, −0.83] | −2.72 (3/5) | +0.15 | −1.27 |
| xy | [2,2,1] | 3–100 | −1.23 [−2.32, −0.39] | −3.11 (1/5) | −0.51 | −0.67 |
| exp(½(sin π(x₁²+x₂²) + sin π(x₃²+x₄²))) | [4,2,1,1] | 3–50 | −1.17 [−2.47, 0.08] | −2.96 (2/5) | −0.87 | −0.66 |
| same | [4,4,2,1] | 3–20 | −2.16 [−2.86, −1.01] | −2.72 (4/5) | −1.62 | −0.66 |

**Main findings**

1. **The −4 rate is reached only by the single-spline KAN** (J0(20x), median RMSE −4.39), exactly
   like a plain least-squares spline (−4.38 in the unit tests). Multi-layer KANs reach about −3
   at best, the rate the paper itself reports for [2,1,1] in Appendix L.
2. **Two things the theorem ignores explain the gap:** optimization (10 of 25 KAN runs got stuck,
   all multi-layer) and a boundary effect (past G ≈ 20, most of the squared test error (60–100%)
   comes from the 10–30% of test points near the edge of the domain, where splines extrapolate).
3. **Interpolation threshold:** for [2,5,1], median test error is best at G = 50, as in the paper
   (my count N = 15(G+5) predicts G ≈ 62).
4. **Matched parameter count:** the KAN beats a same-size MLP on xy (2–9×, all seeds), but on
   exp(sin πx + y²) only when it doesn't get stuck; MLPs win at large N.
   **Matched wall-clock:** the MLP wins every short budget (≤ 30 s); a KAN step costs ~3× more.
5. **Stress test, Adam + fixed grid:** KAN error *grows* with grid size (slopes +1.4 and +2.6 vs −0.4
   and −0.5 with LBFGS + grid extension); under Adam the MLP wins or ties. The paper's scaling
   depends on LBFGS + grid extension.
6. **Forgetting (optional):** a [1,1] KAN forgets ~50× less than an MLP; with its global scales
   w_s, w_b frozen it forgets nothing. MLPs with Gaussian (local) activations still forget.

Full write-up of every result, deviation from the paper and pykan consultation: `NOTES.md`.

## Repository layout

```
src/            kan_scratch.py (my KAN), mlp.py, functions.py (toy functions), train.py
tests/          test_splines.py, test_kan.py (also run by Phase 1; make_figures.py uses test_splines.py)
experiments/    one script per phase (phase0_setup.py ... phase4_forgetting.py)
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
python make_figures.py        # rebuild all report figures/tables from saved full results (seconds)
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
| `python run_all.py --quick` (all 5 phases) | **4.1 min** (phase 0: 27 s, 1: 86 s, 2: 72 s, 3: 32 s, 4: 28 s) |
| `python make_figures.py` | ~30 s |
| `python run_all.py --full` | **≈ 9.4 h** (phase 1: 56 min, 2: 5.9 h, 3: 2.1 h, 4: 27 min) |

Phases 1, 2 and 4 of the full run were done in more than one sitting; the parts are listed in
`results/runtimes_table.md`. `--full` is not needed to check the report: its outputs are saved in
`results/` and `figures/`.
