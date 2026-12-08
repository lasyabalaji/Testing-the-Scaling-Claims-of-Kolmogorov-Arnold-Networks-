# KANs from scratch: when do the scaling laws hold?

## In short

The KAN paper (Liu et al., [*KAN: Kolmogorov-Arnold Networks*](https://arxiv.org/abs/2404.19756),
ICLR 2025) claims that KAN error falls almost as fast as N^−4 as the number of parameters N grows,
much faster than MLPs (Figure 5). I wrote my own KAN from the paper's equations, checked it against
the official code, and reproduced the scaling experiment while counting **every** training run.

- **The fast rate is real for a single 1D spline:** J0(20x) reaches −4.41 (median error).
- **KANs with a hidden layer reach only −1.2 to −2.6** (median error), mainly because **42–64% of
  their training runs get stuck** (MLPs: 0–3%). The official pykan gets stuck too.
- **Against MLPs of the same size and training time,** the KAN advantage is much narrower than the
  paper suggests, and with **Adam on a fixed grid** KAN error gets *worse* as the grid grows.

## Question

Theorem 2.1 of the paper gives an **upper bound** on approximation error that falls as G^−4
(cubic splines, grid size G); for a fixed KAN shape this is N^−4. It is a best-case reference, not a
prediction: it says good spline coefficients exist, not that training finds them, and it ignores
limited data.

1. In what regime do measured test-RMSE slopes approach the reference rate of −4?
2. Does KAN's advantage over MLPs hold (a) at **matched parameter count and wall-clock time**, and
   (b) when trained with **Adam on a fixed grid** instead of LBFGS + grid extension?

**Reading the slopes:** a slope is error against N on log-log axes. A slope of −4 means doubling the
number of parameters cuts the error about 16 times; −2 cuts it only 4 times; a positive slope means
the error grows. More negative is better. All slopes here are RMSE (an MSE slope would be twice as steep).

## Approach

- **My own KAN** ([`src/kan_scratch.py`](src/kan_scratch.py)), written from the paper's equations
  (Eq. 5, 15–18) and standard B-spline math. The official [pykan](https://github.com/KindXiaoming/pykan)
  is used only as a reference to check against; every look at its source is logged in
  [`NOTES.md`](NOTES.md).
- **Fixed setup everywhere:** domain [−1,1]^d, 1000 random train / 1000 random test points (the same
  test points for every compared run), float64, 5 fixed seeds.
- **Every run counts:** slopes use all 5 seeds, stuck runs included, fit on log-log axes over a stated
  grid range below the interpolation threshold, with 95% bootstrap confidence intervals over seeds.
- **Ground truths checked:**
  0. spline unit tests (partition of unity, polynomial reproduction, G^−4 convergence)
  1. my KAN vs pykan on identical inputs
  2. the −4 bound, as a reference only
  3. the paper's own numbers (Figure 5, Figure 19)
  4. MLP baselines, with same-size and same-time comparisons kept separate
  5. the interpolation threshold (G ≈ 1000/15)
  6. official pykan re-run where my results differ from the paper

**Test functions** (from the paper; the 100-dimensional one was skipped for compute):

| name in code | function | KAN shape |
|---|---|---|
| `bessel` | J0(20x) | [1,1] |
| `exp_sin` | exp(sin πx + y²) | [2,1,1] |
| `product` | xy | [2,2,1] |
| `four_var` | exp(½(sin π(x₁²+x₂²) + sin π(x₃²+x₄²))) | [4,2,1,1] and [4,4,2,1] (the paper gives this shape three ways) |

A shape like [2,1,1] lists the nodes in each layer: 2 inputs, 1 hidden node, 1 output.

## Results

![Test RMSE vs parameter count](figures/phase2_scaling.png)

*Test RMSE vs parameter count N (geo-mean over 5 seeds). Dashed black line: the N^−4 theoretical
upper-bound rate (a reference, not a prediction). Shaded: the slope-fit regime.*

### Scaling slopes

Test RMSE vs N, 95% bootstrap CI over 5 seeds, every seed counted.

| function | KAN shape | fit range G | KAN, mean RMSE | KAN, median RMSE | KAN train (all seeds / best seed) | KAN runs stuck | MLP (tanh) |
|---|---|---|---|---|---|---|---|
| J0(20x) | [1,1] | 20–500 | **−3.47** [−3.54, −3.39] | **−4.41** [−4.44, −4.39] | −4.27 / −4.31 | 0% | −1.19 |
| exp(sin πx + y²) | [2,1,1] | 3–200 | +0.17 [−0.13, 0.64] | −1.65 [−2.61, −0.69] | −1.73 / −2.94 | 51% | −1.27 |
| xy | [2,2,1] | 3–100 | −0.39 [−0.82, 0.14] | −1.24 [−2.29, −0.42] | −1.38 / −3.13 | 64% | −0.67 |
| four-variable | [4,2,1,1] | 3–50 | −1.34 [−2.43, −0.25] | −1.55 [−2.78, −0.33] | −1.87 / −3.32 | 51% | −0.66 |
| four-variable | [4,4,2,1] | 3–20 | −1.50 [−2.08, −0.94] | −2.59 [−3.03, −2.16] | −2.58 / −2.92 | 33% | −0.66 |

"Stuck" = final train RMSE more than 10× the best seed's at the same configuration (the same rule is
used for MLPs). Full tables: [`results/phase2_table.md`](results/phase2_table.md); failures and
restarts: [`results/failures_restarts.md`](results/failures_restarts.md); every paper claim vs my
result: [`results/paper_comparison.md`](results/paper_comparison.md).

![Every KAN run](figures/failures_every_seed.png)

*Every KAN training run shown separately. Red crosses are stuck runs (judged by training error).*

### Main findings

1. **The −4 rate holds for a single spline.** J0(20x) reaches −4.41 (median) and −3.47 (mean) once
   the first-layer grid is kept on the whole domain [−1,1]. Before that fix its mean error *rose*
   with G (+0.89), because test points just outside the training range were extrapolated.
2. **KANs with a hidden layer don't reach −4, mostly because training gets stuck.** Failure is mostly
   decided at the smallest grids, and within the fit range grid extension never rescues a stuck run.
   Even the best seed reaches only −2.9 to −3.3 (training error, against N), close to the ~G^−3 the
   paper itself reports for [2,1,1] (Appendix L).
3. **The official pykan gets stuck too:** 9 of 10 runs on exp(sin πx + y²) (mine: 2 of 5), so stuck
   runs come from the method, not my code. On xy pykan fails less (3 of 10 vs 4 of 5) and is about
   10× more accurate. Grid placement is ruled out as the cause; initialization scale and LBFGS history
   across grid updates remain untested.
4. **Interpolation threshold:** for [2,5,1], median test error is lowest at G = 50, as the paper
   observed, while mean test error is lowest at G = 20 (my count N = 15(G+5) puts the threshold at
   G ≈ 62).
5. **Adam on a fixed grid breaks the scaling:** KAN error *grows* with grid size (slopes +1.98 and
   +2.83, vs −0.33 and −0.39 with LBFGS + grid extension), and training error grows too, so this is an
   optimization failure, not overfitting. Adam MLPs still improve (−0.25, −0.23). The best of three
   learning rates was used at each size, which favors the KAN.
6. **Forgetting (optional, Appendix Q):** a [1,1] KAN forgets about 50× less than an MLP (0.17 vs
   9.1), but not zero, because its scales w_s and w_b are shared across the edge; freezing them brings
   it to 8 × 10⁻⁵. A deeper [1,5,5,1] KAN forgets more, and MLPs with local Gaussian activations still
   forget.

### KAN vs MLP: same size and same training time

Every run is counted, and restarts are charged their full training time. This is kept separate from
the paper's own same-depth-and-width comparison: a KAN and an MLP with the same depth and width do not
have the same number of parameters.

| comparison | xy | exp(sin πx + y²) |
|---|---|---|
| same N, single run | KAN wins about 13× (G = 20: 5.4e-5 vs 6.8e-4) | tie (3.6e-3 vs 3.2e-3) |
| same N, best of 3 restarts | not needed | KAN wins (2.1e-4 vs 2.4e-3) at about 8× the training time |
| same N, large N | MLP wins (past the interpolation threshold) | MLP wins |
| same training time | MLP wins up to 30 s; KAN wins at 100–300 s as a single run; at 1000 s only with 3 restarts | MLP wins, except best of 2 at 300 s |

Every decision, deviation from the paper and pykan consultation is written up in [`NOTES.md`](NOTES.md).

## Repository layout

```
src/             kan_scratch.py (my KAN), mlp.py, functions.py (test functions), train.py
tests/           test_splines.py, test_kan.py
experiments/     one script per phase (phase0_setup.py ... phase4_forgetting.py), plus
                 failures_restarts.py, boundary_fix_compare.py, pykan_stuck_check.py, paper_comparison.py
run_all.py       single entry point (--quick / --full)
make_figures.py  rebuilds every figure and table from saved results
results/         full-run outputs (CSV/JSON/MD); results/quick/ for quick mode
figures/         full-run figures (PNG, plus SVG copies of the two main figures); figures/quick/ for quick mode
NOTES.md         every decision, deviation from the paper and pykan consultation
```

## How to run

Tested with Python 3.13.5 on Windows 11, CPU only, in a brand-new virtual environment.

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt     # Windows
# .venv/bin/python -m pip install -r requirements.txt           # Linux/macOS

python run_all.py --quick     # reduced version of every experiment -> results/quick/, figures/quick/
python make_figures.py        # rebuild all figures/tables from the saved full results (no training)
python -m pytest tests/       # spline + KAN unit tests
python run_all.py --full      # the complete experiments behind the report (about 14 h, see below)
```

> **Windows note:** torch has very deep file paths. If Windows long-path support is off (the default),
> `pip install` fails with `OSError: [Errno 2] No such file or directory` when the project folder's path
> is long. Use a short path (e.g. `C:\kan\`) or enable long paths.

- **Deterministic:** seeds are fixed everywhere, so a repeated quick run gives identical errors
  (checked in a fresh environment). Only wall-clock times, and the Phase 3 numbers read off at a time
  budget, change from run to run.
- **Safe to run:** `--quick` and `--full` write to different folders, so a quick run never overwrites
  the saved full-run numbers.
- **Resumable:** `--full` saves each finished model run as its own file and skips it next time. Run a
  single phase with `--phase N`.
- **You don't need `--full` to check the results:** its outputs are already saved in `results/` and
  `figures/`.

### Measured run times

On a 2-core Intel i3 laptop with 8 GB RAM (Windows 11, CPU only); details in
[`results/runtimes_table.md`](results/runtimes_table.md).

| command | time |
|---|---|
| `python run_all.py --quick` | **6.6 min** in a brand-new venv (phase 0: 22 s, 1: 134 s, 2: 96 s, 3: 71 s, 4: 38 s, pykan checks: 33 s) |
| `python make_figures.py` | about 1–2 min |
| `python run_all.py --full` | **about 14 h** from scratch (phase 1: 56 min, 2: ~6 h, 3: ~5.5 h, 4: 27 min, pykan checks: 83 min), measured over several sittings |

## Acknowledgements

Liu et al. for the paper and the official [pykan](https://github.com/KindXiaoming/pykan) code, used
here only as a reference implementation.
