# Phase 3

## (P) The paper's comparison - same depth/width (Table 6, LBFGS, lr=1, test loss). QUOTED, not re-run

| model | paper's test loss |
|---|---|
| MLP D=2 W=10 | 1.0e-01 |
| MLP D=2 W=100 | 3.3e-02 |
| MLP D=3 W=10 | 3.6e-03 |
| MLP D=3 W=100 | 2.5e-03 |
| MLP D=4 W=10 | 5.2e-03 |
| MLP D=4 W=100 | 1.7e-03 |
| KAN D=2 W=10 | 2.7e-04 |
| KAN D=2 W=100 | 2.2e-04 |
| KAN D=3 W=10 | 3.6e-04 |
| KAN D=3 W=100 | 9.1e-04 |
| KAN D=4 W=10 | 2.4e-03 |
| KAN D=4 W=100 (row labelled 'MLP' in the paper) | 8.5e-04 |

Note: same depth/width does NOT mean same parameter count.

## (M1/M3) My comparison - matched parameter count (and matched N + wall-clock)

Test RMSE = sqrt(mean sq. error), geo-mean over seeds. KAN = Phase 2 run at that G (LBFGS + grid extension); MLP = depth 3, tanh, LBFGS 600 steps.

Every seed counts; no failed fit is removed. Restarts (best of R, cost R x) and failure rates: failures_restarts.md.

| function | G | N KAN | N MLP (width) | KAN test RMSE (all seeds) | MLP test RMSE (600 steps) | KAN time to this G (s) | MLP test RMSE at KAN's time |
|---|---|---|---|---|---|---|---|
| exp_sin | 3 | 24 | 25 (3) | 6.82e-02 | 5.95e-02 | 59 | 5.95e-02 |
| exp_sin | 5 | 30 | 25 (3) | 3.84e-02 | 5.95e-02 | 122 | 5.95e-02 |
| exp_sin | 10 | 45 | 51 (5) | 6.97e-03 | 5.40e-03 | 178 | 5.40e-03 |
| exp_sin | 20 | 75 | 67 (6) | 3.61e-03 | 3.21e-03 | 237 | 3.21e-03 |
| exp_sin | 50 | 165 | 177 (11) | 7.62e-03 | 1.99e-03 | 302 | 1.99e-03 |
| exp_sin | 100 | 315 | 301 (15) | 3.13e-02 | 1.71e-03 | 364 | 1.71e-03 |
| exp_sin | 200 | 615 | 595 (22) | 8.76e-02 | 1.31e-03 | 433 | 1.31e-03 |
| exp_sin | 500 | 1515 | 1477 (36) | 1.36e-01 | 1.47e-03 | 505 | 1.47e-03 |
| exp_sin | 1000 | 3015 | 2965 (52) | 1.59e-01 | 1.33e-03 | 621 | 1.33e-03 |
| product | 3 | 48 | 51 (5) | 6.18e-04 | 9.00e-04 | 100 | 9.00e-04 |
| product | 5 | 60 | 67 (6) | 2.62e-04 | 9.24e-04 | 212 | 9.24e-04 |
| product | 10 | 90 | 85 (7) | 8.72e-05 | 7.83e-04 | 314 | 7.83e-04 |
| product | 20 | 150 | 151 (10) | 5.37e-05 | 6.80e-04 | 424 | 6.80e-04 |
| product | 50 | 330 | 337 (16) | 7.72e-05 | 6.93e-04 | 528 | 6.93e-04 |
| product | 100 | 630 | 645 (23) | 1.96e-04 | 6.44e-04 | 609 | 6.44e-04 |
| product | 200 | 1230 | 1255 (33) | 7.48e-04 | 5.89e-04 | 674 | 5.89e-04 |
| product | 500 | 3030 | 3075 (53) | 1.95e-03 | 5.31e-04 | 750 | 5.31e-04 |
| product | 1000 | 6030 | 6001 (75) | 2.32e-03 | 5.68e-04 | 882 | 5.68e-04 |

## (M2) My comparison - matched wall-clock training time

MLP config chosen at each time budget by lowest TRAIN RMSE (no test-set selection).

| function | time budget (s) | KAN test RMSE (all seeds) | MLP chosen | MLP test RMSE |
|---|---|---|---|---|
| exp_sin | 1 | nan | D3W10 | 1.43e-02 |
| exp_sin | 3 | nan | D4W20 | 3.95e-03 |
| exp_sin | 10 | 6.91e-02 | D4W20 | 1.26e-03 |
| exp_sin | 30 | 6.82e-02 | D4W50 | 1.20e-03 |
| exp_sin | 100 | 3.85e-02 | D4W50 | 1.19e-03 |
| exp_sin | 300 | 1.51e-02 | D4W50 | 1.19e-03 |
| exp_sin | 1000 | 1.59e-01 | D4W50 | 1.19e-03 |
| product | 1 | nan | D2W20 | 1.64e-03 |
| product | 3 | 6.85e-03 | D2W20 | 6.34e-04 |
| product | 10 | 3.12e-03 | D2W10 | 5.43e-04 |
| product | 30 | 1.13e-03 | D2W10 | 5.34e-04 |
| product | 100 | 4.21e-04 | D2W10 | 5.30e-04 |
| product | 300 | 1.48e-04 | D2W10 | 5.30e-04 |
| product | 1000 | 2.31e-03 | D2W10 | 5.30e-04 |

## (S) Stress condition: Adam + fixed grid vs LBFGS + grid extension (slopes vs N, RMSE units, 95% CI)

Common range = G values inside Phase 2's LBFGS regime that were also run with Adam (same G for both). Adam lr per model size chosen by TRAIN RMSE from the lrs listed below.

| function | common G | Adam test (mean) | LBFGS+ext test (mean) | Adam test (median) | LBFGS+ext test (median) | Adam train | LBFGS+ext train | Adam's own regime (rule) | Adam slope in own regime | MLP Adam frontier |
|---|---|---|---|---|---|---|---|---|---|---|
| exp_sin | [3, 5, 10, 20, 50, 100] | 1.41 [0.97, 1.77] | -0.33 [-0.84, 0.25] | 1.57 [1.21, 1.90] | -2.09 [-3.32, -0.86] | 1.06 [0.62, 1.44] | -2.02 [-3.07, -0.96] | [3, 5] | n/a | -0.36 [-0.41, -0.31] |
| product | [3, 5, 10, 20, 50, 100] | 2.59 [2.41, 2.78] | -0.39 [-0.82, 0.14] | 2.53 [2.38, 2.69] | -1.24 [-2.29, -0.42] | 1.81 [1.65, 1.97] | -1.38 [-2.35, -0.63] | [3, 5] | n/a | -0.21 [-0.26, -0.15] |

- exp_sin: Adam lr chosen for KAN (by G): {3: 0.001, 5: 0.001, 10: 0.001, 20: 0.001, 50: 0.001, 100: 0.001}; for MLP (by width): {5: 0.001, 10: 0.001, 20: 0.001, 50: 0.001, 100: 0.001}
- product: Adam lr chosen for KAN (by G): {3: 0.001, 5: 0.001, 10: 0.001, 20: 0.001, 50: 0.001, 100: 0.001}; for MLP (by width): {5: 0.001, 10: 0.001, 20: 0.001, 50: 0.001, 100: 0.001}

KAN runs: Phase 2 = MIXED: first-layer grid kept on [-1,1] (boundary fix) for bessel [1, 1], exp_sin [2, 1, 1], product [2, 2, 1]; checkpoint grid (before fix) for four_var [4, 2, 1, 1], four_var [4, 4, 2, 1]; Adam = grid follows training-data range (checkpoint version, before boundary fix).

Per grid size (geo-mean over 5 seeds; Adam: each G trained from scratch, 10000 steps; LBFGS+ext: Phase 2 run at that G):

| function | G | N | Adam train | Adam test | LBFGS+ext train | LBFGS+ext test |
|---|---|---|---|---|---|---|
| exp_sin | 3 | 24 | 9.00e-02 | 9.18e-02 | 6.69e-02 | 6.82e-02 |
| exp_sin | 5 | 30 | 4.29e-02 | 5.10e-02 | 3.77e-02 | 3.84e-02 |
| exp_sin | 10 | 45 | 8.98e-02 | 1.03e-01 | 5.87e-03 | 6.97e-03 |
| exp_sin | 20 | 75 | 1.58e-01 | 2.20e-01 | 1.50e-03 | 3.61e-03 |
| exp_sin | 50 | 165 | 6.48e-01 | 1.13e+00 | 6.88e-04 | 7.62e-03 |
| exp_sin | 100 | 315 | 6.72e-01 | 1.89e+00 | 3.78e-04 | 3.13e-02 |
| product | 3 | 48 | 2.04e-03 | 2.04e-03 | 6.07e-04 | 6.18e-04 |
| product | 5 | 60 | 7.17e-04 | 7.41e-04 | 2.57e-04 | 2.62e-04 |
| product | 10 | 90 | 2.08e-03 | 2.17e-03 | 8.21e-05 | 8.72e-05 |
| product | 20 | 150 | 5.41e-02 | 8.40e-02 | 4.31e-05 | 5.37e-05 |
| product | 50 | 330 | 7.83e-02 | 2.51e-01 | 2.19e-05 | 7.72e-05 |
| product | 100 | 630 | 5.72e-02 | 4.33e-01 | 1.37e-05 | 1.96e-04 |
