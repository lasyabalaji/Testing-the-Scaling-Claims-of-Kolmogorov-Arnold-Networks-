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

KAN 'converged seeds' = the Phase 2 seeds that didn't get stuck (train-error rule, see phase2_table.md).

| function | G | N KAN | N MLP (width) | KAN test RMSE (all seeds) | KAN test RMSE (converged seeds) | MLP test RMSE (600 steps) | KAN time to this G (s) | MLP test RMSE at KAN's time |
|---|---|---|---|---|---|---|---|---|
| exp_sin | 3 | 24 | 25 (3) | 6.84e-02 | 1.56e-02 (seeds [0, 1, 2]) | 5.95e-02 | 41 | 6.03e-02 |
| exp_sin | 5 | 30 | 25 (3) | 3.81e-02 | 6.05e-03 (seeds [0, 1, 2]) | 5.95e-02 | 87 | 5.95e-02 |
| exp_sin | 10 | 45 | 51 (5) | 6.86e-03 | 3.78e-04 (seeds [0, 1, 2]) | 5.40e-03 | 129 | 5.40e-03 |
| exp_sin | 20 | 75 | 67 (6) | 3.14e-03 | 1.16e-04 (seeds [0, 1, 2]) | 3.21e-03 | 170 | 3.21e-03 |
| exp_sin | 50 | 165 | 177 (11) | 6.40e-03 | 3.90e-04 (seeds [0, 1, 2]) | 1.99e-03 | 214 | 1.99e-03 |
| exp_sin | 100 | 315 | 301 (15) | 2.72e-02 | 4.02e-03 (seeds [0, 1, 2]) | 1.71e-03 | 257 | 1.71e-03 |
| exp_sin | 200 | 615 | 595 (22) | 8.94e-02 | 2.32e-02 (seeds [0, 1, 2]) | 1.31e-03 | 303 | 1.31e-03 |
| exp_sin | 500 | 1515 | 1477 (36) | 1.41e-01 | 4.46e-02 (seeds [0, 1, 2]) | 1.47e-03 | 352 | 1.47e-03 |
| exp_sin | 1000 | 3015 | 2965 (52) | 1.73e-01 | 5.46e-02 (seeds [0, 1, 2]) | 1.33e-03 | 436 | 1.33e-03 |
| product | 3 | 48 | 51 (5) | 8.00e-04 | 1.82e-04 (seeds [0]) | 9.00e-04 | 64 | 9.00e-04 |
| product | 5 | 60 | 67 (6) | 3.32e-04 | 2.77e-05 (seeds [0]) | 9.24e-04 | 128 | 9.24e-04 |
| product | 10 | 90 | 85 (7) | 1.11e-04 | 3.04e-06 (seeds [0]) | 7.83e-04 | 191 | 7.83e-04 |
| product | 20 | 150 | 151 (10) | 7.30e-05 | 1.14e-06 (seeds [0]) | 6.80e-04 | 252 | 6.80e-04 |
| product | 50 | 330 | 337 (16) | 8.48e-05 | 2.61e-06 (seeds [0]) | 6.93e-04 | 312 | 6.93e-04 |
| product | 100 | 630 | 645 (23) | 1.84e-04 | 1.48e-05 (seeds [0]) | 6.44e-04 | 363 | 6.44e-04 |
| product | 200 | 1230 | 1255 (33) | 6.15e-04 | 2.63e-04 (seeds [0]) | 5.89e-04 | 413 | 5.89e-04 |
| product | 500 | 3030 | 3075 (53) | 2.20e-03 | 2.15e-03 (seeds [0]) | 5.31e-04 | 488 | 5.31e-04 |
| product | 1000 | 6030 | 6001 (75) | 7.09e-03 | 2.66e-03 (seeds [0]) | 5.68e-04 | 644 | 5.68e-04 |

## (M2) My comparison - matched wall-clock training time

MLP config chosen at each time budget by lowest TRAIN RMSE (no test-set selection).

| function | time budget (s) | KAN test RMSE (all seeds) | KAN test RMSE (converged seeds) | MLP chosen | MLP test RMSE |
|---|---|---|---|---|---|
| exp_sin | 1 | nan | nan | D3W10 | 1.43e-02 |
| exp_sin | 3 | 7.80e-02 | 1.92e-02 | D4W20 | 3.95e-03 |
| exp_sin | 10 | 6.95e-02 | 1.58e-02 | D4W20 | 1.26e-03 |
| exp_sin | 30 | 6.84e-02 | 1.56e-02 | D4W50 | 1.20e-03 |
| exp_sin | 100 | 6.88e-03 | 3.80e-04 | D4W50 | 1.19e-03 |
| exp_sin | 300 | 9.17e-02 | 2.32e-02 | D4W50 | 1.19e-03 |
| exp_sin | 1000 | 1.73e-01 | 5.46e-02 | D4W50 | 1.19e-03 |
| product | 1 | nan | nan | D2W20 | 1.64e-03 |
| product | 3 | 4.50e-03 | 2.42e-03 | D2W20 | 6.34e-04 |
| product | 10 | 2.27e-03 | 1.11e-03 | D2W10 | 5.43e-04 |
| product | 30 | 8.30e-04 | 1.88e-04 | D2W10 | 5.34e-04 |
| product | 100 | 3.36e-04 | 2.88e-05 | D2W10 | 5.30e-04 |
| product | 300 | 1.23e-04 | 1.48e-05 | D2W10 | 5.30e-04 |
| product | 1000 | 7.09e-03 | 2.66e-03 | D2W10 | 5.30e-04 |

## (S) Stress condition: Adam + fixed grid vs LBFGS + grid extension (slopes vs N, RMSE units, 95% CI)

Common range = G values inside Phase 2's LBFGS regime that were also run with Adam (same G for both).

| function | common G | Adam test (mean) | LBFGS+ext test (mean) | Adam test (median) | LBFGS+ext test (median) | Adam train | LBFGS+ext train | Adam's own regime (rule) | Adam slope in own regime | MLP Adam frontier |
|---|---|---|---|---|---|---|---|---|---|---|
| exp_sin | [3, 5, 10, 20, 50, 100] | 1.41 [0.97, 1.77] | -0.40 [-0.93, 0.21] | 1.57 [1.21, 1.90] | -2.30 [-3.57, -1.02] | 1.06 [0.62, 1.44] | -2.19 [-3.28, -1.09] | [3, 5] | n/a | -0.36 [-0.41, -0.31] |
| product | [3, 5, 10, 20, 50, 100] | 2.59 [2.41, 2.78] | -0.51 [-0.99, -0.01] | 2.53 [2.38, 2.69] | -1.23 [-2.32, -0.39] | 1.81 [1.65, 1.97] | -1.33 [-2.31, -0.59] | [3, 5] | n/a | -0.21 [-0.26, -0.15] |

Per grid size (geo-mean over 5 seeds; Adam: each G trained from scratch, 10000 steps; LBFGS+ext: Phase 2 run at that G):

| function | G | N | Adam train | Adam test | LBFGS+ext train | LBFGS+ext test |
|---|---|---|---|---|---|---|
| exp_sin | 3 | 24 | 9.00e-02 | 9.18e-02 | 6.70e-02 | 6.84e-02 |
| exp_sin | 5 | 30 | 4.29e-02 | 5.10e-02 | 3.74e-02 | 3.81e-02 |
| exp_sin | 10 | 45 | 8.98e-02 | 1.03e-01 | 5.58e-03 | 6.86e-03 |
| exp_sin | 20 | 75 | 1.58e-01 | 2.20e-01 | 1.25e-03 | 3.14e-03 |
| exp_sin | 50 | 165 | 6.48e-01 | 1.13e+00 | 4.79e-04 | 6.40e-03 |
| exp_sin | 100 | 315 | 6.72e-01 | 1.89e+00 | 2.60e-04 | 2.72e-02 |
| product | 3 | 48 | 2.04e-03 | 2.04e-03 | 7.82e-04 | 8.00e-04 |
| product | 5 | 60 | 7.17e-04 | 7.41e-04 | 3.17e-04 | 3.32e-04 |
| product | 10 | 90 | 2.08e-03 | 2.17e-03 | 1.06e-04 | 1.11e-04 |
| product | 20 | 150 | 5.41e-02 | 8.40e-02 | 5.79e-05 | 7.30e-05 |
| product | 50 | 330 | 7.83e-02 | 2.51e-01 | 3.07e-05 | 8.48e-05 |
| product | 100 | 630 | 5.72e-02 | 4.33e-01 | 1.89e-05 | 1.84e-04 |
