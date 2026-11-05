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
| exp_sin | 3 | 24 | 25 (3) | 1.57e-02 | 1.57e-02 (seeds [0]) | 6.32e-02 | 4 | 6.32e-02 |
| exp_sin | 5 | 30 | 25 (3) | 6.03e-03 | 6.03e-03 (seeds [0]) | 6.32e-02 | 7 | 6.32e-02 |
| exp_sin | 10 | 45 | 51 (5) | 3.83e-04 | 3.83e-04 (seeds [0]) | 2.11e-02 | 11 | 2.11e-02 |
| exp_sin | 20 | 75 | 67 (6) | 4.06e-04 | 4.06e-04 (seeds [0]) | 1.12e-02 | 15 | 1.12e-02 |
| exp_sin | 50 | 165 | 177 (11) | 4.93e-03 | 4.93e-03 (seeds [0]) | 5.80e-03 | 18 | 5.80e-03 |
| exp_sin | 100 | 315 | 301 (15) | 3.69e-02 | 3.69e-02 (seeds [0]) | 5.49e-03 | 22 | 5.49e-03 |
| product | 3 | 48 | 51 (5) | 1.61e-03 | 1.61e-03 (seeds [0]) | 8.80e-04 | 5 | 8.80e-04 |
| product | 5 | 60 | 67 (6) | 2.86e-04 | 2.86e-04 (seeds [0]) | 1.08e-03 | 10 | 1.08e-03 |
| product | 10 | 90 | 85 (7) | 6.44e-05 | 6.44e-05 (seeds [0]) | 9.42e-04 | 15 | 9.42e-04 |
| product | 20 | 150 | 151 (10) | 3.36e-05 | 3.36e-05 (seeds [0]) | 7.28e-04 | 20 | 7.28e-04 |
| product | 50 | 330 | 337 (16) | 2.00e-05 | 2.00e-05 (seeds [0]) | 9.44e-04 | 25 | 9.44e-04 |
| product | 100 | 630 | 645 (23) | 2.72e-04 | 2.72e-04 (seeds [0]) | 7.43e-04 | 30 | 7.43e-04 |

## (M2) My comparison - matched wall-clock training time

MLP config chosen at each time budget by lowest TRAIN RMSE (no test-set selection).

| function | time budget (s) | KAN test RMSE (all seeds) | KAN test RMSE (converged seeds) | MLP chosen | MLP test RMSE |
|---|---|---|---|---|---|
| exp_sin | 1 | nan | nan | D3W20 | 1.67e-02 |
| exp_sin | 3 | 1.63e-02 | 1.63e-02 | D3W20 | 5.09e-03 |
| exp_sin | 10 | 3.86e-04 | 3.86e-04 | D3W20 | 4.32e-03 |
| exp_sin | 30 | 3.69e-02 | 3.69e-02 | D3W20 | 4.32e-03 |
| exp_sin | 100 | 3.69e-02 | 3.69e-02 | D3W20 | 4.32e-03 |
| product | 1 | nan | nan | D2W20 | 6.74e-04 |
| product | 3 | 2.42e-03 | 2.42e-03 | D2W5 | 6.09e-04 |
| product | 10 | 2.86e-04 | 2.86e-04 | D2W5 | 6.09e-04 |
| product | 30 | 2.71e-04 | 2.71e-04 | D2W5 | 6.09e-04 |
| product | 100 | 2.72e-04 | 2.72e-04 | D2W5 | 6.09e-04 |

## (S) Stress condition: Adam + fixed grid vs LBFGS + grid extension (slopes vs N, RMSE units, 95% CI)

Common range = G values inside Phase 2's LBFGS regime that were also run with Adam (same G for both).

| function | common G | Adam test (mean) | LBFGS+ext test (mean) | Adam test (median) | LBFGS+ext test (median) | Adam train | LBFGS+ext train | Adam's own regime (rule) | Adam slope in own regime | MLP Adam frontier |
|---|---|---|---|---|---|---|---|---|---|---|
| exp_sin | [5, 20, 50] | -0.00 [-0.00, -0.00] | -0.19 [-0.19, -0.19] | 0.06 [0.06, 0.06] | -3.92 [-3.92, -3.92] | -0.00 [-0.00, -0.00] | -3.63 [-3.63, -3.63] | [5] | n/a | -0.07 [-0.07, -0.07] |
| product | [5, 20, 50] | 0.09 [0.09, 0.09] | -1.58 [-1.58, -1.58] | 0.13 [0.13, 0.13] | -2.31 [-2.31, -2.31] | -0.07 [-0.07, -0.07] | -1.88 [-1.88, -1.88] | [5, 20] | n/a | -0.38 [-0.38, -0.38] |

Per grid size (geo-mean over 5 seeds; Adam: each G trained from scratch, 10000 steps; LBFGS+ext: Phase 2 run at that G):

| function | G | N | Adam train | Adam test | LBFGS+ext train | LBFGS+ext test |
|---|---|---|---|---|---|---|
| exp_sin | 5 | 30 | 1.90e+00 | 2.02e+00 | 5.97e-03 | 6.03e-03 |
| exp_sin | 20 | 75 | 2.03e+00 | 2.17e+00 | 2.37e-05 | 4.06e-04 |
| exp_sin | 50 | 165 | 1.89e+00 | 2.02e+00 | 1.37e-05 | 4.93e-03 |
| product | 5 | 60 | 1.60e-01 | 1.56e-01 | 2.65e-04 | 2.86e-04 |
| product | 20 | 150 | 1.41e-01 | 1.61e-01 | 2.47e-05 | 3.36e-05 |
| product | 50 | 330 | 1.44e-01 | 1.81e-01 | 1.11e-05 | 2.00e-05 |
