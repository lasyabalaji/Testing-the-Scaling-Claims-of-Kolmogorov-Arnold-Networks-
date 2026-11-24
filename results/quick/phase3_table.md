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
| exp_sin | 3 | 24 | 25 (3) | 1.56e-02 | 6.32e-02 | 5 | 6.32e-02 |
| exp_sin | 5 | 30 | 25 (3) | 6.09e-03 | 6.32e-02 | 11 | 6.32e-02 |
| exp_sin | 10 | 45 | 51 (5) | 4.01e-04 | 2.11e-02 | 19 | 2.11e-02 |
| exp_sin | 20 | 75 | 67 (6) | 4.19e-04 | 1.12e-02 | 25 | 1.12e-02 |
| exp_sin | 50 | 165 | 177 (11) | 4.94e-03 | 5.80e-03 | 32 | 5.80e-03 |
| exp_sin | 100 | 315 | 301 (15) | 3.69e-02 | 5.49e-03 | 39 | 5.49e-03 |
| product | 3 | 48 | 51 (5) | 1.54e-03 | 8.80e-04 | 7 | 8.80e-04 |
| product | 5 | 60 | 67 (6) | 2.73e-04 | 1.08e-03 | 16 | 1.08e-03 |
| product | 10 | 90 | 85 (7) | 6.02e-05 | 9.42e-04 | 25 | 9.42e-04 |
| product | 20 | 150 | 151 (10) | 2.69e-05 | 7.28e-04 | 34 | 7.28e-04 |
| product | 50 | 330 | 337 (16) | 1.95e-05 | 9.44e-04 | 42 | 9.44e-04 |
| product | 100 | 630 | 645 (23) | 2.54e-04 | 7.43e-04 | 53 | 7.43e-04 |

## (M2) My comparison - matched wall-clock training time

MLP config chosen at each time budget by lowest TRAIN RMSE (no test-set selection).

| function | time budget (s) | KAN test RMSE (all seeds) | MLP chosen | MLP test RMSE |
|---|---|---|---|---|
| exp_sin | 1 | nan | D3W20 | 3.57e-02 |
| exp_sin | 3 | 1.59e-02 | D3W20 | 1.03e-02 |
| exp_sin | 10 | 6.09e-03 | D3W20 | 4.32e-03 |
| exp_sin | 30 | 4.95e-03 | D3W20 | 4.32e-03 |
| exp_sin | 100 | 3.69e-02 | D3W20 | 4.32e-03 |
| product | 1 | nan | D2W20 | 6.74e-04 |
| product | 3 | nan | D2W5 | 6.11e-04 |
| product | 10 | 1.54e-03 | D2W5 | 6.09e-04 |
| product | 30 | 2.83e-05 | D2W5 | 6.09e-04 |
| product | 100 | 2.54e-04 | D2W5 | 6.09e-04 |

## (S) Stress condition: Adam + fixed grid vs LBFGS + grid extension (slopes vs N, RMSE units, 95% CI)

Common range = G values inside Phase 2's LBFGS regime that were also run with Adam (same G for both). Adam lr per model size chosen by TRAIN RMSE from the lrs listed below.

| function | common G | Adam test (mean) | LBFGS+ext test (mean) | Adam test (median) | LBFGS+ext test (median) | Adam train | LBFGS+ext train | Adam's own regime (rule) | Adam slope in own regime | MLP Adam frontier |
|---|---|---|---|---|---|---|---|---|---|---|
| exp_sin | [5, 20, 50] | 0.97 [0.97, 0.97] | -0.20 [-0.20, -0.20] | 1.30 [1.30, 1.30] | -3.54 [-3.54, -3.54] | 0.73 [0.73, 0.73] | -3.33 [-3.33, -3.33] | [5] | n/a | -0.35 [-0.35, -0.35] |
| product | [5, 20, 50] | 2.07 [2.07, 2.07] | -1.57 [-1.57, -1.57] | 1.74 [1.74, 1.74] | -2.54 [-2.54, -2.54] | 1.39 [1.39, 1.39] | -2.04 [-2.04, -2.04] | [5] | n/a | -0.11 [-0.11, -0.11] |

- exp_sin: Adam lr chosen for KAN (by G): {5: 0.01, 20: 0.01, 50: 0.01}; for MLP (by width): {5: 0.01, 20: 0.01, 100: 0.01}
- product: Adam lr chosen for KAN (by G): {5: 0.01, 20: 0.01, 50: 0.01}; for MLP (by width): {5: 0.01, 20: 0.01, 100: 0.01}

KAN runs: Phase 2 = first-layer grid kept on [-1,1] (post-checkpoint boundary fix); Adam = first-layer grid kept on [-1,1] (post-checkpoint boundary fix).

Per grid size (geo-mean over 5 seeds; Adam: each G trained from scratch, 10000 steps; LBFGS+ext: Phase 2 run at that G):

| function | G | N | Adam train | Adam test | LBFGS+ext train | LBFGS+ext test |
|---|---|---|---|---|---|---|
| exp_sin | 5 | 30 | 2.24e-01 | 2.29e-01 | 6.02e-03 | 6.09e-03 |
| exp_sin | 20 | 75 | 9.59e-01 | 1.10e+00 | 3.68e-05 | 4.19e-04 |
| exp_sin | 50 | 165 | 7.46e-01 | 1.15e+00 | 2.28e-05 | 4.94e-03 |
| product | 5 | 60 | 6.40e-03 | 5.61e-03 | 2.52e-04 | 2.73e-04 |
| product | 20 | 150 | 7.45e-02 | 1.20e-01 | 1.81e-05 | 2.69e-05 |
| product | 50 | 330 | 6.50e-02 | 1.80e-01 | 8.08e-06 | 1.95e-05 |
