# Phase 2 - scaling slopes (test RMSE vs parameter count N; 95% bootstrap CI over seeds)

KAN runs used: MIXED: first-layer grid kept on [-1,1] (boundary fix) for bessel [1, 1], exp_sin [2, 1, 1], product [2, 2, 1]; checkpoint grid (before fix) for four_var [4, 2, 1, 1], four_var [4, 4, 2, 1].

Main table = ALL seeds, no run removed. Failure rates and restart costs: failures_restarts.md.

All slopes are in RMSE units (an MSE slope would be twice as steep). -4 is the theoretical
upper-bound rate from Theorem 2.1 (k=3), a reference, not a prediction.

| function | KAN shape | fit range (G) | KAN slope vs N (mean RMSE) | KAN slope vs N (median RMSE) | KAN slope vs G (mean) | reference | paper's reported behaviour | MLP frontier slope (tanh) | best test G | interp. threshold G |
|---|---|---|---|---|---|---|---|---|---|---|
| bessel | [1, 1] | [20, 50, 100, 200, 500] | -3.47 [-3.54, -3.39] | -4.41 [-4.44, -4.39] | -3.27 [-3.34, -3.20] | -4 | Fig. 5: KAN close to the N^-4 line | -1.19 [-1.30, -1.07] | 1000 | 995 |
| exp_sin | [2, 1, 1] | [3, 5, 10, 20, 50, 100, 200] | 0.17 [-0.13, 0.64] | -1.65 [-2.61, -0.69] | 0.05 [-0.20, 0.41] | -4 | Fig. 5: close to N^-4; Appendix L: ~G^-3 with mean RMSE, closer to G^-4 with median | -1.27 [-1.33, -1.21] | 20 | 328 |
| product | [2, 2, 1] | [3, 5, 10, 20, 50, 100] | -0.39 [-0.82, 0.14] | -1.24 [-2.29, -0.42] | -0.36 [-0.70, 0.04] | -4 | Fig. 5: close to N^-4 | -0.67 [-1.25, -0.15] | 20 | 162 |
| four_var | [4, 2, 1, 1] | [3, 5, 10, 20, 50] | -0.87 [-2.03, 0.20] | -1.17 [-2.47, 0.08] | -0.64 [-1.46, 0.13] | -4 | Fig. 5: close to N^-4 for the 3-layer KAN | -0.66 [-0.73, -0.59] | 20 | 86 |
| four_var | [4, 4, 2, 1] | [3, 5, 10, 20] | -1.62 [-2.34, -0.65] | -2.16 [-2.86, -1.01] | -1.02 [-1.46, -0.41] | -4 | Fig. 5: close to N^-4 for the 3-layer KAN | -0.66 [-0.73, -0.59] | 20 | 33 |

Stricter regime (N <= 250) as a sensitivity check:

| function | KAN shape | fit range (G) | slope vs N (mean) | slope vs N (median) |
|---|---|---|---|---|
| bessel | [1, 1] | [20, 50, 100, 200] | -4.43 [-4.50, -4.36] | -4.89 [-4.90, -4.89] |
| exp_sin | [2, 1, 1] | [3, 5, 10, 20, 50] | -1.20 [-2.17, -0.24] | -2.66 [-4.22, -1.10] |
| product | [2, 2, 1] | [3, 5, 10, 20] | -2.11 [-3.46, -1.02] | -2.85 [-4.68, -1.36] |
| four_var | [4, 2, 1, 1] | [3, 5, 10] | -1.90 [-3.87, 0.01] | -2.15 [-4.08, -0.23] |
| four_var | [4, 4, 2, 1] | [3] | n/a | n/a |

DIAGNOSTIC ONLY, not a result: slopes conditional on the seeds that did not get stuck (train RMSE within 10x of the best seed at every G of the main fit range; chosen on TRAIN error). The removed seeds are part of the result (see failures_restarts.md); this table only shows what the rate looks like when optimization succeeds. Never compare it against MLPs.

| function | KAN shape | seeds kept | fit range (G) | slope vs N (mean RMSE) | slope vs N (median RMSE) | slope vs N (train RMSE) |
|---|---|---|---|---|---|---|
| bessel | [1, 1] | [0, 1, 2, 3, 4] (5/5) | [20, 50, 100, 200, 500] | -3.47 [-3.54, -3.39] | -4.41 [-4.44, -4.39] | -4.27 [-4.30, -4.24] |
| exp_sin | [2, 1, 1] | [0, 2] (2/5) | [3, 5, 10, 20, 50, 100, 200] | 0.52 [-0.07, 1.10] | -2.82 [-3.00, -2.63] | -2.74 [-2.94, -2.53] |
| product | [2, 2, 1] | [0] (1/5) | [3, 5, 10, 20, 50, 100] | -0.88 (1 seed, no CI) | -3.17 (1 seed, no CI) | -3.13 (1 seed, no CI) |
| four_var | [4, 2, 1, 1] | [2, 4] (2/5) | [3, 5, 10, 20, 50] | -2.42 [-2.79, -2.06] | -2.96 [-3.31, -2.62] | -3.02 [-3.38, -2.66] |
| four_var | [4, 4, 2, 1] | [0, 1, 2, 3] (4/5) | [3, 5, 10, 20] | -2.08 [-2.42, -1.61] | -2.72 [-2.94, -2.49] | -2.63 [-2.76, -2.45] |
