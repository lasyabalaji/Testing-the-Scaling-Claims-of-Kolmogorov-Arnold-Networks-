# Phase 2 - scaling slopes (test RMSE vs parameter count N; 95% bootstrap CI over seeds)

All slopes are in RMSE units (an MSE slope would be twice as steep). -4 is the theoretical
upper-bound rate from Theorem 2.1 (k=3), a reference, not a prediction.

| function | KAN shape | fit range (G) | KAN slope vs N (mean RMSE) | KAN slope vs N (median RMSE) | KAN slope vs G (mean) | reference | paper's reported behaviour | MLP frontier slope (tanh) | best test G | interp. threshold G |
|---|---|---|---|---|---|---|---|---|---|---|
| bessel | [1, 1] | [20, 50, 100, 200, 500] | 0.89 [0.79, 1.01] | -4.39 [-4.42, -4.35] | 0.79 [0.69, 0.90] | -4 | Fig. 5: KAN close to the N^-4 line | -1.19 [-1.30, -1.07] | 50 | 995 |
| exp_sin | [2, 1, 1] | [3, 5, 10, 20, 50, 100, 200] | 0.15 [-0.15, 0.64] | -1.81 [-2.80, -0.83] | 0.03 [-0.23, 0.41] | -4 | Fig. 5: close to N^-4; Appendix L: ~G^-3 with mean RMSE, closer to G^-4 with median | -1.27 [-1.33, -1.21] | 20 | 328 |
| product | [2, 2, 1] | [3, 5, 10, 20, 50, 100] | -0.51 [-0.99, -0.01] | -1.23 [-2.32, -0.39] | -0.44 [-0.80, -0.07] | -4 | Fig. 5: close to N^-4 | -0.67 [-1.25, -0.15] | 20 | 162 |
| four_var | [4, 2, 1, 1] | [3, 5, 10, 20, 50] | -0.87 [-2.03, 0.20] | -1.17 [-2.47, 0.08] | -0.64 [-1.46, 0.13] | -4 | Fig. 5: close to N^-4 for the 3-layer KAN | -0.66 [-0.73, -0.59] | 20 | 86 |
| four_var | [4, 4, 2, 1] | [3, 5, 10, 20] | -1.62 [-2.34, -0.65] | -2.16 [-2.86, -1.01] | -1.02 [-1.46, -0.41] | -4 | Fig. 5: close to N^-4 for the 3-layer KAN | -0.66 [-0.73, -0.59] | 20 | 33 |

Stricter regime (N <= 250) as a sensitivity check:

| function | KAN shape | fit range (G) | slope vs N (mean) | slope vs N (median) |
|---|---|---|---|---|
| bessel | [1, 1] | [20, 50, 100, 200] | -0.41 [-0.55, -0.23] | -4.91 [-4.91, -4.90] |
| exp_sin | [2, 1, 1] | [3, 5, 10, 20, 50] | -1.31 [-2.35, -0.30] | -2.92 [-4.55, -1.30] |
| product | [2, 2, 1] | [3, 5, 10, 20] | -2.06 [-3.43, -0.98] | -2.84 [-4.68, -1.29] |
| four_var | [4, 2, 1, 1] | [3, 5, 10] | -1.90 [-3.87, 0.01] | -2.15 [-4.08, -0.23] |
| four_var | [4, 4, 2, 1] | [3] | n/a | n/a |

Converged seeds only (train RMSE within 10x of the best seed at every G of the main fit range; chosen on TRAIN error only). Shows the slope when optimization doesn't get stuck:

| function | KAN shape | seeds kept | fit range (G) | slope vs N (mean RMSE) | slope vs N (median RMSE) | slope vs N (train RMSE) |
|---|---|---|---|---|---|---|
| bessel | [1, 1] | [0, 1, 2, 3, 4] (5/5) | [20, 50, 100, 200, 500] | 0.89 [0.79, 1.01] | -4.39 [-4.42, -4.35] | -4.28 [-4.31, -4.24] |
| exp_sin | [2, 1, 1] | [0, 1, 2] (3/5) | [3, 5, 10, 20, 50, 100, 200] | 0.26 [-0.19, 1.10] | -2.72 [-2.93, -2.31] | -2.66 [-2.85, -2.29] |
| product | [2, 2, 1] | [0] (1/5) | [3, 5, 10, 20, 50, 100] | -0.82 (1 seed, no CI) | -3.11 (1 seed, no CI) | -3.08 (1 seed, no CI) |
| four_var | [4, 2, 1, 1] | [2, 4] (2/5) | [3, 5, 10, 20, 50] | -2.42 [-2.79, -2.06] | -2.96 [-3.31, -2.62] | -3.02 [-3.38, -2.66] |
| four_var | [4, 4, 2, 1] | [0, 1, 2, 3] (4/5) | [3, 5, 10, 20] | -2.08 [-2.42, -1.61] | -2.72 [-2.94, -2.49] | -2.63 [-2.76, -2.45] |
