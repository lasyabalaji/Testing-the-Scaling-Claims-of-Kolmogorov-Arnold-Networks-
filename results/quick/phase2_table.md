# Phase 2 - scaling slopes (test RMSE vs parameter count N; 95% bootstrap CI over seeds)

All slopes are in RMSE units (an MSE slope would be twice as steep). -4 is the theoretical
upper-bound rate from Theorem 2.1 (k=3), a reference, not a prediction.

| function | KAN shape | fit range (G) | KAN slope vs N (mean RMSE) | KAN slope vs N (median RMSE) | KAN slope vs G (mean) | reference | paper's reported behaviour | MLP frontier slope (tanh) | best test G | interp. threshold G |
|---|---|---|---|---|---|---|---|---|---|---|
| exp_sin | [2, 1, 1] | [3, 5, 10, 20, 50, 100] | 0.51 (1 seed, no CI) | -3.00 (1 seed, no CI) | 0.23 (1 seed, no CI) | -4 | Fig. 5: close to N^-4; Appendix L: ~G^-3 with mean RMSE, closer to G^-4 with median | -1.02 [-1.02, -1.02] | 10 | 328 |
| product | [2, 2, 1] | [3, 5, 10, 20, 50, 100] | -0.72 (1 seed, no CI) | -2.04 (1 seed, no CI) | -0.65 (1 seed, no CI) | -4 | Fig. 5: close to N^-4 | n/a | 50 | 162 |

Stricter regime (N <= 250) as a sensitivity check:

| function | KAN shape | fit range (G) | slope vs N (mean) | slope vs N (median) |
|---|---|---|---|---|
| exp_sin | [2, 1, 1] | [3, 5, 10, 20, 50] | -0.63 (1 seed, no CI) | -4.08 (1 seed, no CI) |
| product | [2, 2, 1] | [3, 5, 10, 20] | -3.23 (1 seed, no CI) | -4.54 (1 seed, no CI) |

Converged seeds only (train RMSE within 10x of the best seed at every G of the main fit range; chosen on TRAIN error only). Shows the slope when optimization doesn't get stuck:

| function | KAN shape | seeds kept | fit range (G) | slope vs N (mean RMSE) | slope vs N (median RMSE) | slope vs N (train RMSE) |
|---|---|---|---|---|---|---|
| exp_sin | [2, 1, 1] | [0] (1/1) | [3, 5, 10, 20, 50, 100] | 0.51 (1 seed, no CI) | -3.00 (1 seed, no CI) | -2.85 (1 seed, no CI) |
| product | [2, 2, 1] | [0] (1/1) | [3, 5, 10, 20, 50, 100] | -0.72 (1 seed, no CI) | -2.04 (1 seed, no CI) | -1.93 (1 seed, no CI) |
