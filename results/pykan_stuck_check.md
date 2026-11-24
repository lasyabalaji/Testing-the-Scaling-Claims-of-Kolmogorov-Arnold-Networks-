# Ground truth: official pykan vs my KAN, failure rate (same data, same rule, every run counted)

pykan: 10 seeds, G = [3, 5, 10, 20], 200 LBFGS steps per grid (fit() + refine()). Mine: Phase 2 runs (MIXED: first-layer grid kept on [-1,1] (boundary fix) for bessel [1, 1], exp_sin [2, 1, 1], product [2, 2, 1]; checkpoint grid (before fix) for four_var [4, 2, 1, 1], four_var [4, 4, 2, 1]), same G values. Failure = train RMSE > 10x the best seed of the SAME implementation at that G. Seeds can't be matched one to one (different initialisation).

| function | shape | G | pykan failed / runs | my KAN failed / runs | pykan train RMSE best / worst | mine train RMSE best / worst | pykan test RMSE (geo-mean, all seeds) | mine test RMSE (geo-mean, all seeds) |
|---|---|---|---|---|---|---|---|---|
| exp_sin | [2, 1, 1] | 3 | 8 / 10 | 2 / 5 | 1.8e-02 / 6.4e-01 | 1.5e-02 / 6.3e-01 | 3.09e-01 | 6.82e-02 |
| exp_sin | [2, 1, 1] | 5 | 8 / 10 | 2 / 5 | 6.3e-03 / 6.1e-01 | 6.0e-03 / 6.0e-01 | 2.48e-01 | 3.84e-02 |
| exp_sin | [2, 1, 1] | 10 | 9 / 10 | 2 / 5 | 3.9e-04 / 5.4e-01 | 2.9e-04 / 4.8e-01 | 1.48e-01 | 6.97e-03 |
| exp_sin | [2, 1, 1] | 20 | 9 / 10 | 2 / 5 | 4.0e-05 / 6.3e-01 | 1.8e-05 / 3.8e-01 | 5.92e-02 | 3.61e-03 |
| product | [2, 2, 1] | 3 | 1 / 10 | 0 / 5 | 6.6e-05 / 9.8e-04 | 1.6e-04 / 1.3e-03 | 2.12e-04 | 6.18e-04 |
| product | [2, 2, 1] | 5 | 3 / 10 | 3 / 5 | 8.7e-06 / 5.3e-04 | 2.6e-05 / 8.9e-04 | 3.74e-05 | 2.62e-04 |
| product | [2, 2, 1] | 10 | 3 / 10 | 4 / 5 | 8.3e-07 / 1.1e-04 | 3.0e-06 / 6.6e-04 | 5.07e-06 | 8.72e-05 |
| product | [2, 2, 1] | 20 | 3 / 10 | 4 / 5 | 8.3e-08 / 8.6e-05 | 6.0e-07 / 5.1e-04 | 5.45e-06 | 5.37e-05 |
