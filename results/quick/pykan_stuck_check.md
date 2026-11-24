# Ground truth: official pykan vs my KAN, failure rate (same data, same rule, every run counted)

pykan: 1 seeds, G = [3, 5], 10 LBFGS steps per grid (fit() + refine()). Mine: Phase 2 runs (first-layer grid kept on [-1,1] (post-checkpoint boundary fix)), same G values. Failure = train RMSE > 10x the best seed of the SAME implementation at that G. Seeds can't be matched one to one (different initialisation).

| function | shape | G | pykan failed / runs | my KAN failed / runs | pykan train RMSE best / worst | mine train RMSE best / worst | pykan test RMSE (geo-mean, all seeds) | mine test RMSE (geo-mean, all seeds) |
|---|---|---|---|---|---|---|---|---|
| exp_sin | [2, 1, 1] | 3 | 0 / 1 | 0 / 1 | 6.6e-01 / 6.6e-01 | 1.5e-02 / 1.5e-02 | 6.72e-01 | 1.56e-02 |
| exp_sin | [2, 1, 1] | 5 | 0 / 1 | 0 / 1 | 6.6e-01 / 6.6e-01 | 6.0e-03 / 6.0e-03 | 6.82e-01 | 6.09e-03 |
| product | [2, 2, 1] | 3 | 0 / 1 | 0 / 1 | 4.0e-03 / 4.0e-03 | 1.6e-03 / 1.6e-03 | 3.76e-03 | 1.54e-03 |
| product | [2, 2, 1] | 5 | 0 / 1 | 0 / 1 | 2.5e-03 / 2.5e-03 | 2.5e-04 / 2.5e-04 | 2.33e-03 | 2.73e-04 |
