# Does grid placement explain why pykan gets stuck less often on xy [2,2,1]?

Only change vs pykan_stuck_check: grid_eps = 1.0 (uniform grid, like mine). Same data, same test set (domain [-1,1]^2, 1000 train / 1000 test), seeds 0-9 for pykan, G = [3, 5, 10, 20], 200 LBFGS steps per grid. Mine: Phase 2 runs (first-layer grid kept on [-1,1] (post-checkpoint boundary fix)). Failure = train RMSE > 10x the best seed of the SAME model at that G; every run counted. Metric: RMSE = sqrt(mean sq. error); x-axis: grid size G.

| G | model | failed / runs | train RMSE best / worst | test RMSE (geo-mean, all seeds) |
|---|---|---|---|---|
| 3 | pykan, default grid (grid_eps=0.02) | 1 / 10 | 6.6e-05 / 9.8e-04 | 2.12e-04 |
| 3 | pykan, uniform grid (grid_eps=1.0) | 0 / 10 | 1.2e-04 / 7.1e-04 | 2.62e-04 |
| 3 | my KAN (uniform grid) | 0 / 5 | 1.6e-04 / 1.3e-03 | 6.18e-04 |
| 5 | pykan, default grid (grid_eps=0.02) | 3 / 10 | 8.7e-06 / 5.3e-04 | 3.74e-05 |
| 5 | pykan, uniform grid (grid_eps=1.0) | 3 / 10 | 1.1e-05 / 4.2e-04 | 4.18e-05 |
| 5 | my KAN (uniform grid) | 3 / 5 | 2.6e-05 / 8.9e-04 | 2.62e-04 |
| 10 | pykan, default grid (grid_eps=0.02) | 3 / 10 | 8.3e-07 / 1.1e-04 | 5.07e-06 |
| 10 | pykan, uniform grid (grid_eps=1.0) | 4 / 10 | 6.1e-07 / 1.2e-04 | 4.06e-06 |
| 10 | my KAN (uniform grid) | 4 / 5 | 3.0e-06 / 6.6e-04 | 8.72e-05 |
| 20 | pykan, default grid (grid_eps=0.02) | 3 / 10 | 8.3e-08 / 8.6e-05 | 5.45e-06 |
| 20 | pykan, uniform grid (grid_eps=1.0) | 4 / 10 | 3.7e-08 / 5.7e-05 | 2.23e-06 |
| 20 | my KAN (uniform grid) | 4 / 5 | 6.0e-07 / 5.1e-04 | 5.37e-05 |
