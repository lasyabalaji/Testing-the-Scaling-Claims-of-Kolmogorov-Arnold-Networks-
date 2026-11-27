# Does grid placement explain why pykan gets stuck less often on xy [2,2,1]?

Only change vs pykan_stuck_check: grid_eps = 1.0 (uniform grid, like mine). Same data, same test set (domain [-1,1]^2, 1000 train / 1000 test), seeds 0-0 for pykan, G = [3, 5], 10 LBFGS steps per grid. Mine: Phase 2 runs (first-layer grid kept on [-1,1] (post-checkpoint boundary fix)). Failure = train RMSE > 10x the best seed of the SAME model at that G; every run counted. Metric: RMSE = sqrt(mean sq. error); x-axis: grid size G.

| G | model | failed / runs | train RMSE best / worst | test RMSE (geo-mean, all seeds) |
|---|---|---|---|---|
| 3 | pykan, default grid (grid_eps=0.02) | 0 / 1 | 4.0e-03 / 4.0e-03 | 3.76e-03 |
| 3 | pykan, uniform grid (grid_eps=1.0) | 0 / 1 | 5.2e-03 / 5.2e-03 | 5.31e-03 |
| 3 | my KAN (uniform grid) | 0 / 1 | 1.6e-03 / 1.6e-03 | 1.54e-03 |
| 5 | pykan, default grid (grid_eps=0.02) | 0 / 1 | 2.5e-03 / 2.5e-03 | 2.33e-03 |
| 5 | pykan, uniform grid (grid_eps=1.0) | 0 / 1 | 2.9e-03 / 2.9e-03 | 2.87e-03 |
| 5 | my KAN (uniform grid) | 0 / 1 | 2.5e-04 / 2.5e-04 | 2.73e-04 |
