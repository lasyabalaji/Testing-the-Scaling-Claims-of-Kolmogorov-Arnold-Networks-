# Failed fits and restart costs (no run is dropped)

KAN runs used: first-layer grid kept on [-1,1] (post-checkpoint boundary fix). Fixed setup: domain [-1,1]^d, 1000 train / 1000 test, seeds [0]. Metric: RMSE = sqrt(mean sq. error); x-axis N = parameter count.

Failure rule (chosen after the first stuck runs were seen; same for every model family): a run fails at a configuration if it diverged or its TRAIN RMSE > 10x the best seed's train RMSE at that configuration. Relative rule: it flags seeds stuck far above what the same model reached with another seed.

Best of R restarts = keep the lowest-TRAIN-RMSE run of R seeds. Expected value over all C(n, R) subsets of the saved seeds (geo-mean test RMSE). Its COST is R x one run's training time.

## 1. How often does training fail? (pooled over all sizes / grids of each family)

| model family | function | failed runs / all runs | rate | configs with >= 1 failure |
|---|---|---|---|---|
| KAN LBFGS + grid ext. (Phase 2) | exp_sin | 0 / 6 | 0% | 0 / 6 |
| KAN LBFGS + grid ext. (Phase 2) | product | 0 / 6 | 0% | 0 / 6 |
| MLP LBFGS (Phase 2 sweep) | exp_sin | 0 / 6 | 0% | 0 / 6 |
| MLP LBFGS (Phase 2 sweep) | product | 0 / 6 | 0% | 0 / 6 |
| MLP LBFGS, matched N (Phase 3) | exp_sin | 0 / 6 | 0% | 0 / 6 |
| MLP LBFGS, matched N (Phase 3) | product | 0 / 6 | 0% | 0 / 6 |
| KAN Adam, fixed G (Phase 3) | exp_sin | 0 / 9 | 0% | 0 / 9 |
| KAN Adam, fixed G (Phase 3) | product | 0 / 9 | 0% | 0 / 9 |
| MLP Adam (Phase 3) | exp_sin | 0 / 9 | 0% | 0 / 9 |
| MLP Adam (Phase 3) | product | 0 / 9 | 0% | 0 / 9 |

KAN failures per grid size (Phase 2, LBFGS + grid extension):

| function | shape | G | N | failed / runs | failed seeds | worst/best train RMSE |
|---|---|---|---|---|---|---|
| exp_sin | [2, 1, 1] | 3 | 24 | 0 / 1 | [] | 1.0 |
| exp_sin | [2, 1, 1] | 5 | 30 | 0 / 1 | [] | 1.0 |
| exp_sin | [2, 1, 1] | 10 | 45 | 0 / 1 | [] | 1.0 |
| exp_sin | [2, 1, 1] | 20 | 75 | 0 / 1 | [] | 1.0 |
| exp_sin | [2, 1, 1] | 50 | 165 | 0 / 1 | [] | 1.0 |
| exp_sin | [2, 1, 1] | 100 | 315 | 0 / 1 | [] | 1.0 |
| product | [2, 2, 1] | 3 | 48 | 0 / 1 | [] | 1.0 |
| product | [2, 2, 1] | 5 | 60 | 0 / 1 | [] | 1.0 |
| product | [2, 2, 1] | 10 | 90 | 0 / 1 | [] | 1.0 |
| product | [2, 2, 1] | 20 | 150 | 0 / 1 | [] | 1.0 |
| product | [2, 2, 1] | 50 | 330 | 0 / 1 | [] | 1.0 |
| product | [2, 2, 1] | 100 | 630 | 0 / 1 | [] | 1.0 |

## 2a. Matched parameter count, with restarts and their cost

R = 1 is a single run (all seeds, nothing removed). Cost = R x mean training time of one run.

| function | G | N KAN / N MLP | R | KAN test RMSE | KAN P(fail) | KAN cost (s) | MLP test RMSE | MLP P(fail) | MLP cost (s) |
|---|---|---|---|---|---|---|---|---|---|
| exp_sin | 3 | 24 / 25 | 1 | 1.56e-02 | 0% | 5 | 6.32e-02 | 0% | 3 |
| exp_sin | 5 | 30 / 25 | 1 | 6.09e-03 | 0% | 11 | 6.32e-02 | 0% | 3 |
| exp_sin | 10 | 45 / 51 | 1 | 4.01e-04 | 0% | 19 | 2.11e-02 | 0% | 4 |
| exp_sin | 20 | 75 / 67 | 1 | 4.19e-04 | 0% | 25 | 1.12e-02 | 0% | 4 |
| exp_sin | 50 | 165 / 177 | 1 | 4.94e-03 | 0% | 32 | 5.80e-03 | 0% | 4 |
| exp_sin | 100 | 315 / 301 | 1 | 3.69e-02 | 0% | 39 | 5.49e-03 | 0% | 4 |
| product | 3 | 48 / 51 | 1 | 1.54e-03 | 0% | 7 | 8.80e-04 | 0% | 4 |
| product | 5 | 60 / 67 | 1 | 2.73e-04 | 0% | 16 | 1.08e-03 | 0% | 4 |
| product | 10 | 90 / 85 | 1 | 6.02e-05 | 0% | 25 | 9.42e-04 | 0% | 4 |
| product | 20 | 150 / 151 | 1 | 2.69e-05 | 0% | 34 | 7.28e-04 | 0% | 4 |
| product | 50 | 330 / 337 | 1 | 1.95e-05 | 0% | 42 | 9.44e-04 | 0% | 4 |
| product | 100 | 630 / 645 | 1 | 2.54e-04 | 0% | 53 | 7.43e-04 | 0% | 5 |

## 2b. Matched wall-clock budget, restarts paid out of the same budget

Budget T covers all R restarts: each gets T/R seconds. MLP config chosen by train RMSE at T/R.

| function | budget T (s) | R | s per restart | KAN test RMSE | KAN P(fail) | KAN G reached | MLP config | MLP test RMSE | MLP P(fail) |
|---|---|---|---|---|---|---|---|---|---|
| exp_sin | 1 | 1 | 1.0 | n/a | n/a | n/a | D3W20 | 3.57e-02 | 0% |
| exp_sin | 1 | 2 | 0.5 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 1 | 3 | 0.3 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 3 | 1 | 3.0 | 1.59e-02 | 0% | 3 | D3W20 | 1.03e-02 | 0% |
| exp_sin | 3 | 2 | 1.5 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 3 | 3 | 1.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 10 | 1 | 10.0 | 6.09e-03 | 0% | 5 | D3W20 | 4.32e-03 | 0% |
| exp_sin | 10 | 2 | 5.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 10 | 3 | 3.3 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 30 | 1 | 30.0 | 4.95e-03 | 0% | 50 | D3W20 | 4.32e-03 | 0% |
| exp_sin | 30 | 2 | 15.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 30 | 3 | 10.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 100 | 1 | 100.0 | 3.69e-02 | 0% | 100 | D3W20 | 4.32e-03 | 0% |
| exp_sin | 100 | 2 | 50.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 100 | 3 | 33.3 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 1 | 1 | 1.0 | n/a | n/a | n/a | D2W20 | 6.74e-04 | 0% |
| product | 1 | 2 | 0.5 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 1 | 3 | 0.3 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 3 | 1 | 3.0 | n/a | n/a | n/a | D2W5 | 6.11e-04 | 0% |
| product | 3 | 2 | 1.5 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 3 | 3 | 1.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 10 | 1 | 10.0 | 1.54e-03 | 0% | 3 | D2W5 | 6.09e-04 | 0% |
| product | 10 | 2 | 5.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 10 | 3 | 3.3 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 30 | 1 | 30.0 | 2.83e-05 | 0% | 20 | D2W5 | 6.09e-04 | 0% |
| product | 30 | 2 | 15.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 30 | 3 | 10.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 100 | 1 | 100.0 | 2.54e-04 | 0% | 100 | D2W5 | 6.09e-04 | 0% |
| product | 100 | 2 | 50.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 100 | 3 | 33.3 | n/a | n/a | n/a | n/a | n/a | n/a |

## 3. What limits the observed rate? (slopes vs N, RMSE units, Phase 2 fit range, 95% CI over seeds)

Reference: 1D least-squares spline fits reach about -4 (Phase 1 unit tests), so the spline basis itself is not the limit. -4 is the theoretical upper-bound rate, not a prediction.

| function | shape | fit range G | train slope (all seeds) | train slope (best seed) | test slope (mean RMSE) | test slope (median RMSE) | test slope (best of 3) | failed share in range | mean/median test RMSE at max G | edge-band share of sq. error at max G (share of points) |
|---|---|---|---|---|---|---|---|---|---|---|
| exp_sin | [2, 1, 1] | [3, 5, 10, 20, 50, 100] | -2.63 | -2.63 | 0.51 | -2.71 | n/a | 0% | 4651.6 | 100% (18%) |
| product | [2, 2, 1] | [3, 5, 10, 20, 50, 100] | -2.07 | -2.07 | -0.72 | -2.21 | n/a | 0% | 110.2 | 100% (18%) |
