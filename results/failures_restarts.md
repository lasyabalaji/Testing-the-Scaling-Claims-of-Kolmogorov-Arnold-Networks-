# Failed fits and restart costs (no run is dropped)

KAN runs used: MIXED: first-layer grid kept on [-1,1] (boundary fix) for bessel [1, 1], exp_sin [2, 1, 1], product [2, 2, 1]; checkpoint grid (before fix) for four_var [4, 2, 1, 1], four_var [4, 4, 2, 1]. Fixed setup: domain [-1,1]^d, 1000 train / 1000 test, seeds [0, 1, 2, 3, 4]. Metric: RMSE = sqrt(mean sq. error); x-axis N = parameter count.

Failure rule (fixed in advance, same for every model family): a run fails at a configuration if it diverged or its TRAIN RMSE > 10x the best seed's train RMSE at that configuration. Relative rule: it flags seeds stuck far above what the same model reached with another seed.

Best of R restarts = keep the lowest-TRAIN-RMSE run of R seeds. Expected value over all C(n, R) subsets of the saved seeds (geo-mean test RMSE). Its COST is R x one run's training time.

## 1. How often does training fail? (pooled over all sizes / grids of each family)

| model family | function | failed runs / all runs | rate | configs with >= 1 failure |
|---|---|---|---|---|
| KAN LBFGS + grid ext. (Phase 2) | bessel | 0 / 45 | 0% | 0 / 9 |
| KAN LBFGS + grid ext. (Phase 2) | exp_sin | 23 / 45 | 51% | 9 / 9 |
| KAN LBFGS + grid ext. (Phase 2) | four_var | 41 / 90 | 46% | 17 / 18 |
| KAN LBFGS + grid ext. (Phase 2) | product | 29 / 45 | 64% | 8 / 9 |
| MLP LBFGS (Phase 2 sweep) | bessel | 2 / 75 | 3% | 2 / 15 |
| MLP LBFGS (Phase 2 sweep) | exp_sin | 1 / 150 | 1% | 1 / 30 |
| MLP LBFGS (Phase 2 sweep) | four_var | 0 / 75 | 0% | 0 / 15 |
| MLP LBFGS (Phase 2 sweep) | product | 0 / 75 | 0% | 0 / 15 |
| MLP LBFGS, matched N (Phase 3) | exp_sin | 4 / 45 | 9% | 2 / 9 |
| MLP LBFGS, matched N (Phase 3) | product | 0 / 45 | 0% | 0 / 9 |
| KAN Adam, fixed G (Phase 3) | exp_sin | 10 / 30 | 33% | 4 / 6 |
| KAN Adam, fixed G (Phase 3) | product | 1 / 30 | 3% | 1 / 6 |
| MLP Adam (Phase 3) | exp_sin | 0 / 25 | 0% | 0 / 5 |
| MLP Adam (Phase 3) | product | 0 / 25 | 0% | 0 / 5 |

KAN failures per grid size (Phase 2, LBFGS + grid extension):

| function | shape | G | N | failed / runs | failed seeds | worst/best train RMSE |
|---|---|---|---|---|---|---|
| bessel | [1, 1] | 3 | 8 | 0 / 5 | [] | 1.0 |
| bessel | [1, 1] | 5 | 10 | 0 / 5 | [] | 1.0 |
| bessel | [1, 1] | 10 | 15 | 0 / 5 | [] | 1.0 |
| bessel | [1, 1] | 20 | 25 | 0 / 5 | [] | 1.0 |
| bessel | [1, 1] | 50 | 55 | 0 / 5 | [] | 1.0 |
| bessel | [1, 1] | 100 | 105 | 0 / 5 | [] | 1.2 |
| bessel | [1, 1] | 200 | 205 | 0 / 5 | [] | 1.6 |
| bessel | [1, 1] | 500 | 505 | 0 / 5 | [] | 1.2 |
| bessel | [1, 1] | 1000 | 1005 | 0 / 5 | [] | 2.8 |
| exp_sin | [2, 1, 1] | 3 | 24 | 2 / 5 | [3, 4] | 41.7 |
| exp_sin | [2, 1, 1] | 5 | 30 | 2 / 5 | [3, 4] | 100.3 |
| exp_sin | [2, 1, 1] | 10 | 45 | 2 / 5 | [3, 4] | 1691.2 |
| exp_sin | [2, 1, 1] | 20 | 75 | 2 / 5 | [3, 4] | 20860.4 |
| exp_sin | [2, 1, 1] | 50 | 165 | 3 / 5 | [1, 3, 4] | 48190.6 |
| exp_sin | [2, 1, 1] | 100 | 315 | 3 / 5 | [1, 3, 4] | 52640.4 |
| exp_sin | [2, 1, 1] | 200 | 615 | 3 / 5 | [1, 3, 4] | 56822.1 |
| exp_sin | [2, 1, 1] | 500 | 1515 | 3 / 5 | [1, 3, 4] | 68565.4 |
| exp_sin | [2, 1, 1] | 1000 | 3015 | 3 / 5 | [1, 3, 4] | 85706.3 |
| four_var | [4, 2, 1, 1] | 3 | 88 | 3 / 5 | [0, 1, 3] | 63.8 |
| four_var | [4, 2, 1, 1] | 5 | 110 | 3 / 5 | [0, 1, 3] | 152.6 |
| four_var | [4, 2, 1, 1] | 10 | 165 | 3 / 5 | [0, 1, 3] | 1175.9 |
| four_var | [4, 2, 1, 1] | 20 | 275 | 3 / 5 | [0, 1, 3] | 6027.8 |
| four_var | [4, 2, 1, 1] | 50 | 605 | 3 / 5 | [0, 1, 3] | 14393.6 |
| four_var | [4, 2, 1, 1] | 100 | 1155 | 3 / 5 | [0, 1, 3] | 14222.7 |
| four_var | [4, 2, 1, 1] | 200 | 2255 | 4 / 5 | [0, 1, 3, 4] | 144305.9 |
| four_var | [4, 2, 1, 1] | 500 | 5555 | 4 / 5 | [0, 1, 3, 4] | 281477.5 |
| four_var | [4, 2, 1, 1] | 1000 | 11055 | 3 / 5 | [0, 1, 3] | 281385.3 |
| four_var | [4, 4, 2, 1] | 3 | 208 | 1 / 5 | [4] | 47.7 |
| four_var | [4, 4, 2, 1] | 5 | 260 | 1 / 5 | [4] | 124.8 |
| four_var | [4, 4, 2, 1] | 10 | 390 | 1 / 5 | [4] | 322.4 |
| four_var | [4, 4, 2, 1] | 20 | 650 | 1 / 5 | [4] | 379.0 |
| four_var | [4, 4, 2, 1] | 50 | 1430 | 0 / 5 | [] | 4.4 |
| four_var | [4, 4, 2, 1] | 100 | 2730 | 1 / 5 | [4] | 19.1 |
| four_var | [4, 4, 2, 1] | 200 | 5330 | 3 / 5 | [2, 3, 4] | 438.0 |
| four_var | [4, 4, 2, 1] | 500 | 13130 | 2 / 5 | [2, 4] | 11386.6 |
| four_var | [4, 4, 2, 1] | 1000 | 26130 | 2 / 5 | [2, 4] | 10543.7 |
| product | [2, 2, 1] | 3 | 48 | 0 / 5 | [] | 8.0 |
| product | [2, 2, 1] | 5 | 60 | 3 / 5 | [1, 2, 4] | 34.7 |
| product | [2, 2, 1] | 10 | 90 | 4 / 5 | [1, 2, 3, 4] | 223.0 |
| product | [2, 2, 1] | 20 | 150 | 4 / 5 | [1, 2, 3, 4] | 853.4 |
| product | [2, 2, 1] | 50 | 330 | 4 / 5 | [1, 2, 3, 4] | 5097.2 |
| product | [2, 2, 1] | 100 | 630 | 4 / 5 | [1, 2, 3, 4] | 8346.1 |
| product | [2, 2, 1] | 200 | 1230 | 4 / 5 | [1, 2, 3, 4] | 3614.7 |
| product | [2, 2, 1] | 500 | 3030 | 3 / 5 | [1, 2, 4] | 462.7 |
| product | [2, 2, 1] | 1000 | 6030 | 3 / 5 | [1, 2, 4] | 20.4 |

## 2a. Matched parameter count, with restarts and their cost

R = 1 is a single run (all seeds, nothing removed). Cost = R x mean training time of one run.

| function | G | N KAN / N MLP | R | KAN test RMSE | KAN P(fail) | KAN cost (s) | MLP test RMSE | MLP P(fail) | MLP cost (s) |
|---|---|---|---|---|---|---|---|---|---|
| exp_sin | 3 | 24 / 25 | 1 | 6.82e-02 | 40% | 59 | 5.95e-02 | 40% | 31 |
| exp_sin | 3 | 24 / 25 | 2 | 2.23e-02 | 10% | 118 | 2.16e-02 | 10% | 63 |
| exp_sin | 3 | 24 / 25 | 3 | 1.54e-02 | 0% | 177 | 1.50e-02 | 0% | 94 |
| exp_sin | 5 | 30 / 25 | 1 | 3.84e-02 | 40% | 122 | 5.95e-02 | 40% | 33 |
| exp_sin | 5 | 30 / 25 | 2 | 9.62e-03 | 10% | 244 | 2.16e-02 | 10% | 65 |
| exp_sin | 5 | 30 / 25 | 3 | 6.10e-03 | 0% | 366 | 1.50e-02 | 0% | 98 |
| exp_sin | 10 | 45 / 51 | 1 | 6.97e-03 | 40% | 178 | 5.40e-03 | 0% | 25 |
| exp_sin | 10 | 45 / 51 | 2 | 7.94e-04 | 10% | 357 | 3.55e-03 | 0% | 51 |
| exp_sin | 10 | 45 / 51 | 3 | 3.87e-04 | 0% | 535 | 2.76e-03 | 0% | 76 |
| exp_sin | 20 | 75 / 67 | 1 | 3.61e-03 | 40% | 237 | 3.21e-03 | 0% | 30 |
| exp_sin | 20 | 75 / 67 | 2 | 3.65e-04 | 10% | 474 | 2.69e-03 | 0% | 60 |
| exp_sin | 20 | 75 / 67 | 3 | 2.10e-04 | 0% | 711 | 2.42e-03 | 0% | 90 |
| exp_sin | 50 | 165 / 177 | 1 | 7.62e-03 | 60% | 302 | 1.99e-03 | 0% | 34 |
| exp_sin | 50 | 165 / 177 | 2 | 1.29e-03 | 30% | 604 | 1.61e-03 | 0% | 68 |
| exp_sin | 50 | 165 / 177 | 3 | 1.07e-03 | 10% | 906 | 1.49e-03 | 0% | 102 |
| exp_sin | 100 | 315 / 301 | 1 | 3.13e-02 | 60% | 364 | 1.71e-03 | 0% | 36 |
| exp_sin | 100 | 315 / 301 | 2 | 1.03e-02 | 30% | 729 | 1.45e-03 | 0% | 73 |
| exp_sin | 100 | 315 / 301 | 3 | 1.06e-02 | 10% | 1093 | 1.32e-03 | 0% | 109 |
| exp_sin | 200 | 615 / 595 | 1 | 8.76e-02 | 60% | 433 | 1.31e-03 | 0% | 48 |
| exp_sin | 200 | 615 / 595 | 2 | 4.59e-02 | 30% | 867 | 1.21e-03 | 0% | 96 |
| exp_sin | 200 | 615 / 595 | 3 | 6.07e-02 | 10% | 1300 | 1.16e-03 | 0% | 144 |
| exp_sin | 500 | 1515 / 1477 | 1 | 1.36e-01 | 60% | 505 | 1.47e-03 | 0% | 48 |
| exp_sin | 500 | 1515 / 1477 | 2 | 8.18e-02 | 30% | 1010 | 1.36e-03 | 0% | 95 |
| exp_sin | 500 | 1515 / 1477 | 3 | 1.15e-01 | 10% | 1515 | 1.28e-03 | 0% | 143 |
| exp_sin | 1000 | 3015 / 2965 | 1 | 1.59e-01 | 60% | 621 | 1.33e-03 | 0% | 57 |
| exp_sin | 1000 | 3015 / 2965 | 2 | 9.61e-02 | 30% | 1243 | 1.16e-03 | 0% | 114 |
| exp_sin | 1000 | 3015 / 2965 | 3 | 1.35e-01 | 10% | 1864 | 1.09e-03 | 0% | 170 |
| product | 3 | 48 / 51 | 1 | 6.18e-04 | 0% | 100 | 9.00e-04 | 0% | 29 |
| product | 3 | 48 / 51 | 2 | 3.91e-04 | 0% | 201 | 7.58e-04 | 0% | 57 |
| product | 3 | 48 / 51 | 3 | 2.78e-04 | 0% | 301 | 6.92e-04 | 0% | 86 |
| product | 5 | 60 / 67 | 1 | 2.62e-04 | 60% | 212 | 9.24e-04 | 0% | 27 |
| product | 5 | 60 / 67 | 2 | 1.11e-04 | 30% | 424 | 8.80e-04 | 0% | 54 |
| product | 5 | 60 / 67 | 3 | 5.83e-05 | 10% | 636 | 8.66e-04 | 0% | 81 |
| product | 10 | 90 / 85 | 1 | 8.72e-05 | 80% | 314 | 7.83e-04 | 0% | 24 |
| product | 10 | 90 / 85 | 2 | 2.38e-05 | 60% | 629 | 7.34e-04 | 0% | 49 |
| product | 10 | 90 / 85 | 3 | 9.55e-06 | 40% | 943 | 7.13e-04 | 0% | 73 |
| product | 20 | 150 / 151 | 1 | 5.37e-05 | 80% | 424 | 6.80e-04 | 0% | 25 |
| product | 20 | 150 / 151 | 2 | 1.15e-05 | 60% | 848 | 5.98e-04 | 0% | 50 |
| product | 20 | 150 / 151 | 3 | 3.98e-06 | 40% | 1272 | 5.62e-04 | 0% | 75 |
| product | 50 | 330 / 337 | 1 | 7.72e-05 | 80% | 528 | 6.93e-04 | 0% | 27 |
| product | 50 | 330 / 337 | 2 | 1.71e-05 | 60% | 1056 | 6.01e-04 | 0% | 54 |
| product | 50 | 330 / 337 | 3 | 7.08e-06 | 40% | 1584 | 5.48e-04 | 0% | 81 |
| product | 100 | 630 / 645 | 1 | 1.96e-04 | 80% | 609 | 6.44e-04 | 0% | 37 |
| product | 100 | 630 / 645 | 2 | 4.13e-05 | 60% | 1218 | 5.16e-04 | 0% | 74 |
| product | 100 | 630 / 645 | 3 | 2.07e-05 | 40% | 1827 | 4.42e-04 | 0% | 110 |
| product | 200 | 1230 / 1255 | 1 | 7.48e-04 | 80% | 674 | 5.89e-04 | 0% | 40 |
| product | 200 | 1230 / 1255 | 2 | 2.64e-04 | 60% | 1347 | 4.89e-04 | 0% | 81 |
| product | 200 | 1230 / 1255 | 3 | 2.36e-04 | 40% | 2021 | 4.36e-04 | 0% | 121 |
| product | 500 | 3030 / 3075 | 1 | 1.95e-03 | 60% | 750 | 5.31e-04 | 0% | 57 |
| product | 500 | 3030 / 3075 | 2 | 3.32e-03 | 30% | 1500 | 4.58e-04 | 0% | 114 |
| product | 500 | 3030 / 3075 | 3 | 2.91e-03 | 10% | 2251 | 4.39e-04 | 0% | 170 |
| product | 1000 | 6030 / 6001 | 1 | 2.32e-03 | 60% | 882 | 5.68e-04 | 0% | 99 |
| product | 1000 | 6030 / 6001 | 2 | 2.83e-03 | 30% | 1763 | 4.92e-04 | 0% | 198 |
| product | 1000 | 6030 / 6001 | 3 | 2.49e-03 | 10% | 2645 | 4.48e-04 | 0% | 297 |

## 2b. Matched wall-clock budget, restarts paid out of the same budget

Budget T covers all R restarts: each gets T/R seconds. MLP config chosen by train RMSE at T/R.

| function | budget T (s) | R | s per restart | KAN test RMSE | KAN P(fail) | KAN G reached | MLP config | MLP test RMSE | MLP P(fail) |
|---|---|---|---|---|---|---|---|---|---|
| exp_sin | 1 | 1 | 1.0 | n/a | n/a | n/a | D3W10 | 1.43e-02 | 0% |
| exp_sin | 1 | 2 | 0.5 | n/a | n/a | n/a | D3W5 | 4.23e-02 | 0% |
| exp_sin | 1 | 3 | 0.3 | n/a | n/a | n/a | n/a | n/a | n/a |
| exp_sin | 3 | 1 | 3.0 | n/a | n/a | n/a | D4W20 | 3.95e-03 | 0% |
| exp_sin | 3 | 2 | 1.5 | n/a | n/a | n/a | D4W20 | 8.18e-03 | 0% |
| exp_sin | 3 | 3 | 1.0 | n/a | n/a | n/a | D3W10 | 1.11e-02 | 0% |
| exp_sin | 10 | 1 | 10.0 | 6.91e-02 | 40% | 3 | D4W20 | 1.26e-03 | 0% |
| exp_sin | 10 | 2 | 5.0 | 2.93e-02 | 10% | 3 | D4W20 | 2.45e-03 | 0% |
| exp_sin | 10 | 3 | 3.3 | n/a | n/a | n/a | D4W20 | 3.25e-03 | 0% |
| exp_sin | 30 | 1 | 30.0 | 6.82e-02 | 40% | 3 | D4W50 | 1.20e-03 | 0% |
| exp_sin | 30 | 2 | 15.0 | 2.25e-02 | 10% | 3 | D4W20 | 1.04e-03 | 0% |
| exp_sin | 30 | 3 | 10.0 | 1.56e-02 | 0% | 3 | D4W20 | 1.22e-03 | 0% |
| exp_sin | 100 | 1 | 100.0 | 3.85e-02 | 40% | 5 | D4W50 | 1.19e-03 | 0% |
| exp_sin | 100 | 2 | 50.0 | 2.23e-02 | 10% | 3 | D4W50 | 1.16e-03 | 0% |
| exp_sin | 100 | 3 | 33.3 | 1.54e-02 | 0% | 3 | D4W50 | 1.18e-03 | 0% |
| exp_sin | 300 | 1 | 300.0 | 1.51e-02 | 60% | 50 | D4W50 | 1.19e-03 | 0% |
| exp_sin | 300 | 2 | 150.0 | 8.08e-04 | 10% | 10 | D4W50 | 1.16e-03 | 0% |
| exp_sin | 300 | 3 | 100.0 | 6.10e-03 | 0% | 5 | D4W50 | 1.17e-03 | 0% |
| exp_sin | 1000 | 1 | 1000.0 | 1.59e-01 | 60% | 1000 | D4W50 | 1.19e-03 | 0% |
| exp_sin | 1000 | 2 | 500.0 | 8.85e-02 | 30% | 500 | D4W50 | 1.16e-03 | 0% |
| exp_sin | 1000 | 3 | 333.3 | 2.94e-02 | 10% | 100 | D4W50 | 1.17e-03 | 0% |
| product | 1 | 1 | 1.0 | n/a | n/a | n/a | D2W20 | 1.64e-03 | 0% |
| product | 1 | 2 | 0.5 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 1 | 3 | 0.3 | n/a | n/a | n/a | n/a | n/a | n/a |
| product | 3 | 1 | 3.0 | n/a | n/a | n/a | D2W20 | 6.34e-04 | 0% |
| product | 3 | 2 | 1.5 | n/a | n/a | n/a | D4W20 | 1.14e-03 | 0% |
| product | 3 | 3 | 1.0 | n/a | n/a | n/a | D2W20 | 1.26e-03 | 0% |
| product | 10 | 1 | 10.0 | 3.12e-03 | 0% | 3 | D2W10 | 5.43e-04 | 0% |
| product | 10 | 2 | 5.0 | n/a | n/a | n/a | D2W10 | 4.37e-04 | 0% |
| product | 10 | 3 | 3.3 | n/a | n/a | n/a | D2W20 | 4.66e-04 | 0% |
| product | 30 | 1 | 30.0 | 1.13e-03 | 0% | 3 | D2W10 | 5.34e-04 | 0% |
| product | 30 | 2 | 15.0 | 2.04e-03 | 0% | 3 | D2W10 | 4.27e-04 | 0% |
| product | 30 | 3 | 10.0 | 1.94e-03 | 0% | 3 | D2W10 | 3.63e-04 | 0% |
| product | 100 | 1 | 100.0 | 4.21e-04 | 0% | 5 | D2W10 | 5.30e-04 | 0% |
| product | 100 | 2 | 50.0 | 4.10e-04 | 0% | 3 | D2W10 | 4.19e-04 | 0% |
| product | 100 | 3 | 33.3 | 5.87e-04 | 0% | 3 | D2W10 | 3.54e-04 | 0% |
| product | 300 | 1 | 300.0 | 1.48e-04 | 60% | 50 | D2W10 | 5.30e-04 | 0% |
| product | 300 | 2 | 150.0 | 1.45e-04 | 30% | 5 | D2W10 | 4.19e-04 | 0% |
| product | 300 | 3 | 100.0 | 1.73e-04 | 0% | 5 | D2W10 | 3.53e-04 | 0% |
| product | 1000 | 1 | 1000.0 | 2.31e-03 | 60% | 1000 | D2W10 | 5.30e-04 | 0% |
| product | 1000 | 2 | 500.0 | 3.84e-04 | 30% | 200 | D2W10 | 4.19e-04 | 0% |
| product | 1000 | 3 | 333.3 | 1.03e-05 | 10% | 50 | D2W10 | 3.53e-04 | 0% |

## 3. What limits the observed rate? (slopes vs N, RMSE units, Phase 2 fit range, 95% CI over seeds)

Reference: 1D least-squares spline fits reach about -4 (Phase 1 unit tests), so the spline basis itself is not the limit. -4 is the theoretical upper-bound rate, not a prediction.

| function | shape | fit range G | train slope (all seeds) | train slope (best seed) | test slope (mean RMSE) | test slope (median RMSE) | test slope (best of 3) | failed share in range | mean/median test RMSE at max G | edge-band share of sq. error at max G (share of points) |
|---|---|---|---|---|---|---|---|---|---|---|
| bessel | [1, 1] | [20, 50, 100, 200, 500] | -4.27 [-4.30, -4.24] | -4.31 | -3.47 [-3.54, -3.39] | -4.41 [-4.44, -4.39] | -3.54 [-3.57, -3.39] | 0% | 23.0 | 74% (10%) |
| exp_sin | [2, 1, 1] | [3, 5, 10, 20, 50, 100, 200] | -1.73 [-2.54, -0.92] | -2.94 | 0.17 [-0.13, 0.64] | -1.65 [-2.61, -0.69] | 0.62 [-0.19, 1.10] | 49% | 578.7 | 67% (18%) |
| product | [2, 2, 1] | [3, 5, 10, 20, 50, 100] | -1.38 [-2.35, -0.63] | -3.13 | -0.39 [-0.82, 0.14] | -1.24 [-2.29, -0.42] | -0.86 [-0.97, -0.39] | 63% | 14.0 | 76% (18%) |
| four_var | [4, 2, 1, 1] | [3, 5, 10, 20, 50] | -1.58 [-2.66, -0.59] | -3.38 | -0.87 [-2.03, 0.20] | -1.17 [-2.47, 0.08] | -2.29 [-2.79, 0.07] | 60% | 2.7 | 61% (32%) |
| four_var | [4, 4, 2, 1] | [3, 5, 10, 20] | -2.30 [-2.73, -1.63] | -2.74 | -1.62 [-2.34, -0.65] | -2.16 [-2.86, -1.01] | -2.11 [-2.49, -1.37] | 20% | 2.7 | 65% (32%) |
