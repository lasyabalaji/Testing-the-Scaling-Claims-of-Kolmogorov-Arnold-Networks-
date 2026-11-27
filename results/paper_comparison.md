# Paper vs my results (Liu et al., KAN, ICLR 2025)

Every number is read from `results/` (code that ran). All seeds counted; no failed fit removed. Slopes are of RMSE (an MSE slope is twice as steep), vs parameter count N unless stated, with 95% bootstrap CIs over seeds. -4 is Theorem 2.1's upper-bound rate (k=3), a reference, not a prediction. Fixed setup: domain [-1,1]^d, 1000 train / 1000 test points, same test set per function.

KAN runs: first-layer grid kept on [-1,1] (post-checkpoint boundary fix).

Verdict rules: rate claims ✅ if mean-RMSE slope <= -3.5, ⚠️ if median-RMSE or best-seed train slope <= -3.0, else ❌. Implementation check ✅ if within 3x of pykan. Interpolation threshold ✅ if best G within 2.5x of the paper's ~50.

| # | paper's claim (where) | my result | verdict |
|---|---|---|---|
| 1 | Cubic B-splines approximate smooth 1D functions at G^-4 (basis of Thm 2.1, Sec 2.3) | sup-norm slope vs G: sin(pi x): -4.05 (G 5-100); J0(20x): -4.38 (G 20-100) | ✅ reproduced |
| 2 | (implementation) my from-scratch KAN behaves like the official pykan | [2,5,1], G=5, same data, 3 seeds: test RMSE mine 8.33e-04 vs pykan 1.03e-03 (ratio 0.81) | ✅ reproduced |
| 3 | Fig. 5: KAN test RMSE close to N^-4 for bessel [1, 1] (Sec 4) | fit G [20, 50, 100, 200, 500]: mean -3.47 [-3.54, -3.39], median -4.41 [-4.44, -4.39], best-seed train -4.31; 0% of runs failed in range | ⚠️ partly |
| 3 | Fig. 5: KAN test RMSE close to N^-4 for exp_sin [2, 1, 1] (Sec 4) | fit G [3, 5, 10, 20, 50, 100, 200]: mean 0.17 [-0.13, 0.64], median -1.65 [-2.61, -0.69], best-seed train -2.94; 49% of runs failed in range | ❌ not reproduced |
| 3 | Fig. 5: KAN test RMSE close to N^-4 for product [2, 2, 1] (Sec 4) | fit G [3, 5, 10, 20, 50, 100]: mean -0.39 [-0.82, 0.14], median -1.24 [-2.29, -0.42], best-seed train -3.13; 63% of runs failed in range | ⚠️ partly |
| 3 | Fig. 5: KAN test RMSE close to N^-4 for four_var [4, 2, 1, 1] (Sec 4) | fit G [3, 5, 10, 20, 50]: mean -1.34 [-2.43, -0.25], median -1.55 [-2.78, -0.33], best-seed train -3.32; 40% of runs failed in range | ⚠️ partly |
| 3 | Fig. 5: KAN test RMSE close to N^-4 for four_var [4, 4, 2, 1] (Sec 4) | fit G [3, 5, 10, 20]: mean -1.50 [-2.08, -0.94], median -2.59 [-3.03, -2.16], best-seed train -2.92; 20% of runs failed in range | ❌ not reproduced |
| 4 | App. L / Fig. 19: [2,1,1] scales ~G^-3 with mean RMSE, closer to G^-4 with median | vs G: mean 0.05 [-0.20, 0.41], median -1.35 [-2.14, -0.57] | ⚠️ direction reproduced (median steeper), both flatter |
| 5 | (my finding, cf. App. L 'boundary effects') grid kept on [-1,1] vs following the data, bessel [1, 1] | mean-RMSE slope before 0.89 [0.79, 1.01] -> after -3.47 [-3.54, -3.39]; best test RMSE 1.1e-04 -> 2.2e-07 | numbers |
| 5 | (my finding, cf. App. L 'boundary effects') grid kept on [-1,1] vs following the data, exp_sin [2, 1, 1] | mean-RMSE slope before 0.15 [-0.15, 0.64] -> after 0.17 [-0.13, 0.64]; best test RMSE 3.1e-03 -> 3.6e-03 | numbers |
| 5 | (my finding, cf. App. L 'boundary effects') grid kept on [-1,1] vs following the data, product [2, 2, 1] | mean-RMSE slope before -0.51 [-0.99, -0.01] -> after -0.39 [-0.82, 0.14]; best test RMSE 7.3e-05 -> 5.4e-05 | numbers |
| 5 | (my finding, cf. App. L 'boundary effects') grid kept on [-1,1] vs following the data, four_var [4, 2, 1, 1] | mean-RMSE slope before -0.87 [-2.03, 0.20] -> after -1.34 [-2.43, -0.25]; best test RMSE 9.4e-03 -> 1.8e-03 | numbers |
| 5 | (my finding, cf. App. L 'boundary effects') grid kept on [-1,1] vs following the data, four_var [4, 4, 2, 1] | mean-RMSE slope before -1.62 [-2.34, -0.65] -> after -1.50 [-2.08, -0.94]; best test RMSE 1.1e-03 -> 1.4e-03 | numbers |
| 6 | (not in paper) do official pykan runs also get stuck? exp_sin, G=20 | pykan 9/10 failed vs mine 2/5 | pykan fails as often or more: the stuck runs belong to the method, not my code |
| 6 | (not in paper) do official pykan runs also get stuck? product, G=20 | pykan 3/10 failed vs mine 4/5 | pykan fails less: an implementation difference (grid placement / init) contributes |
| 7 | (not reported in paper) how often training fails | KAN: bessel 0%, exp_sin 51%, four_var 42%, product 64%; MLP: bessel 3%, exp_sin 1%, four_var 0%, product 0% | numbers |
| 8 | [2,5,1] with 1000 points: test loss best near the interpolation threshold, G ~ 50 observed (Sec 4) | best G: 50 (median RMSE), 20 (mean RMSE); my threshold 1000/15 - 5 = 62 | ✅ reproduced (median) |
| 9 | Fig. 5: KANs scale better than MLPs (bessel) | KAN [1, 1] -3.47 [-3.54, -3.39] vs MLP frontier -1.19 [-1.30, -1.07] | numbers |
| 9 | Fig. 5: KANs scale better than MLPs (exp_sin) | KAN [2, 1, 1] 0.17 [-0.13, 0.64] vs MLP frontier -1.27 [-1.33, -1.21] | numbers |
| 9 | Fig. 5: KANs scale better than MLPs (product) | KAN [2, 2, 1] -0.39 [-0.82, 0.14] vs MLP frontier -0.67 [-1.25, -0.15] | numbers |
| 9 | Fig. 5: KANs scale better than MLPs (four_var) | KAN [4, 2, 1, 1] -1.34 [-2.43, -0.25], [4, 4, 2, 1] -1.50 [-2.08, -0.94] vs MLP frontier -0.66 [-0.73, -0.59] | numbers |
| 10 | (my comparison, not the paper's) matched N, best size, exp_sin, single run | KAN 3.6e-03 (N=75, 237 s) vs MLP 1.3e-03 (N=595, 48 s) | numbers |
| 10 | (my comparison, not the paper's) matched N, best size, exp_sin, best of 3 (3x cost) | KAN 2.1e-04 (N=75, 711 s) vs MLP 1.1e-03 (N=2965, 170 s) | numbers |
| 10 | (my comparison, not the paper's) matched N, best size, product, single run | KAN 5.4e-05 (N=150, 424 s) vs MLP 5.3e-04 (N=3075, 57 s) | numbers |
| 10 | (my comparison, not the paper's) matched N, best size, product, best of 3 (3x cost) | KAN 4.0e-06 (N=150, 1272 s) vs MLP 4.4e-04 (N=1255, 121 s) | numbers |
| 11 | Sec 4 / App. B: the rate needs LBFGS + grid extension; Adam + fixed grid (exp_sin) | common G [3, 5, 10, 20, 50, 100]: Adam 1.98 [1.64, 2.24] vs LBFGS+ext -0.33 [-0.84, 0.25]; lr chosen (KAN) [0.01] | numbers |
| 11 | Sec 4 / App. B: the rate needs LBFGS + grid extension; Adam + fixed grid (product) | common G [3, 5, 10, 20, 50, 100]: Adam 2.83 [2.61, 3.07] vs LBFGS+ext -0.39 [-0.82, 0.14]; lr chosen (KAN) [0.001, 0.01] | numbers |
| 12 | App. Q: [1,1] KAN avoids catastrophic forgetting; deeper KAN partly loses it (optional) | mean forgetting RMSE (lower = less forgetting): KAN [1,1] G=200: 1.7e-01; KAN [1,1] G=200 no base: 2.2e-01; KAN [1,1] G=200 scales frozen: 8.2e-05; KAN [1,5,5,1] G=200: 4.9e-02; KAN [1,5,5,1] G=10: 4.1e-01; MLP [1,64,64,1] tanh: 9.1e+00; MLP [1,200,1] gauss (local): 1.7e+01; MLP [1,64,64,1] gauss (local): 3.5e+00 | numbers |

Rows marked 'numbers' compare figures side by side; their interpretation is in NOTES.md.
