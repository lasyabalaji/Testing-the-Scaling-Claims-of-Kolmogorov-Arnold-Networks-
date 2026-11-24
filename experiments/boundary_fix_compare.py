"""
Before vs after the boundary fix (post-checkpoint), same functions, shapes, seeds, data, test set.

Before: grid updates move the first layer's grid to the training points' range, so test points
        just outside it are extrapolated (checkpoint runs).
After:  the first layer's grid always covers the whole input domain [-1, 1] ("_dom" runs).

For every KAN group that has both versions with all seeds, it reports, per G (geo-mean over
seeds): train RMSE, test RMSE (mean- and median-based), and the share of squared test error
in the edge band; plus slopes vs N over each version's own Phase 2 fit range (same rule).
Writes results/boundary_fix_comparison.{md,json}.  Run: python experiments/boundary_fix_compare.py
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import phase2_scaling as p2      # noqa: E402
from jobs import load_runs       # noqa: E402


def gmean(v):
    return float(np.exp(np.mean(np.log(v))))


def main():
    res = os.path.join(ROOT, "results")
    kan = [r for r in load_runs(os.path.join(res, "phase2_runs")) if r["kind"] == "kan"]
    out, L = {}, ["# Boundary fix: before vs after (KAN, LBFGS + grid extension, all seeds, nothing removed)", "",
                  "Before = grid follows training-data range (checkpoint). After = first-layer grid kept on [-1,1]. "
                  "Same data, test set, seeds. RMSE = sqrt(mean sq. error); median = sqrt(median sq. error). "
                  "Slopes vs N (RMSE units), each version's own Phase 2 fit range, 95% bootstrap CI over seeds.", ""]
    for f, shapes in p2.KAN_SHAPES.items():
        for shape in shapes:
            ver = {v: sorted([r for r in kan if r["function"] == f and r["shape"] == shape
                              and bool(r.get("grid_keeps_domain")) == v], key=lambda r: r["seed"]) for v in (False, True)}
            if not ver[True] or len(ver[True]) < len(ver[False]):
                continue
            entry = {}
            for v, rs in ver.items():
                by_seed = [r["stages"] for r in rs]
                Gs = p2.kan_regime(by_seed, shape, p2.N_TRAIN, p2.MIN_G.get(f, 0))
                sel = [[s for s in run if s["G"] in Gs] for run in by_seed]
                ok = len(Gs) >= 3
                per_G = {}
                for G in [s["G"] for s in by_seed[0]]:
                    st = [next(s for s in run if s["G"] == G) for run in by_seed]
                    per_G[G] = {k: gmean([s[k] for s in st]) for k in ("train_rmse", "test_rmse", "test_rmse_median")}
                    per_G[G]["edge_share"] = float(np.mean([s["edge_band_share_of_sq_error"] for s in st]))
                entry["after" if v else "before"] = {
                    "fit_G": Gs, "n_seeds": len(rs), "per_G": per_G,
                    "slope_test_mean": p2.bootstrap_slope(sel, "n_params", "test_rmse") if ok else None,
                    "slope_test_median": p2.bootstrap_slope(sel, "n_params", "test_rmse_median") if ok else None,
                    "slope_train": p2.bootstrap_slope(sel, "n_params", "train_rmse") if ok else None,
                    "best_test_G": min(per_G, key=lambda G: per_G[G]["test_rmse"]),
                    "best_test_rmse": min(p["test_rmse"] for p in per_G.values())}
            out[f"{f} {shape}"] = entry
            b, a = entry["before"], entry["after"]
            L += [f"## {f} {shape}", "",
                  "| | fit range G | slope test (mean) | slope test (median) | slope train | best test RMSE (at G) |",
                  "|---|---|---|---|---|---|"]
            for name, e in (("before", b), ("after", a)):
                L.append(f"| {name} | {e['fit_G']} | {p2._fmt(e['slope_test_mean'])} | {p2._fmt(e['slope_test_median'])} "
                         f"| {p2._fmt(e['slope_train'])} | {e['best_test_rmse']:.2e} (G={e['best_test_G']}) |")
            L += ["", "| G | N | train before / after | test mean before / after | test median before / after "
                  "| mean/median before / after | edge-band share of sq. error before / after |", "|---|---|---|---|---|---|---|"]
            for G in b["per_G"]:
                x, y = b["per_G"][G], a["per_G"][G]
                L.append(f"| {G} | {p2.kan_params(shape, G)} | {x['train_rmse']:.2e} / {y['train_rmse']:.2e} "
                         f"| {x['test_rmse']:.2e} / {y['test_rmse']:.2e} | {x['test_rmse_median']:.2e} / {y['test_rmse_median']:.2e} "
                         f"| {x['test_rmse'] / x['test_rmse_median']:.1f} / {y['test_rmse'] / y['test_rmse_median']:.1f} "
                         f"| {x['edge_share']:.0%} / {y['edge_share']:.0%} |")
            L.append("")
    with open(os.path.join(res, "boundary_fix_comparison.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(res, "boundary_fix_comparison.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
