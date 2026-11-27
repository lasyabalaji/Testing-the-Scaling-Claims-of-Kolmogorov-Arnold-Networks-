"""
Follow-up to pykan_stuck_check.py: WHY does official pykan get stuck less often than my KAN on
xy [2,2,1] (3/10 vs 4/5 at G=20)?

Reading pykan's code (NOTES.md, "pykan consulted (post-checkpoint)", 2026-11-26) showed that the
biggest design difference is grid placement: pykan's grid update is 98% percentile-based
(grid_eps = 0.02: more knots where the activations are dense), while mine is uniform over the
activation range, as the paper's Sec 2.5 describes. This script changes ONLY that one setting:
official pykan with grid_eps = 1.0 (uniform grid, like mine), everything else identical to
pykan_stuck_check.py (same data, test set, seeds 0-9, G = 3, 5, 10, 20, 200 LBFGS steps per grid).

Reading the result:
  - uniform pykan fails about as often as mine  -> grid placement explains the product gap
  - uniform pykan still fails about as often as default pykan -> it doesn't; the remaining
    differences (initialisation scale, LBFGS restart after grid updates) are the candidates.
Same failure rule as everywhere: train RMSE > 10x the best seed of the same model at that G.
No run is dropped.

Writes results/pykan_grid_check.{json,md}. Run: python experiments/pykan_grid_check.py [--quick]
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import pykan_stuck_check as psc  # noqa: E402  (reuses its run_job and failure rule)

CASE = ("product", [2, 2, 1])
GRID_EPS = 1.0


def job_id(j):
    return f"pykan_uniform_{j['function']}_s{j['seed']}"


def main(mode="full"):
    import numpy as np
    from jobs import load_runs, run_jobs
    import phase2_scaling as p2
    cfg = psc.CONFIG[mode]
    res = os.path.join(ROOT, "results", *(["quick"] if mode == "quick" else []))
    f, shape = CASE
    jobs = [{"function": f, "shape": shape, "seed": s, "grids": cfg["grids"], "steps": cfg["steps"],
             "grid_eps": GRID_EPS} for s in cfg["seeds"]]
    runs_dir = os.path.join(res, "pykan_grid_check_runs")
    run_jobs(jobs, runs_dir, "pykan_stuck_check", "run_job", job_id, cfg["workers"], fresh=(mode == "quick"))

    uni = load_runs(runs_dir)
    dflt = [r for r in load_runs(os.path.join(res, "pykan_check_runs")) if r["function"] == f]
    mine_all, grid_label = p2.pick_grid_version(load_runs(os.path.join(res, "phase2_runs")),
                                                p2.CONFIG[mode]["grid_keeps_domain"])
    mine = [r for r in mine_all if r["kind"] == "kan" and r["function"] == f and r["shape"] == shape]

    def rates(runs):
        return psc.failure_rates([{s["G"]: s["train_rmse"] for s in r["stages"]} for r in runs], cfg["grids"])

    def gm(runs, G):
        v = [s["test_rmse"] for r in runs for s in r["stages"] if s["G"] == G]
        return float(np.exp(np.mean(np.log(v)))) if v else float("nan")

    models = [("pykan, default grid (grid_eps=0.02)", dflt), (f"pykan, uniform grid (grid_eps={GRID_EPS})", uni),
              ("my KAN (uniform grid)", mine)]
    R = {name: rates(runs) for name, runs in models}
    L = ["# Does grid placement explain why pykan gets stuck less often on xy [2,2,1]?", "",
         f"Only change vs pykan_stuck_check: grid_eps = {GRID_EPS} (uniform grid, like mine). Same data, same test set "
         f"(domain [-1,1]^2, 1000 train / 1000 test), seeds {cfg['seeds'][0]}-{cfg['seeds'][-1]} for pykan, "
         f"G = {cfg['grids']}, {cfg['steps']} LBFGS steps per grid. Mine: Phase 2 runs ({grid_label}). "
         f"Failure = train RMSE > {psc.FAIL_FACTOR:.0f}x the best seed of the SAME model at that G; every run counted. "
         "Metric: RMSE = sqrt(mean sq. error); x-axis: grid size G.", "",
         "| G | model | failed / runs | train RMSE best / worst | test RMSE (geo-mean, all seeds) |",
         "|---|---|---|---|---|"]
    for G in cfg["grids"]:
        for name, runs in models:
            a = R[name].get(G)
            if a:
                L.append(f"| {G} | {name} | {a['failed']} / {a['runs']} | {a['train_rmse_min']:.1e} / "
                         f"{a['train_rmse_max']:.1e} | {gm(runs, G):.2e} |")
    summary = {"what": "pykan with a uniform grid vs default pykan vs mine, product [2,2,1]",
               "settings": {**cfg, "grid_eps": GRID_EPS}, "my_runs": grid_label,
               "failure_rule": f"train RMSE > {psc.FAIL_FACTOR}x best seed at same G",
               "results": R, "uniform_per_seed": [{"seed": r["seed"], "stages": r["stages"]} for r in uni]}
    with open(os.path.join(res, "pykan_grid_check.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(res, "pykan_grid_check.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    sys.exit(main("quick" if ap.parse_args().quick else "full"))
