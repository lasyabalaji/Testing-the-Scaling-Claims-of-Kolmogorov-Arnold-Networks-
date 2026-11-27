"""
Ground-truth check for the main difference from the paper: do OFFICIAL pykan KANs also get
stuck on exp(sin(pi x)+y^2) [2,1,1] and xy [2,2,1], or is it my implementation?

pykan is used here only as the reference implementation (the project plan allows this in experiment
scripts). Same data and test set as Phase 2 (functions.make_dataset), float64, LBFGS through
pykan's own model.fit() with its default grid-update schedule, grid extension with
model.refine(G) over G = 3, 5, 10, 20 (the start of the paper's schedule, where my stuck
seeds already show), 200 steps per grid, as in Phase 2.

pykan's seed controls ITS initialisation, which differs from mine (NOTES.md, Phase 1), so seed
numbers can't be matched one to one. What is compared is the FAILURE RATE, using the same rule
as failures_restarts.py (train RMSE > 10x the best seed's at the same G), applied within each
implementation, plus the same rate for my Phase 2 runs. 10 seeds per function for pykan.

Writes results/pykan_stuck_check.{json,md}.  Run: python experiments/pykan_stuck_check.py [--quick]
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

CASES = [("exp_sin", [2, 1, 1]), ("product", [2, 2, 1])]
CONFIG = {"full": {"seeds": list(range(10)), "grids": [3, 5, 10, 20], "steps": 200, "workers": 2},
          "quick": {"seeds": [0], "grids": [3, 5], "steps": 10, "workers": 2}}
FAIL_FACTOR = 10.0


def run_job(j):
    import torch
    torch.set_default_dtype(torch.float64)      # same precision as my KAN
    from functions import make_dataset
    from kan import KAN as PyKAN
    data = make_dataset(j["function"])
    ds = {"train_input": data["train_x"], "train_label": data["train_y"],
          "test_input": data["test_x"], "test_label": data["test_y"]}
    # grid_eps (only set by pykan_grid_check.py): 1.0 = uniform grid like mine; absent = pykan default 0.02
    extra = {"grid_eps": j["grid_eps"]} if "grid_eps" in j else {}
    m = PyKAN(width=j["shape"], grid=j["grids"][0], k=3, seed=j["seed"], auto_save=False, **extra)
    m.speed()                                   # symbolic branch off (the project plan)
    stages, t0 = [], time.perf_counter()
    for i, G in enumerate(j["grids"]):
        if i > 0:
            # refine() fits the new grid to stored activations, which speed() switched off:
            # turn storage back on and run one forward pass first.
            m.save_act = True
            with torch.no_grad():
                m(ds["train_input"])
            m = m.refine(G)                     # pykan's grid extension
            m.speed()
        m.fit(ds, opt="LBFGS", steps=j["steps"], log=j["steps"])
        with torch.no_grad():
            tr = float(((m(ds["train_input"]) - ds["train_label"]) ** 2).mean().sqrt())
            sq = ((m(ds["test_input"]) - ds["test_label"]) ** 2)[:, 0]
        stages.append({"G": G, "train_rmse": tr, "test_rmse": float(sq.mean().sqrt()),
                       "test_rmse_median": float(sq.median().sqrt()),
                       "seconds_cumulative": time.perf_counter() - t0})
    impl = "pykan 0.2.8 (official), defaults, model.speed(), fit() + refine()"
    if "grid_eps" in j:
        impl += f", grid_eps={j['grid_eps']}"
    return {**j, "implementation": impl,
            "n_train": 1000, "n_test": 1000, "domain": [-1, 1], "dtype": "float64",
            "metric": "RMSE = sqrt(mean sq. error); median = sqrt(median sq. error)", "stages": stages}


def job_id(j):
    return f"pykan_{j['function']}_s{j['seed']}"


def failure_rates(runs_by_seed, grids):
    """runs_by_seed: list of {G: train_rmse}. Same 10x-best rule, within one implementation."""
    out = {}
    for G in grids:
        tr = np.array([r[G] for r in runs_by_seed if G in r and np.isfinite(r[G])])
        if len(tr):
            out[G] = {"failed": int((tr > FAIL_FACTOR * tr.min()).sum()), "runs": len(tr),
                      "train_rmse_min": float(tr.min()), "train_rmse_max": float(tr.max())}
    return out


def main(mode="full"):
    from jobs import load_runs, run_jobs
    import phase2_scaling as p2
    cfg = CONFIG[mode]
    res = os.path.join(ROOT, "results", *(["quick"] if mode == "quick" else []))
    runs_dir = os.path.join(res, "pykan_check_runs")
    jobs = [{"function": f, "shape": s, "seed": seed, "grids": cfg["grids"], "steps": cfg["steps"]}
            for f, s in CASES for seed in cfg["seeds"]]
    run_jobs(jobs, runs_dir, "pykan_stuck_check", "run_job", job_id, cfg["workers"], fresh=(mode == "quick"))
    pk = load_runs(runs_dir)
    mine, grid_label = p2.pick_grid_version(load_runs(os.path.join(res, "phase2_runs")), p2.CONFIG[mode]["grid_keeps_domain"])
    summary = {"what": "Do official pykan KANs get stuck as often as mine? (same failure rule)",
               "settings": cfg, "my_runs": grid_label, "failure_rule": f"train RMSE > {FAIL_FACTOR}x best seed at same G",
               "results": {}}
    L = ["# Ground truth: official pykan vs my KAN, failure rate (same data, same rule, every run counted)", "",
         f"pykan: {cfg['seeds'][-1] + 1} seeds, G = {cfg['grids']}, {cfg['steps']} LBFGS steps per grid (fit() + refine()). "
         f"Mine: Phase 2 runs ({grid_label}), same G values. Failure = train RMSE > {FAIL_FACTOR:.0f}x the best seed "
         "of the SAME implementation at that G. Seeds can't be matched one to one (different initialisation).", "",
         "| function | shape | G | pykan failed / runs | my KAN failed / runs | pykan train RMSE best / worst "
         "| mine train RMSE best / worst | pykan test RMSE (geo-mean, all seeds) | mine test RMSE (geo-mean, all seeds) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for f, shape in CASES:
        p_runs = [r for r in pk if r["function"] == f]
        m_runs = [r for r in mine if r["kind"] == "kan" and r["function"] == f and r["shape"] == shape]
        p_tr = [{s["G"]: s["train_rmse"] for s in r["stages"]} for r in p_runs]
        m_tr = [{s["G"]: s["train_rmse"] for s in r["stages"]} for r in m_runs]
        pf, mf = failure_rates(p_tr, cfg["grids"]), failure_rates(m_tr, cfg["grids"])

        def gm(runs, G):
            v = [s["test_rmse"] for r in runs for s in r["stages"] if s["G"] == G]
            return float(np.exp(np.mean(np.log(v)))) if v else float("nan")
        summary["results"][f] = {"pykan": pf, "mine": mf,
                                 "pykan_per_seed": [{"seed": r["seed"], "stages": r["stages"]} for r in p_runs]}
        for G in cfg["grids"]:
            a, b = pf.get(G), mf.get(G)
            if not a:
                continue
            bs = f"{b['failed']} / {b['runs']}" if b else "n/a"
            bm = f"{b['train_rmse_min']:.1e} / {b['train_rmse_max']:.1e}" if b else "n/a"
            L.append(f"| {f} | {shape} | {G} | {a['failed']} / {a['runs']} | {bs} "
                     f"| {a['train_rmse_min']:.1e} / {a['train_rmse_max']:.1e} | {bm} "
                     f"| {gm(p_runs, G):.2e} | {gm(m_runs, G):.2e} |")
    with open(os.path.join(res, "pykan_stuck_check.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(res, "pykan_stuck_check.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    sys.exit(main("quick" if ap.parse_args().quick else "full"))
