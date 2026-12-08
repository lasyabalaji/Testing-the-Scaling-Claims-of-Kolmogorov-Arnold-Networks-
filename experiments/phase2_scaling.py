"""
Phase 2 - reproduce the scaling result (Sec 4, Figure 5, Appendix N) with MY KAN.

KANs: grid extension over G = 3, 5, 10, 20, 50, 100, 200, 500, 1000, 200 LBFGS steps per grid
      (1800 steps total), on the paper's toy functions and shapes.
MLPs: depth x width sweep, tanh, LBFGS for 600 steps (plus SiLU for one function; 600 not 1800,
      see CONFIG and NOTES.md).
Fixed for every run: domain [-1,1]^d, 1000 train / 1000 test points, same test set.

Every run is a "job" that writes its own JSON file to results/phase2_runs/, so a long run can
be stopped and resumed (finished jobs are skipped). Jobs run in 2 worker processes with 1
torch thread each (this laptop has 2 cores). The aggregation step then computes:
  - per-stage train/test RMSE (mean- and median-based) vs. grid size G and parameter count N
  - log-log slopes of test RMSE vs N (and vs G) over a STATED regime, with 95% bootstrap CIs
    over seeds
  - where the largest test errors sit (edge band of the domain or not)

Run:  python experiments/phase2_scaling.py [--quick] [--aggregate-only]
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from functions import make_dataset                                  # noqa: E402
from kan_scratch import KAN                                         # noqa: E402
from mlp import MLP                                                 # noqa: E402
from train import fit, fit_with_grid_extension, set_seeds  # noqa: E402

K = 3
N_TRAIN = 1000
EDGE = 0.9          # "edge band": test points with some |x_i| > 0.9

# function -> list of KAN shapes. Function 5's shape is given three ways in the paper;
# the project plan: run [4,2,1,1] and [4,4,2,1] and report both.
KAN_SHAPES = {
    "bessel": [[1, 1]],
    "exp_sin": [[2, 1, 1]],
    "product": [[2, 2, 1]],
    "four_var": [[4, 2, 1, 1], [4, 4, 2, 1]],
}
PAPER_BEHAVIOUR = {   # what the paper reports for each function (Figure 5 / Appendix L)
    "bessel": "Fig. 5: KAN close to the N^-4 line",
    "exp_sin": "Fig. 5: close to N^-4; Appendix L: ~G^-3 with mean RMSE, closer to G^-4 with median",
    "product": "Fig. 5: close to N^-4",
    "four_var": "Fig. 5: close to N^-4 for the 3-layer KAN",
}

# Smallest G at which the grid can resolve the function at all. J0(20x) has ~6 zeros on each
# side of 0, so a grid with fewer than ~20 cells can't follow it and the error sits on a plateau
# (no power law yet). Same cut-off as the Phase 1 spline test, where it was fixed before looking.
MIN_G = {"bessel": 20}

# A seed counts as "converged" if its TRAIN RMSE stays within this factor of the best seed's at
# every G in the fit range. Train error only, never test error. Rule added after seeing that
# some seeds get stuck in a poor solution (NOTES.md, Phase 2); all-seed slopes are still reported.
STUCK_FACTOR = 10.0

# Post-checkpoint boundary fix: grid updates keep the FIRST layer's grid on the whole input
# domain [-1, 1] instead of shrinking it to the training points' range. KAN runs made with the
# fix carry "grid_keeps_domain": true and a "_dom" suffix in their file name, so they never mix
# with the checkpoint runs (made without it), which stay on disk for comparison.
INPUT_DOMAIN = (-1.0, 1.0)
KAN_KINDS = ("kan", "adam_kan")


def pick_grid_version(runs, keeps_domain):
    """Keep ONE grid version per KAN group (kind, function, shape, lr). A group uses the wanted
    version once it has as many seeds as the other version (a complete rerun), otherwise the
    other version, so a partial rerun never mixes versions inside one group. MLP runs don't
    depend on the grid and are always kept. Returns (runs, label)."""
    def group(r):
        return (r["kind"], r["function"], str(r.get("shape")), r.get("lr"))
    groups = {}
    for r in runs:
        if r["kind"] in KAN_KINDS:
            groups.setdefault(group(r), {True: [], False: []})[bool(r.get("grid_keeps_domain"))].append(r)
    out = [r for r in runs if r["kind"] not in KAN_KINDS]
    new_g, old_g = [], []
    for g, v in sorted(groups.items(), key=lambda kv: str(kv[0])):
        use = keeps_domain if len(v[keeps_domain]) >= len(v[not keeps_domain]) else not keeps_domain
        out += v[use]
        (new_g if use else old_g).append(f"{g[1]} {g[2]}" + (f" lr={g[3]:g}" if g[3] else ""))
    if old_g and new_g:
        label = ("MIXED: first-layer grid kept on [-1,1] (boundary fix) for " + ", ".join(sorted(set(new_g)))
                 + "; checkpoint grid (before fix) for " + ", ".join(sorted(set(old_g))))
        print("  !! " + label, flush=True)
    elif new_g:
        label = "first-layer grid kept on [-1,1] (post-checkpoint boundary fix)"
    else:
        label = "grid follows training-data range (checkpoint version, before boundary fix)"
    return out, label

CONFIG = {
    "full": {
        "functions": ["bessel", "exp_sin", "product", "four_var"],
        "grids": [3, 5, 10, 20, 50, 100, 200, 500, 1000],
        "steps_per_grid": 200, "seeds": [0, 1, 2, 3, 4],
        # 600, not the paper's 1800: measured on exp_sin (seed 0), steps 600 -> 1800 improve
        # MLP test RMSE by only 0.8% (D3 W20) and 2.8% (D3 W100) at 3x the cost. See NOTES.md.
        "mlp_depths": [2, 3, 4], "mlp_widths": [5, 10, 20, 50, 100], "mlp_steps": 600,
        "mlp_silu_function": "exp_sin",
        "workers": 2, "plateau_patience": 20, "grid_keeps_domain": True,
    },
    # the project plan quick mode: functions 2 and 3, G capped at 100, 1 seed.
    "quick": {
        "functions": ["exp_sin", "product"],
        "grids": [3, 5, 10, 20, 50, 100],
        "steps_per_grid": 20, "seeds": [0],
        "mlp_depths": [2, 3], "mlp_widths": [5, 20, 100], "mlp_steps": 80,
        "mlp_silu_function": None,
        "workers": 2, "plateau_patience": 20, "grid_keeps_domain": True,
    },
}


def out_dirs(mode):
    sub = ["quick"] if mode == "quick" else []
    res, fig = os.path.join(ROOT, "results", *sub), os.path.join(ROOT, "figures", *sub)
    runs = os.path.join(res, "phase2_runs")
    for p in (res, fig, runs):
        os.makedirs(p, exist_ok=True)
    return res, fig, runs


def n_edges(shape):
    return sum(a * b for a, b in zip(shape[:-1], shape[1:]))


def kan_params(shape, G):
    """Trainable parameters of my KAN: E * (G + k + 2)   (coefficients + w_b + w_s per edge)."""
    return n_edges(shape) * (G + K + 2)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def make_jobs(cfg):
    jobs = []
    for f in cfg["functions"]:
        for shape in KAN_SHAPES[f]:
            for s in cfg["seeds"]:
                jobs.append({"kind": "kan", "function": f, "shape": shape, "seed": s,
                             "grids": cfg["grids"], "steps_per_grid": cfg["steps_per_grid"],
                             "grid_keeps_domain": cfg["grid_keeps_domain"]})
        acts = ["tanh"] + (["silu"] if f == cfg["mlp_silu_function"] else [])
        for act in acts:
            for depth in cfg["mlp_depths"]:
                for width in cfg["mlp_widths"]:
                    for s in cfg["seeds"]:
                        jobs.append({"kind": "mlp", "function": f, "depth": depth, "width": width,
                                     "activation": act, "seed": s, "steps": cfg["mlp_steps"]})
    for j in jobs:
        j["plateau_patience"] = cfg["plateau_patience"]
    return jobs


def job_id(j):
    if j["kind"] == "kan":
        return (f"kan_{j['function']}_{'-'.join(map(str, j['shape']))}_s{j['seed']}"
                + ("_dom" if j.get("grid_keeps_domain") else ""))
    return f"mlp_{j['function']}_{j['activation']}_D{j['depth']}_W{j['width']}_s{j['seed']}"


def edge_stats(model, data):
    """Do the largest test errors sit near the edge of the input domain?"""
    with torch.no_grad():
        sq = ((model(data["test_x"]) - data["test_y"]) ** 2)[:, 0]
    in_edge = data["test_x"].abs().max(dim=1).values > EDGE
    top = torch.argsort(sq, descending=True)[:10]
    return {"edge_band_share_of_points": float(in_edge.double().mean()),
            "edge_band_share_of_sq_error": float(sq[in_edge].sum() / sq.sum()),
            "top10_errors_in_edge_band": int(in_edge[top].sum())}


def run_job(j):
    """Runs in a worker process. Returns the result dict (also written to disk)."""
    torch.set_num_threads(1)
    data = make_dataset(j["function"], n_train=N_TRAIN, n_test=1000)
    set_seeds(j["seed"])
    t0 = time.perf_counter()
    out = {**j, "id": job_id(j), "n_train": N_TRAIN, "n_test": 1000, "domain": [-1, 1],
           "metric": "RMSE: *_rmse = sqrt(mean sq. err.), *_rmse_median = sqrt(median sq. err.)"}
    if j["kind"] == "kan":
        model = KAN(j["shape"], G=j["grids"][0], k=K)
        stages = []

        def on_stage_end(m, row):
            stages.append({"G": m.G, "n_params": m.n_params(), "steps_done": row["step"],
                           "seconds_cumulative": row["seconds"], "stopped": row.get("stopped"),
                           "diverged": bool(row.get("diverged")),
                           **{k: row[k] for k in ("train_rmse", "test_rmse", "test_rmse_median")},
                           **edge_stats(m, data)})

        h = fit_with_grid_extension(model, data, j["grids"], j["steps_per_grid"], on_stage_end=on_stage_end,
                                    plateau_patience=j["plateau_patience"], log_every=1,
                                    input_domain=INPUT_DOMAIN if j.get("grid_keeps_domain") else None)
        out["stages"] = stages
        out["param_formula"] = "E*(G+k+2)"
    else:
        model = MLP(data["d"], j["width"], j["depth"], activation=j["activation"])
        h = fit(model, data, j["steps"], plateau_patience=j["plateau_patience"], log_every=1)
    # Error vs training time (every 10th step), reused by Phase 3's matched wall-clock comparison.
    out["curve"] = [{k: r[k] for k in ("step", "seconds", "train_rmse", "test_rmse") if k in r}
                    | ({"G": r["G"]} if "G" in r else {})
                    for i, r in enumerate(h) if i % 10 == 9 or i == len(h) - 1]
    if j["kind"] == "mlp":
        out.update({"n_params": model.n_params(), "steps_done": h[-1]["step"], "seconds": h[-1]["seconds"],
                    "stopped": h[-1].get("stopped"), "diverged": bool(h[-1].get("diverged")),
                    **{k: h[-1][k] for k in ("train_rmse", "test_rmse", "test_rmse_median")},
                    **edge_stats(model, data)})
    out["wall_seconds_total"] = time.perf_counter() - t0
    out["timing_note"] = "1 torch thread per run, 2 runs in parallel on a 2-core laptop"
    return out


def _worker(args):
    j, path = args
    res = run_job(j)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, path)                       # atomic: a killed run never leaves half a file
    return res["id"], res["wall_seconds_total"]


def run_jobs(jobs, runs_dir, workers):
    todo = [(j, os.path.join(runs_dir, job_id(j) + ".json")) for j in jobs]
    todo = [t for t in todo if not os.path.exists(t[1])]
    # Longest first, so the two workers finish at about the same time.
    todo.sort(key=lambda t: 0 if t[0]["kind"] == "kan" else 1)
    print(f"  {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return
    t0 = time.perf_counter()
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, (jid, sec) in enumerate(pool.imap_unordered(_worker, todo), 1):
                print(f"  [{i}/{len(todo)}] {jid}  {sec:.0f}s  (elapsed {time.perf_counter() - t0:.0f}s)", flush=True)
    else:
        for i, t in enumerate(todo, 1):
            jid, sec = _worker(t)
            print(f"  [{i}/{len(todo)}] {jid}  {sec:.0f}s", flush=True)


# ---------------------------------------------------------------------------
# Aggregation: slopes with bootstrap CIs
# ---------------------------------------------------------------------------

def loglog_slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def bootstrap_slope(per_seed, xkey, ykey, n_boot=2000, rng_seed=0):
    """
    per_seed: list (one per seed) of lists of points {xkey, ykey}.
    Point estimate: slope of the log-log least-squares fit to the seed-averaged curve
    (geometric mean of RMSE over seeds at each x).
    95% CI: resample SEEDS with replacement, refit, take the 2.5% / 97.5% percentiles.
    """
    xs = sorted({p[xkey] for run in per_seed for p in run})
    # Only x values present in every seed (a diverged run may stop early).
    xs = [x for x in xs if all(any(p[xkey] == x for p in run) for run in per_seed)]
    if len(xs) < 2:
        return None
    Y = np.array([[next(p[ykey] for p in run if p[xkey] == x) for x in xs] for run in per_seed])
    logY = np.log(Y)

    def slope_of(rows):
        return loglog_slope(xs, np.exp(logY[rows].mean(axis=0)))

    est = slope_of(np.arange(len(per_seed)))
    rng = np.random.default_rng(rng_seed)
    boots = [slope_of(rng.integers(0, len(per_seed), len(per_seed))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"slope": est, "ci95": [float(lo), float(hi)], "n_seeds": len(per_seed), "x_values": xs}


def kan_regime(stages_by_seed, shape, max_params, min_G=0):
    """
    The STATED fit regime (instructor feedback item 1), decided by rule, not by eye:
      (0) the grid resolves the function: G >= min_G (only bessel has a cut-off, see MIN_G),
      (1) below the interpolation threshold: N = E*(G+k+2) <= max_params (1000 = n_train for
          the main fit, 250 for a stricter sensitivity check), and
      (2) training still converging: the seed-averaged TRAIN RMSE at this G is lower than at
          the previous G (once it stops falling, the optimizer, not the approximation, limits
          the error), and no seed diverged.
    Returns the list of G values in the regime (contiguous from the smallest allowed G).
    """
    Gs = [s["G"] for s in stages_by_seed[0] if s["G"] >= min_G]
    ok, prev = [], None
    for G in Gs:
        rows = [next((s for s in run if s["G"] == G), None) for run in stages_by_seed]
        if any(r is None or r["diverged"] or not np.isfinite(r["train_rmse"]) for r in rows):
            break
        if kan_params(shape, G) > max_params:
            break
        tr = float(np.exp(np.mean(np.log([r["train_rmse"] for r in rows]))))
        if prev is not None and tr >= prev:
            break
        ok.append(G)
        prev = tr
    return ok


def converged_seeds(stages_by_seed, Gs):
    """
    Indices of the seeds that did NOT get stuck: at every G in Gs, the seed's train RMSE is
    within STUCK_FACTOR of the best seed's train RMSE at that G. The best seed shows what this
    shape and grid can reach, so a seed far above it is limited by the optimizer, not by the
    spline approximation the theorem is about.
    """
    def train_at(run, G):
        return next(s["train_rmse"] for s in run if s["G"] == G)
    keep = []
    for i, run in enumerate(stages_by_seed):
        if all(train_at(run, G) <= STUCK_FACTOR * min(train_at(r, G) for r in stages_by_seed) for G in Gs):
            keep.append(i)
    return keep


def mlp_frontier(mlp_runs):
    """For each MLP config: geo-mean test RMSE over seeds. Frontier = configs that no config
    with fewer (or equal) parameters beats. Slope is fitted on the frontier."""
    by_cfg = {}
    for r in mlp_runs:
        by_cfg.setdefault((r["depth"], r["width"]), []).append(r)
    cfgs = []
    for (d, w), rs in by_cfg.items():
        cfgs.append({"depth": d, "width": w, "n_params": rs[0]["n_params"],
                     "test_rmse": float(np.exp(np.mean(np.log([x["test_rmse"] for x in rs])))),
                     "train_rmse": float(np.exp(np.mean(np.log([x["train_rmse"] for x in rs])))),
                     "runs": rs})
    cfgs.sort(key=lambda c: c["n_params"])
    front, best = [], np.inf
    for c in cfgs:
        if c["test_rmse"] < best:
            front.append(c)
            best = c["test_rmse"]
    return cfgs, front


def mlp_slope(front, n_boot=2000):
    """Slope of the MLP frontier vs N; CI by resampling seeds within each frontier config."""
    if len(front) < 2:
        return None
    xs = [c["n_params"] for c in front]
    est = loglog_slope(xs, [c["test_rmse"] for c in front])
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(n_boot):
        ys = []
        for c in front:
            v = np.array([r["test_rmse"] for r in c["runs"]])
            ys.append(np.exp(np.mean(np.log(v[rng.integers(0, len(v), len(v))]))))
        boots.append(loglog_slope(xs, ys))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"slope": est, "ci95": [float(lo), float(hi)], "x_values": xs,
            "configs": [f"D{c['depth']}W{c['width']}" for c in front]}


def aggregate(mode, cfg):
    res_dir, fig_dir, runs_dir = out_dirs(mode)
    runs = []
    for fn in sorted(os.listdir(runs_dir)):
        if fn.endswith(".json"):
            with open(os.path.join(runs_dir, fn), encoding="utf-8") as f:
                runs.append(json.load(f))
    runs, grid_version = pick_grid_version(runs, cfg.get("grid_keeps_domain", False))
    kan_runs = [r for r in runs if r["kind"] == "kan"]
    mlp_runs = [r for r in runs if r["kind"] == "mlp"]

    stage_rows = [{"function": r["function"], "shape": str(r["shape"]), "seed": r["seed"], **s}
                  for r in kan_runs for s in r["stages"]]
    mlp_rows = [{k: r[k] for k in ("function", "activation", "depth", "width", "seed", "n_params",
                                   "steps_done", "stopped", "seconds", "train_rmse", "test_rmse",
                                   "test_rmse_median", "edge_band_share_of_sq_error")} for r in mlp_runs]
    write_csv(stage_rows, os.path.join(res_dir, "phase2_kan_stages.csv"))
    write_csv(mlp_rows, os.path.join(res_dir, "phase2_mlp_runs.csv"))

    table, slopes = [], {}
    for f in cfg["functions"]:
        for shape in KAN_SHAPES[f]:
            rs = sorted([r for r in kan_runs if r["function"] == f and r["shape"] == shape], key=lambda r: r["seed"])
            if not rs:
                continue
            by_seed = [r["stages"] for r in rs]
            entry = {"function": f, "shape": str(shape), "n_seeds": len(rs), "edges": n_edges(shape),
                     "param_formula": f"N = {n_edges(shape)}*(G+5)"}
            min_G = MIN_G.get(f, 0)
            # "converged": same rules, but only the seeds that didn't get stuck (train-error
            # criterion, see converged_seeds). Seeds are picked over the main regime's G values.
            main_Gs = kan_regime(by_seed, shape, N_TRAIN, min_G)
            keep = converged_seeds(by_seed, main_Gs) if main_Gs else list(range(len(by_seed)))
            entry["converged_seed_ids"] = [rs[i]["seed"] for i in keep]
            for label, cap, runs_used in (("main", N_TRAIN, by_seed), ("strict", N_TRAIN // 4, by_seed),
                                          ("converged", N_TRAIN, [by_seed[i] for i in keep])):
                Gs = kan_regime(runs_used, shape, cap, min_G)
                sel = [[p for p in run if p["G"] in Gs] for run in runs_used]
                if len(Gs) < 3:
                    entry[label] = {"regime_G": Gs, "note": "fewer than 3 grid sizes in regime; no slope"}
                    continue
                entry[label] = {
                    "regime_G": Gs, "regime_N": [kan_params(shape, G) for G in Gs], "n_seeds": len(runs_used),
                    "rule": f"G >= {min_G}, N <= {cap}, seed-mean train RMSE still falling, no divergence",
                    "slope_vs_N_mean_rmse": bootstrap_slope(sel, "n_params", "test_rmse"),
                    "slope_vs_N_median_rmse": bootstrap_slope(sel, "n_params", "test_rmse_median"),
                    "slope_vs_G_mean_rmse": bootstrap_slope(sel, "G", "test_rmse"),
                    "slope_vs_G_median_rmse": bootstrap_slope(sel, "G", "test_rmse_median"),
                    "slope_vs_N_train_rmse": bootstrap_slope(sel, "n_params", "train_rmse"),
                }
            # Where is the test error smallest? (overfitting / interpolation threshold)
            Gs_all = [s["G"] for s in by_seed[0]]
            gm = {G: float(np.exp(np.mean(np.log([next(s["test_rmse"] for s in run if s["G"] == G)
                                                    for run in by_seed if any(s["G"] == G for s in run)]))))
                  for G in Gs_all}
            entry["best_test_G"] = min(gm, key=gm.get)
            entry["test_rmse_by_G_geomean"] = gm
            entry["interpolation_threshold_G"] = N_TRAIN / n_edges(shape) - (K + 2)
            table.append(entry)
            slopes[f"{f} {shape}"] = entry
        for act in ("tanh", "silu"):
            m = [r for r in mlp_runs if r["function"] == f and r["activation"] == act]
            if m:
                cfgs, front = mlp_frontier(m)
                slopes[f"{f} MLP-{act}"] = {"frontier": [{k: c[k] for k in ("depth", "width", "n_params", "test_rmse", "train_rmse")} for c in front],
                                           "all_configs": [{k: c[k] for k in ("depth", "width", "n_params", "test_rmse", "train_rmse")} for c in cfgs],
                                           "slope_frontier_vs_N": mlp_slope(front),
                                           "regime": "all MLP configs swept; slope on the lower envelope (best test RMSE at <= N params)"}

    meta = {"what": "Phase 2 scaling: slopes of test RMSE (RMSE, not MSE; an MSE slope is twice as steep)",
            "settings": {k: v for k, v in cfg.items()}, "n_train": N_TRAIN, "n_test": 1000,
            "domain": "[-1,1]^d, random U[-1,1] inputs; one fixed test set per function",
            "x_axes": "N = parameter count (paper's Fig. 5 axis) and G = grid size, both reported",
            "reference_slope": "-4 = theoretical UPPER-BOUND rate (Theorem 2.1, k=3), not a prediction",
            "kan_param_formula": "N = E*(G+k+2), E = number of edges", "seeds_note": "95% CI = bootstrap over seeds",
            "grid_version": grid_version}
    with open(os.path.join(res_dir, "phase2_slopes.json"), "w", encoding="utf-8") as fh:
        json.dump({**meta, "results": slopes}, fh, indent=1)
    write_table_md(table, slopes, os.path.join(res_dir, "phase2_table.md"), grid_version)
    make_plots(kan_runs, mlp_runs, slopes, fig_dir, cfg)
    return slopes


def write_csv(rows, path):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _fmt(s):
    if not s:
        return "n/a"
    if s.get("n_seeds") == 1:
        return f"{s['slope']:.2f} (1 seed, no CI)"
    return f"{s['slope']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]"


def write_table_md(table, slopes, path, grid_version=""):
    lines = ["# Phase 2 - scaling slopes (test RMSE vs parameter count N; 95% bootstrap CI over seeds)", "",
             f"KAN runs used: {grid_version}.", "",
             "Main table = ALL seeds, no run removed. Failure rates and restart costs: failures_restarts.md.", "",
             "All slopes are in RMSE units (an MSE slope would be twice as steep). -4 is the theoretical",
             "upper-bound rate from Theorem 2.1 (k=3), a reference, not a prediction.", "",
             "| function | KAN shape | fit range (G) | KAN slope vs N (mean RMSE) | KAN slope vs N (median RMSE) "
             "| KAN slope vs G (mean) | reference | paper's reported behaviour | MLP frontier slope (tanh) | best test G | interp. threshold G |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in table:
        m = e.get("main", {})
        mlp = slopes.get(f"{e['function']} MLP-tanh", {}).get("slope_frontier_vs_N")
        lines.append(f"| {e['function']} | {e['shape']} | {m.get('regime_G')} | {_fmt(m.get('slope_vs_N_mean_rmse'))} "
                     f"| {_fmt(m.get('slope_vs_N_median_rmse'))} | {_fmt(m.get('slope_vs_G_mean_rmse'))} | -4 "
                     f"| {PAPER_BEHAVIOUR[e['function']]} | {_fmt(mlp)} | {e['best_test_G']} | {e['interpolation_threshold_G']:.0f} |")
    lines += ["", "Stricter regime (N <= 250) as a sensitivity check:", "",
              "| function | KAN shape | fit range (G) | slope vs N (mean) | slope vs N (median) |", "|---|---|---|---|---|"]
    for e in table:
        s = e.get("strict", {})
        lines.append(f"| {e['function']} | {e['shape']} | {s.get('regime_G')} | {_fmt(s.get('slope_vs_N_mean_rmse'))} "
                     f"| {_fmt(s.get('slope_vs_N_median_rmse'))} |")
    lines += ["", f"DIAGNOSTIC ONLY, not a result: slopes conditional on the seeds that did not get stuck (train RMSE "
              f"within {STUCK_FACTOR:.0f}x of the best seed at every G of the main fit range; chosen on TRAIN error). "
              "The removed seeds are part of the result (see failures_restarts.md); this table only shows "
              "what the rate looks like when optimization succeeds. Never compare it against MLPs.", "",
              "| function | KAN shape | seeds kept | fit range (G) | slope vs N (mean RMSE) | slope vs N (median RMSE) "
              "| slope vs N (train RMSE) |", "|---|---|---|---|---|---|---|"]
    for e in table:
        c = e.get("converged", {})
        lines.append(f"| {e['function']} | {e['shape']} | {e['converged_seed_ids']} ({len(e['converged_seed_ids'])}/{e['n_seeds']}) "
                     f"| {c.get('regime_G')} | {_fmt(c.get('slope_vs_N_mean_rmse'))} | {_fmt(c.get('slope_vs_N_median_rmse'))} "
                     f"| {_fmt(c.get('slope_vs_N_train_rmse'))} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_plots(kan_runs, mlp_runs, slopes, fig_dir, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    funcs = cfg["functions"]
    titles = {"bessel": "J0(20x)", "exp_sin": "exp(sin(pi x)+y^2)", "product": "xy",
              "four_var": "exp(0.5(sin(pi(x1^2+x2^2))+sin(pi(x3^2+x4^2))))"}
    # Grid layout (2 columns) so each panel stays readable at page width in the report.
    ncol = min(2, len(funcs))
    nrow = int(np.ceil(len(funcs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.8 * nrow), squeeze=False)
    for ax in axes.flat[len(funcs):]:
        ax.set_visible(False)        # hide unused panels (odd number of functions)
    for ax, f in zip(axes.flat, funcs):
        for shape, col in zip(KAN_SHAPES[f], ("C0", "C2")):
            rs = [r for r in kan_runs if r["function"] == f and r["shape"] == shape]
            if not rs:
                continue
            Gs = [s["G"] for s in rs[0]["stages"]]
            for key, sty, lab in (("test_rmse", "o-", "test"), ("train_rmse", ".:", "train")):
                ys = [np.exp(np.mean(np.log([next(s[key] for s in r["stages"] if s["G"] == G) for r in rs
                                             if any(s["G"] == G for s in r["stages"])]))) for G in Gs]
                ax.loglog([kan_params(shape, G) for G in Gs], ys, sty, color=col, ms=4,
                          label=f"KAN {shape} {lab}")
            e = slopes.get(f"{f} {shape}", {}).get("main", {})
            if e.get("regime_N"):
                ax.axvspan(min(e["regime_N"]), max(e["regime_N"]), color=col, alpha=0.07)
        m = slopes.get(f"{f} MLP-tanh")
        if m:
            cs = m["all_configs"]
            ax.loglog([c["n_params"] for c in cs], [c["test_rmse"] for c in cs], "x", color="C3", ms=4, alpha=0.6,
                      label="MLP (tanh) test, all configs")
            fr = m["frontier"]
            ax.loglog([c["n_params"] for c in fr], [c["test_rmse"] for c in fr], "-", color="C3", lw=1)
        # Reference line anchored at the first KAN test point.
        rs = [r for r in kan_runs if r["function"] == f]
        if rs:
            N0 = kan_params(rs[0]["shape"], rs[0]["stages"][0]["G"])
            y0 = rs[0]["stages"][0]["test_rmse"]
            Nr = np.array([N0, N0 * 30])
            ax.loglog(Nr, y0 * (Nr / N0) ** -4, "k--", lw=1, label="N^-4: theoretical upper-bound rate")
        ax.axvline(N_TRAIN, color="gray", ls=":", lw=1)
        ax.set_xlabel("number of parameters N", fontsize=12)
        ax.set_ylabel("RMSE (sqrt of mean sq. error)", fontsize=12)
        ax.set_title(titles[f], fontsize=12)
        ax.tick_params(labelsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, which="both", alpha=0.25)
    fig.suptitle("Phase 2: test RMSE vs parameter count (geo-mean over seeds; shaded = slope-fit regime; "
                 "dotted vertical = N = n_train)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "phase2_scaling.png"), dpi=140)
    fig.savefig(os.path.join(fig_dir, "phase2_scaling.svg"))  # vector copy: stays sharp in the report PDF
    plt.close(fig)

    # Mean- vs median-based RMSE vs G, and the share of squared error in the edge band.
    fig, axes = plt.subplots(2, len(funcs), figsize=(4.6 * len(funcs), 7.5), squeeze=False)
    for j, f in enumerate(funcs):
        for shape, col in zip(KAN_SHAPES[f], ("C0", "C2")):
            rs = [r for r in kan_runs if r["function"] == f and r["shape"] == shape]
            if not rs:
                continue
            Gs = [s["G"] for s in rs[0]["stages"]]

            def gm(key):
                return [np.exp(np.mean(np.log([next(s[key] for s in r["stages"] if s["G"] == G) for r in rs
                                               if any(s["G"] == G for s in r["stages"])]))) for G in Gs]
            axes[0, j].loglog(Gs, gm("test_rmse"), "o-", color=col, ms=4, label=f"{shape} mean-based")
            axes[0, j].loglog(Gs, gm("test_rmse_median"), "s--", color=col, ms=4, label=f"{shape} median-based")
            share = [np.mean([next(s["edge_band_share_of_sq_error"] for s in r["stages"] if s["G"] == G) for r in rs
                              if any(s["G"] == G for s in r["stages"])]) for G in Gs]
            axes[1, j].semilogx(Gs, share, "o-", color=col, ms=4, label=f"{shape}")
            axes[1, j].axhline(rs[0]["stages"][0]["edge_band_share_of_points"], color=col, ls=":", lw=1,
                               label="share of test points in band")
        Gr = np.array([5.0, 50.0])
        axes[0, j].loglog(Gr, 1e-2 * (Gr / 5) ** -4, "k--", lw=1, label="G^-4 reference")
        axes[0, j].loglog(Gr, 1e-2 * (Gr / 5) ** -3, "k:", lw=1, label="G^-3 reference")
        axes[0, j].set_xlabel("grid size G")
        axes[0, j].set_ylabel("test RMSE")
        axes[0, j].set_title(titles[f], fontsize=9)
        axes[0, j].legend(fontsize=6)
        axes[0, j].grid(True, which="both", alpha=0.25)
        axes[1, j].set_xlabel("grid size G")
        axes[1, j].set_ylabel(f"share of test sq. error with max|x_i| > {EDGE}")
        axes[1, j].set_ylim(0, 1.02)
        axes[1, j].legend(fontsize=6)
        axes[1, j].grid(True, alpha=0.25)
    fig.suptitle("Phase 2: mean- vs median-based test RMSE (top) and where the error sits (bottom)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "phase2_mean_median_edges.png"), dpi=140)
    plt.close(fig)


def main(mode="full", aggregate_only=False, functions=None, kan_only=False):
    cfg = CONFIG[mode]
    _, _, runs_dir = out_dirs(mode)
    if not aggregate_only:
        if mode == "quick":   # quick mode always re-runs; only full mode resumes from saved jobs
            import shutil
            shutil.rmtree(runs_dir, ignore_errors=True)
            os.makedirs(runs_dir)
        jobs = [j for j in make_jobs(cfg) if (functions is None or j["function"] in functions)
                and (not kan_only or j["kind"] == "kan")]
        run_jobs(jobs, runs_dir, cfg["workers"])
    slopes = aggregate(mode, cfg)
    for k, v in slopes.items():
        if "main" in v:
            m = v["main"]
            print(f"  {k:28s} regime G={m.get('regime_G')}  slope vs N (mean RMSE) {_fmt(m.get('slope_vs_N_mean_rmse'))}"
                  f"  (median) {_fmt(m.get('slope_vs_N_median_rmse'))}")
        elif "slope_frontier_vs_N" in v:
            print(f"  {k:28s} frontier slope {_fmt(v['slope_frontier_vs_N'])}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--functions", nargs="+", default=None, help="run only these functions' jobs")
    ap.add_argument("--kan-only", action="store_true", help="run only the KAN jobs")
    a = ap.parse_args()
    sys.exit(main("quick" if a.quick else "full", a.aggregate_only, a.functions, a.kan_only))
