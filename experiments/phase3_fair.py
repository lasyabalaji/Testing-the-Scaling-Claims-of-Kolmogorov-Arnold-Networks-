"""
Phase 3 - a fair comparison, plus ONE stress condition (instructor-approved scope).

Kept strictly separate (instructor feedback item 2):

  (P) The PAPER's comparison: same depth/width (Appendix D, Table 6). Reported only as the
      paper's numbers, labelled as such - not re-run and never put on the same axes as (M).

  (M) MY matched comparison, functions exp(sin(pi x)+y^2) and xy:
      M1  matched parameter count: for every KAN grid size G from Phase 2 (N = E(G+5)), an
          MLP (depth 3, tanh) whose width gives the closest parameter count, trained like the
          Phase 2 MLPs (LBFGS, 600 steps), 5 seeds.
      M2  matched wall-clock: test RMSE as a function of training time, read off the
          error-vs-time curves saved by every Phase 2 run (no extra training).
      M3  matched N AND matched time: the M1 MLP's test RMSE at the moment its training time
          equals the KAN's cumulative training time to reach that G.

  (S) Stress condition: Adam + fixed grid (Appendix B: "Adam ... and do not use grid
      extension"). Each G trained from scratch at that G, 10000 full-batch steps (Appendix D
      used 10000 steps per grid size), 5 seeds. MLP baseline under the same optimizer.
      Bounded learning-rate check (checkpoint plan): Adam lr in {1e-4, 1e-3, 1e-2}; for each
      model size the lr with the lowest seed-averaged TRAIN RMSE is used, for KANs and MLPs
      alike, so a flat Adam slope can't be blamed on one bad lr. Nothing else is swept.
      Do the KAN slopes stay near the LBFGS + grid-extension slopes, or flatten?

No run is removed from any KAN-vs-MLP comparison here. Failure rates and the cost of
restarts are reported by failures_restarts.py (called at the end of aggregate()).

Needs Phase 2's results (results/phase2_runs/ or results/quick/phase2_runs/).
Run:  python experiments/phase3_fair.py [--quick] [--aggregate-only]
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import phase2_scaling as p2                                   # noqa: E402  (slope helpers)
from functions import make_dataset                            # noqa: E402
from jobs import load_runs, run_jobs                          # noqa: E402
from kan_scratch import KAN                                   # noqa: E402
from mlp import MLP                                           # noqa: E402
from train import fit, set_seeds                              # noqa: E402

PAIRS = [("exp_sin", [2, 1, 1]), ("product", [2, 2, 1])]
MLP_DEPTH = 3

CONFIG = {
    "full": {"seeds": [0, 1, 2, 3, 4], "matched_steps": 600,
             "adam_grids": [3, 5, 10, 20, 50, 100], "adam_steps": 10000, "adam_lrs": [1e-4, 1e-3, 1e-2],
             "adam_mlp_widths": [5, 10, 20, 50, 100], "workers": 2,
             "time_points": [1, 3, 10, 30, 100, 300, 1000]},
    "quick": {"seeds": [0], "matched_steps": 60,
              "adam_grids": [5, 20, 50], "adam_steps": 200, "adam_lrs": [1e-4, 1e-3, 1e-2],
              "adam_mlp_widths": [5, 20, 100], "workers": 2,
              "time_points": [1, 3, 10, 30, 100]},
}

# The paper's same-depth/width comparison (Appendix D, Table 6: exp(sin(pi x)+y^2), LBFGS,
# lr = 1, "test loss" column). Quoted, not reproduced. Two typos in the table are noted in
# NOTES.md: the caption writes exp(sin(pi x + y^2)) and the last row is labelled "MLP D=4, W=100"
# although it sits in the KAN block.
PAPER_TABLE6_LR1_TEST = {
    "MLP D=2 W=10": 1.0e-1, "MLP D=2 W=100": 3.3e-2, "MLP D=3 W=10": 3.6e-3, "MLP D=3 W=100": 2.5e-3,
    "MLP D=4 W=10": 5.2e-3, "MLP D=4 W=100": 1.7e-3,
    "KAN D=2 W=10": 2.7e-4, "KAN D=2 W=100": 2.2e-4, "KAN D=3 W=10": 3.6e-4, "KAN D=3 W=100": 9.1e-4,
    "KAN D=4 W=10": 2.4e-3, "KAN D=4 W=100 (row labelled 'MLP' in the paper)": 8.5e-4,
}


def dirs(mode):
    sub = ["quick"] if mode == "quick" else []
    res, fig = os.path.join(ROOT, "results", *sub), os.path.join(ROOT, "figures", *sub)
    os.makedirs(fig, exist_ok=True)
    return res, fig, os.path.join(res, "phase3_runs"), os.path.join(res, "phase2_runs")


def closest_width(d_in, depth, target):
    """MLP hidden width whose parameter count is closest to target."""
    best = None
    for w in range(1, 400):
        n = MLP(d_in, w, depth).n_params()
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (w, n)
        if n > 2 * target + 50:
            break
    return best


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def make_jobs(cfg, kan_grids):
    jobs = []
    for f, shape in PAIRS:
        d = shape[0]
        for G in kan_grids:
            N = p2.kan_params(shape, G)
            w, n = closest_width(d, MLP_DEPTH, N)
            for s in cfg["seeds"]:
                jobs.append({"kind": "matched_mlp", "function": f, "kan_shape": shape, "G": G,
                             "kan_params": N, "width": w, "depth": MLP_DEPTH, "mlp_params": n,
                             "seed": s, "steps": cfg["matched_steps"]})
        for lr in cfg["adam_lrs"]:
            for G in cfg["adam_grids"]:
                for s in cfg["seeds"]:
                    jobs.append({"kind": "adam_kan", "function": f, "shape": shape, "G": G, "seed": s,
                                 "steps": cfg["adam_steps"], "lr": lr,
                                 "grid_keeps_domain": p2.CONFIG["full"]["grid_keeps_domain"]})
            for w in cfg["adam_mlp_widths"]:
                for s in cfg["seeds"]:
                    jobs.append({"kind": "adam_mlp", "function": f, "width": w, "depth": MLP_DEPTH, "seed": s,
                                 "steps": cfg["adam_steps"], "lr": lr})
    return jobs


def job_id(j):
    # lr = 1e-3 keeps the checkpoint's file names, so those finished runs are reused.
    lr = "" if j.get("lr") in (None, 1e-3) else f"_lr{j['lr']:g}"
    if j["kind"] == "matched_mlp":
        return f"matched_{j['function']}_G{j['G']}_W{j['width']}_s{j['seed']}"
    if j["kind"] == "adam_kan":
        return f"adamkan_{j['function']}_G{j['G']}_s{j['seed']}{lr}" + ("_dom" if j.get("grid_keeps_domain") else "")
    return f"adammlp_{j['function']}_W{j['width']}_s{j['seed']}{lr}"


def run_job(j):
    data = make_dataset(j["function"])
    set_seeds(j["seed"])
    out = {**j, "n_train": 1000, "n_test": 1000, "domain": [-1, 1],
           "metric": "RMSE: *_rmse = sqrt(mean sq. err.), *_rmse_median = sqrt(median sq. err.)"}
    if j["kind"] == "matched_mlp":
        m = MLP(data["d"], j["width"], j["depth"])
        h = fit(m, data, j["steps"], opt="lbfgs", log_every=1)
        out["optimizer"] = "LBFGS lr=1 (same as Phase 2)"
    elif j["kind"] == "adam_kan":
        m = KAN(j["shape"], G=j["G"], k=3)
        # Fixed grid SIZE: no extension. Grid update (moving the grid to the data range) stays
        # on, with the same schedule as everywhere else; Appendix B fixes only the grid size.
        h = fit(m, data, j["steps"], opt="adam", lr=j["lr"], log_every=10,
                input_domain=p2.INPUT_DOMAIN if j.get("grid_keeps_domain") else None)
        out["optimizer"] = f"Adam lr={j['lr']}, full batch, fixed G"
    else:
        m = MLP(data["d"], j["width"], j["depth"])
        h = fit(m, data, j["steps"], opt="adam", lr=j["lr"], log_every=10)
        out["optimizer"] = f"Adam lr={j['lr']}, full batch"
    out.update({"n_params": m.n_params(), "steps_done": h[-1]["step"], "seconds": h[-1]["seconds"],
                "diverged": bool(h[-1].get("diverged")),
                **{k: h[-1][k] for k in ("train_rmse", "test_rmse", "test_rmse_median")},
                **p2.edge_stats(m, data)})
    stride = 10   # keep every 10th logged point (every 10th step for LBFGS, every 100th for Adam)
    out["curve"] = [{k: r[k] for k in ("step", "seconds", "train_rmse", "test_rmse")}
                    for i, r in enumerate(h) if i % stride == stride - 1 or i == len(h) - 1]
    return out


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def gmean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def pick_lr(runs, size_key):
    """Bounded lr check: for each model size, the Adam lr whose runs have the lowest
    geo-mean TRAIN RMSE over seeds (never test error). Returns (kept runs, {size: lr})."""
    by = {}
    for r in runs:
        by.setdefault((r[size_key], r["lr"]), []).append(r)
    chosen = {}
    for (size, lr), rs in by.items():
        tr = gmean([x["train_rmse"] for x in rs])
        if size not in chosen or tr < chosen[size][1]:
            chosen[size] = (lr, tr)
    keep = [r for r in runs if r["lr"] == chosen[r[size_key]][0]]
    return keep, {size: v[0] for size, v in sorted(chosen.items())}


def value_at_time(curve, T, key="test_rmse"):
    """Model state at training time T: last logged point with seconds <= T (None if none yet).
    If training ended before T, the final value (the model would not change any more)."""
    pts = [p for p in curve if p["seconds"] <= T]
    return pts[-1][key] if pts else None


def write_csv(rows, path):
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


def fmt(s):
    return "n/a" if not s else f"{s['slope']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]"


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(mode, cfg):
    res, fig, runs_dir, p2_dir = dirs(mode)
    keeps = p2.CONFIG[mode]["grid_keeps_domain"]
    p2_runs, p2_grid = p2.pick_grid_version(load_runs(p2_dir), keeps)
    runs, p3_grid = p2.pick_grid_version(load_runs(runs_dir), keeps)
    summary = {"what": "Phase 3: matched comparison (mine) + Adam/fixed-grid stress test",
               "settings": cfg, "n_train": 1000, "n_test": 1000, "domain": "[-1,1]^2",
               "metric": "test RMSE = sqrt(mean sq. error) unless stated; geo-mean over seeds",
               "paper_same_depth_width_table6_lr1_test_loss": PAPER_TABLE6_LR1_TEST,
               "paper_comparison_note": "Paper's comparison = same depth/width (not same N); quoted only.",
               "grid_version_phase2_kans": p2_grid, "grid_version_adam_kans": p3_grid,
               "no_runs_removed": "every seed is in every KAN-vs-MLP number; see failures_restarts.md"}
    m1_rows, m2_rows, adam_rows = [], [], []

    for f, shape in PAIRS:
        kan = sorted([r for r in p2_runs if r["kind"] == "kan" and r["function"] == f and r["shape"] == shape],
                     key=lambda r: r["seed"])
        # ---- M1 + M3: matched N (and matched N + time) ----
        for G in sorted({s["G"] for r in kan for s in r["stages"]}):
            ks = [next((s for s in r["stages"] if s["G"] == G), None) for r in kan]
            ks = [(r["seed"], s) for r, s in zip(kan, ks) if s is not None]
            ms = sorted([r for r in runs if r["kind"] == "matched_mlp" and r["function"] == f and r["G"] == G],
                        key=lambda r: r["seed"])
            if not ks or not ms:
                continue
            kan_T = {seed: s["seconds_cumulative"] for seed, s in ks}
            # M3: same seed's KAN time budget; seeds are paired only to pick a time budget.
            mlp_at_T = [value_at_time(m["curve"], kan_T.get(m["seed"], np.mean(list(kan_T.values()))))
                        for m in ms]
            m1_rows.append({
                "function": f, "kan_shape": str(shape), "G": G,
                "kan_params": ks[0][1]["n_params"], "kan_test_rmse": gmean([s["test_rmse"] for _, s in ks]),
                "kan_test_rmse_median": gmean([s["test_rmse_median"] for _, s in ks]),
                "kan_train_seconds_cumulative": float(np.mean(list(kan_T.values()))),
                "mlp_width": ms[0]["width"], "mlp_depth": ms[0]["depth"], "mlp_params": ms[0]["n_params"],
                "mlp_test_rmse_600steps": gmean([m["test_rmse"] for m in ms]),
                "mlp_test_rmse_median_600steps": gmean([m["test_rmse_median"] for m in ms]),
                "mlp_train_seconds": float(np.mean([m["seconds"] for m in ms])),
                "mlp_test_rmse_at_kan_time": gmean(mlp_at_T),
                "mlp_runs_with_no_point_before_kan_time": sum(v is None for v in mlp_at_T),
                "n_seeds": len(ms)})
        # ---- M2: matched wall-clock, from Phase 2 curves ----
        mlps = [r for r in p2_runs if r["kind"] == "mlp" and r["function"] == f and r["activation"] == "tanh"]
        cfgs = sorted({(r["depth"], r["width"]) for r in mlps})
        for T in cfg["time_points"]:
            row = {"function": f, "time_budget_s": T,
                   "kan_shape": str(shape),
                   "kan_test_rmse": gmean([value_at_time(r["curve"], T) for r in kan]),
                   "kan_seeds_started": sum(value_at_time(r["curve"], T) is not None for r in kan)}
            best_train, choice = np.inf, None
            for d, w in cfgs:
                rs = [r for r in mlps if (r["depth"], r["width"]) == (d, w)]
                tr = [value_at_time(r["curve"], T, "train_rmse") for r in rs]
                if any(v is None for v in tr):
                    continue
                if gmean(tr) < best_train:
                    best_train, choice = gmean(tr), (d, w, rs)
            if choice:
                d, w, rs = choice
                row.update({"mlp_chosen_by_train_rmse": f"D{d}W{w}", "mlp_chosen_params": rs[0]["n_params"],
                            "mlp_test_rmse": gmean([value_at_time(r["curve"], T) for r in rs])})
            m2_rows.append(row)

        # ---- S: Adam + fixed grid ----
        ak_all = [r for r in runs if r["kind"] == "adam_kan" and r["function"] == f]
        ak, kan_lr = pick_lr(ak_all, "G") if ak_all else ([], {})
        am_all = [r for r in runs if r["kind"] == "adam_mlp" and r["function"] == f]
        am, mlp_lr = pick_lr(am_all, "width") if am_all else ([], {})
        seeds = sorted({r["seed"] for r in ak})
        by_seed = [sorted([{"G": r["G"], "n_params": r["n_params"], "train_rmse": r["train_rmse"],
                            "test_rmse": r["test_rmse"], "test_rmse_median": r["test_rmse_median"],
                            "diverged": r["diverged"]} for r in ak if r["seed"] == s], key=lambda p: p["G"])
                   for s in seeds]
        entry = {"function": f, "shape": str(shape), "adam_lr_chosen_by_train_kan": kan_lr,
                 "adam_lr_chosen_by_train_mlp": mlp_lr,
                 "adam_kan_train_rmse_by_lr_G": {f"lr={lr:g} G={G}": gmean([r["train_rmse"] for r in ak_all
                                                                           if r["lr"] == lr and r["G"] == G])
                                                  for lr in sorted({r["lr"] for r in ak_all})
                                                  for G in sorted({r["G"] for r in ak_all})}}
        if by_seed and by_seed[0]:
            Gs = p2.kan_regime(by_seed, shape, 1000)
            sel = [[p for p in run if p["G"] in Gs] for run in by_seed]
            entry["adam_regime_G"] = Gs
            entry["adam_slope_vs_N_mean"] = p2.bootstrap_slope(sel, "n_params", "test_rmse") if len(Gs) >= 3 else None
            entry["adam_slope_vs_N_median"] = p2.bootstrap_slope(sel, "n_params", "test_rmse_median") if len(Gs) >= 3 else None
            entry["adam_test_rmse_by_G"] = {G: gmean([p["test_rmse"] for run in by_seed for p in run if p["G"] == G])
                                            for G in cfg["adam_grids"]}
            entry["adam_train_rmse_by_G"] = {G: gmean([p["train_rmse"] for run in by_seed for p in run if p["G"] == G])
                                             for G in cfg["adam_grids"]}
            # LBFGS + grid extension at the same G (Phase 2, all seeds), for the per-G table.
            entry["lbfgs_test_rmse_by_G"] = {G: gmean([s["test_rmse"] for r in kan for s in r["stages"] if s["G"] == G])
                                             for G in cfg["adam_grids"]}
            entry["lbfgs_train_rmse_by_G"] = {G: gmean([s["train_rmse"] for r in kan for s in r["stages"] if s["G"] == G])
                                              for G in cfg["adam_grids"]}
            entry["n_params_by_G"] = {G: p2.kan_params(shape, G) for G in cfg["adam_grids"]}
            # Like-for-like: BOTH optimizers' slopes over one common G range = the G values that are in
            # Phase 2's LBFGS regime (same rule) AND were run with Adam. Fixed before seeing Adam's results,
            # so a flattening Adam curve still gets a slope instead of being dropped by its own rule.
            lb_regime = p2.kan_regime([r["stages"] for r in kan], shape, 1000) if kan else []
            common = [G for G in cfg["adam_grids"] if G in lb_regime]
            entry["common_G"] = common
            if len(common) >= 3:
                a_sel = [[p for p in run if p["G"] in common] for run in by_seed]
                k_sel = [[st for st in r["stages"] if st["G"] in common] for r in kan]
                entry["common_adam_slope_vs_N_mean"] = p2.bootstrap_slope(a_sel, "n_params", "test_rmse")
                entry["common_adam_slope_vs_N_median"] = p2.bootstrap_slope(a_sel, "n_params", "test_rmse_median")
                entry["common_lbfgs_slope_vs_N_mean"] = p2.bootstrap_slope(k_sel, "n_params", "test_rmse")
                entry["common_lbfgs_slope_vs_N_median"] = p2.bootstrap_slope(k_sel, "n_params", "test_rmse_median")
                entry["common_adam_train_slope_vs_N"] = p2.bootstrap_slope(a_sel, "n_params", "train_rmse")
                entry["common_lbfgs_train_slope_vs_N"] = p2.bootstrap_slope(k_sel, "n_params", "train_rmse")
        if am:
            _, front = p2.mlp_frontier(am)
            entry["adam_mlp_frontier"] = [{k: c[k] for k in ("width", "n_params", "test_rmse")} for c in front]
            entry["adam_mlp_slope_vs_N"] = p2.mlp_slope(front)
        for r in ak_all + am_all:   # every lr is saved; "lr_chosen" marks the ones used above
            chosen = (kan_lr.get(r.get("G")) if r["kind"] == "adam_kan" else mlp_lr.get(r.get("width"))) == r["lr"]
            adam_rows.append({k: r[k] for k in ("kind", "function", "seed", "n_params", "steps_done", "seconds",
                                                "train_rmse", "test_rmse", "test_rmse_median", "diverged")}
                             | {"G": r.get("G"), "width": r.get("width"), "lr": r["lr"], "lr_chosen": chosen})
        summary[f"stress_{f}"] = entry

    summary["matched_params"] = m1_rows
    summary["matched_time"] = m2_rows
    write_csv(m1_rows, os.path.join(res, "phase3_matched_params.csv"))
    write_csv(m2_rows, os.path.join(res, "phase3_matched_time.csv"))
    write_csv(adam_rows, os.path.join(res, "phase3_adam_runs.csv"))
    with open(os.path.join(res, "phase3_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    write_md(summary, os.path.join(res, "phase3_table.md"))
    plots(summary, p2_runs, runs, fig, cfg)
    import failures_restarts       # failure rates + restart costs (checkpoint feedback)
    failures_restarts.aggregate(mode)
    return summary


def write_md(s, path):
    L = ["# Phase 3", "",
         "## (P) The paper's comparison - same depth/width (Table 6, LBFGS, lr=1, test loss). QUOTED, not re-run", "",
         "| model | paper's test loss |", "|---|---|"]
    L += [f"| {k} | {v:.1e} |" for k, v in s["paper_same_depth_width_table6_lr1_test_loss"].items()]
    L += ["", "Note: same depth/width does NOT mean same parameter count.", "",
          "## (M1/M3) My comparison - matched parameter count (and matched N + wall-clock)", "",
          "Test RMSE = sqrt(mean sq. error), geo-mean over seeds. KAN = Phase 2 run at that G "
          "(LBFGS + grid extension); MLP = depth 3, tanh, LBFGS 600 steps.", "",
          "Every seed counts; no failed fit is removed. Restarts (best of R, cost R x) and failure rates: "
          "failures_restarts.md.", "",
          "| function | G | N KAN | N MLP (width) | KAN test RMSE (all seeds) "
          "| MLP test RMSE (600 steps) | KAN time to this G (s) | MLP test RMSE at KAN's time |",
          "|---|---|---|---|---|---|---|---|"]
    for r in s["matched_params"]:
        L.append(f"| {r['function']} | {r['G']} | {r['kan_params']} | {r['mlp_params']} ({r['mlp_width']}) "
                 f"| {r['kan_test_rmse']:.2e} "
                 f"| {r['mlp_test_rmse_600steps']:.2e} | {r['kan_train_seconds_cumulative']:.0f} "
                 f"| {r['mlp_test_rmse_at_kan_time']:.2e} |")
    L += ["", "## (M2) My comparison - matched wall-clock training time", "",
          "MLP config chosen at each time budget by lowest TRAIN RMSE (no test-set selection).", "",
          "| function | time budget (s) | KAN test RMSE (all seeds) | MLP chosen "
          "| MLP test RMSE |", "|---|---|---|---|---|"]
    for r in s["matched_time"]:
        L.append(f"| {r['function']} | {r['time_budget_s']} | {r['kan_test_rmse']:.2e} "
                 f"| {r.get('mlp_chosen_by_train_rmse', 'n/a')} | {r.get('mlp_test_rmse', float('nan')):.2e} |")
    L += ["", "## (S) Stress condition: Adam + fixed grid vs LBFGS + grid extension (slopes vs N, RMSE units, 95% CI)", "",
          "Common range = G values inside Phase 2's LBFGS regime that were also run with Adam (same G for both). "
          "Adam lr per model size chosen by TRAIN RMSE from the lrs listed below.", "",
          "| function | common G | Adam test (mean) | LBFGS+ext test (mean) | Adam test (median) | LBFGS+ext test (median) "
          "| Adam train | LBFGS+ext train | Adam's own regime (rule) | Adam slope in own regime | MLP Adam frontier |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, _ in PAIRS:
        e = s.get(f"stress_{f}", {})
        L.append(f"| {f} | {e.get('common_G')} | {fmt(e.get('common_adam_slope_vs_N_mean'))} "
                 f"| {fmt(e.get('common_lbfgs_slope_vs_N_mean'))} | {fmt(e.get('common_adam_slope_vs_N_median'))} "
                 f"| {fmt(e.get('common_lbfgs_slope_vs_N_median'))} | {fmt(e.get('common_adam_train_slope_vs_N'))} "
                 f"| {fmt(e.get('common_lbfgs_train_slope_vs_N'))} | {e.get('adam_regime_G')} "
                 f"| {fmt(e.get('adam_slope_vs_N_mean'))} | {fmt(e.get('adam_mlp_slope_vs_N'))} |")
    L += [""]
    for f, _ in PAIRS:
        e = s.get(f"stress_{f}", {})
        L.append(f"- {f}: Adam lr chosen for KAN (by G): {e.get('adam_lr_chosen_by_train_kan')}; "
                 f"for MLP (by width): {e.get('adam_lr_chosen_by_train_mlp')}")
    L += ["", f"KAN runs: Phase 2 = {s['grid_version_phase2_kans']}; Adam = {s['grid_version_adam_kans']}.",
          "", "Per grid size (geo-mean over 5 seeds; Adam: each G trained from scratch, 10000 steps; "
          "LBFGS+ext: Phase 2 run at that G):", "",
          "| function | G | N | Adam train | Adam test | LBFGS+ext train | LBFGS+ext test |", "|---|---|---|---|---|---|---|"]
    for f, _ in PAIRS:
        e = s.get(f"stress_{f}", {})
        for G in e.get("adam_test_rmse_by_G", {}):
            L.append(f"| {f} | {G} | {e['n_params_by_G'][G]} | {e['adam_train_rmse_by_G'][G]:.2e} "
                     f"| {e['adam_test_rmse_by_G'][G]:.2e} | {e['lbfgs_train_rmse_by_G'][G]:.2e} "
                     f"| {e['lbfgs_test_rmse_by_G'][G]:.2e} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def plots(s, p2_runs, runs, fig_dir, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # M1/M3: matched parameter count
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, (f, shape) in zip(axes, PAIRS):
        rows = [r for r in s["matched_params"] if r["function"] == f]
        if not rows:
            continue
        ax.loglog([r["kan_params"] for r in rows], [r["kan_test_rmse"] for r in rows], "o-",
                  label=f"KAN {shape} (LBFGS + grid ext.), all seeds")
        ax.loglog([r["mlp_params"] for r in rows], [r["mlp_test_rmse_600steps"] for r in rows], "s-",
                  label="MLP depth 3, matched N (LBFGS 600 steps)")
        ax.loglog([r["mlp_params"] for r in rows], [r["mlp_test_rmse_at_kan_time"] for r in rows], "s:",
                  label="same MLP, stopped at KAN's training time")
        ax.axvline(1000, color="gray", ls=":", lw=1)
        ax.set_xlabel("number of parameters N")
        ax.set_ylabel("test RMSE (sqrt of mean sq.)")
        ax.set_title(f"Matched parameter count: {f}", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, which="both", alpha=0.25)
    fig.suptitle("Phase 3 (my comparison): KAN vs MLP at matched N (geo-mean over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "phase3_matched_params.png"), dpi=140)
    plt.close(fig)

    # M2: matched time - error vs wall-clock
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, (f, shape) in zip(axes, PAIRS):
        kan = [r for r in p2_runs if r["kind"] == "kan" and r["function"] == f and r["shape"] == shape]
        for i, r in enumerate(kan):
            ax.loglog([p["seconds"] for p in r["curve"]], [p["test_rmse"] for p in r["curve"]], color="C0",
                      lw=1, alpha=0.7, label=f"KAN {shape}" if i == 0 else None)
        for (d, w), col in zip([(2, 100), (3, 20), (3, 100), (4, 50)], ("C1", "C2", "C3", "C4")):
            ms = [r for r in p2_runs if r["kind"] == "mlp" and r["function"] == f and r["activation"] == "tanh"
                  and r["depth"] == d and r["width"] == w]
            for i, r in enumerate(ms):
                ax.loglog([p["seconds"] for p in r["curve"]], [p["test_rmse"] for p in r["curve"]], color=col,
                          lw=1, alpha=0.6, label=f"MLP D{d} W{w}" if i == 0 else None)
        ax.set_xlabel("training wall-clock (s)  [1 thread, 2 runs in parallel]")
        ax.set_ylabel("test RMSE")
        ax.set_title(f"Matched wall-clock: {f}", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, which="both", alpha=0.25)
    fig.suptitle("Phase 3 (my comparison): test RMSE vs training time, every seed drawn", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "phase3_matched_time.png"), dpi=140)
    plt.close(fig)

    # S: Adam + fixed grid vs LBFGS + extension
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, (f, shape) in zip(axes, PAIRS):
        kan = [r for r in p2_runs if r["kind"] == "kan" and r["function"] == f and r["shape"] == shape]
        if kan:
            Gs = [st["G"] for st in kan[0]["stages"] if st["G"] <= max(cfg["adam_grids"])]
            ax.loglog([p2.kan_params(shape, G) for G in Gs],
                      [gmean([next((st["test_rmse"] for st in r["stages"] if st["G"] == G), None) for r in kan]) for G in Gs],
                      "o-", label="KAN LBFGS + grid extension (Phase 2)")
        e = s.get(f"stress_{f}", {})
        if e.get("adam_test_rmse_by_G"):
            Gs = sorted(int(G) for G in e["adam_test_rmse_by_G"])
            ax.loglog([p2.kan_params(shape, G) for G in Gs], [e["adam_test_rmse_by_G"][G] for G in Gs], "s-",
                      label="KAN Adam, fixed G (test)")
            ax.loglog([p2.kan_params(shape, G) for G in Gs], [e["adam_train_rmse_by_G"][G] for G in Gs], "s:",
                      alpha=0.6, label="KAN Adam, fixed G (train)")
        if e.get("adam_mlp_frontier"):
            am = [r for r in runs if r["kind"] == "adam_mlp" and r["function"] == f
                  and r["lr"] == e["adam_lr_chosen_by_train_mlp"].get(r["width"])]
            ws = sorted({r["width"] for r in am})
            ax.loglog([next(r["n_params"] for r in am if r["width"] == w) for w in ws],
                      [gmean([r["test_rmse"] for r in am if r["width"] == w]) for w in ws], "^-",
                      label="MLP depth 3, Adam")
        ax.set_xlabel("number of parameters N")
        ax.set_ylabel("test RMSE (sqrt of mean sq.)")
        ax.set_title(f"Stress: Adam + fixed grid, {f}", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, which="both", alpha=0.25)
    fig.suptitle("Phase 3 stress condition (geo-mean over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "phase3_adam_vs_lbfgs.png"), dpi=140)
    plt.close(fig)


def main(mode="full", aggregate_only=False):
    cfg = CONFIG[mode]
    res, _, runs_dir, p2_dir = dirs(mode)
    p2_kan = [r for r in load_runs(p2_dir) if r["kind"] == "kan"]
    if not p2_kan:
        raise RuntimeError(f"Phase 3 needs Phase 2 results in {p2_dir}; run phase 2 first")
    kan_grids = sorted({s["G"] for r in p2_kan for s in r["stages"]})
    if not aggregate_only:
        run_jobs(make_jobs(cfg, kan_grids), runs_dir, "phase3_fair", "run_job", job_id, cfg["workers"],
                 fresh=(mode == "quick"))
    s = aggregate(mode, cfg)
    for f, _ in PAIRS:
        e = s.get(f"stress_{f}", {})
        print(f"  {f}: common G={e.get('common_G')}: Adam fixed-G slope {fmt(e.get('common_adam_slope_vs_N_mean'))}"
              f" vs LBFGS+ext {fmt(e.get('common_lbfgs_slope_vs_N_mean'))}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    sys.exit(main("quick" if a.quick else "full", a.aggregate_only))
