"""
Failed fits and the cost of restarts (response to the checkpoint feedback, Nov 2026).

Feedback: "Don't drop the failed fits or hide the cost of restarts when comparing methods.
Those failures seem part of the result here."  So this script never removes a run. It:

  1. FAILURE RATES. Applies one rule (chosen after the first stuck KAN runs were seen), used for KANs AND MLPs alike:
       a run FAILS at a configuration (model + size [+ grid G]) if it diverged (non-finite
       error) or its TRAIN RMSE is more than FAIL_FACTOR x the best seed's train RMSE at that
       same configuration.
     Train error only (never test error), so the rule can't be tuned to make test numbers
     look good. It is RELATIVE: it measures "this seed got stuck far above what the same
     model reached with another seed", not absolute quality. With 1 seed (quick mode) it
     can't fire.

  2. RESTARTS AS A METHOD, WITH THEIR COST. "Best of R restarts" = train R copies with
     different seeds, keep the one with the lowest TRAIN RMSE. It is reported as its own
     method next to "single run", and its cost is R x the training time of one run.
     No extra training is needed: from the 5 saved seeds, every subset of R seeds is one
     possible set of restarts. Expected result = geometric mean over all C(5, R) subsets of
     the picked run's test RMSE; P(fail) = share of subsets whose picked run still fails.
     In the matched wall-clock comparison, best-of-R with budget T gives each restart T/R.

  3. WHAT LIMITS THE OBSERVED RATE. For each KAN, over the same fit range as Phase 2:
       - slope of all-seed train RMSE and of the BEST seed's train RMSE (if even the best
         seed is far from -4, it is not only unlucky seeds),
       - test slope mean- vs median-based (a big gap = a few large errors, e.g. at the edges),
       - share of squared test error in the edge band, failure rate in the fit range.
     The interpretation is written in NOTES.md from these numbers.

Reads results/phase2_runs and results/phase3_runs (or results/quick/...). Writes
results/failures_restarts.{json,md}, results/failure_rates.csv and two figures.
Run:  python experiments/failures_restarts.py [--quick]
"""

import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import phase2_scaling as p2      # noqa: E402  (regime rule, slopes, parameter count)
from jobs import load_runs       # noqa: E402

FAIL_FACTOR = p2.STUCK_FACTOR    # 10x: the same threshold the checkpoint already used
RESTARTS = (1, 2, 3)             # best-of-R values reported; 3 = the checkpoint's plan
PAIRS = [("exp_sin", [2, 1, 1]), ("product", [2, 2, 1])]   # Phase 3's functions


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def gmean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def failed_flags(train_rmses, diverged=None):
    """The failure rule, for the runs (seeds) of ONE configuration."""
    tr = np.array([t if t is not None else np.nan for t in train_rmses], dtype=float)
    div = np.array(diverged if diverged is not None else [False] * len(tr), dtype=bool)
    bad = div | ~np.isfinite(tr)
    if (~bad).sum() == 0:
        return bad.tolist()
    best = np.nanmin(np.where(bad, np.nan, tr))
    return (bad | (tr > FAIL_FACTOR * best)).tolist()


def best_of_R(train, test, fails, R):
    """
    All subsets of R runs out of the n saved ones; in each, keep the lowest-train-RMSE run.
    Returns expected (geo-mean) test RMSE of the kept run and the share of subsets whose kept
    run is a failure. Diverged runs have train = inf, so they are never kept unless all are.
    """
    n = len(train)
    if R > n:
        return None
    tr = np.where(np.isfinite(train), train, np.inf)
    picks = [min(c, key=lambda i: tr[i]) for c in itertools.combinations(range(n), R)]
    return {"test_rmse": gmean([test[i] for i in picks]),
            "p_fail": float(np.mean([fails[i] for i in picks])),
            "n_subsets": len(picks)}


def at_time(curve, T, key):
    pts = [p for p in curve if p["seconds"] <= T]
    return pts[-1][key] if pts else None


def stage(run, G):
    return next((s for s in run["stages"] if s["G"] == G), None)


def write_csv(rows, path):
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


def fmt_s(s):
    if not s:
        return "n/a"
    if s.get("n_seeds") == 1 or "ci95" not in s:
        return f"{s['slope']:.2f}"
    return f"{s['slope']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]"


# ---------------------------------------------------------------------------
# 1. Failure rates (every model family, same rule)
# ---------------------------------------------------------------------------

def failure_table(p2_runs, p3_runs):
    rows = []
    kan = [r for r in p2_runs if r["kind"] == "kan"]
    for f, shape in sorted({(r["function"], tuple(r["shape"])) for r in kan}):
        rs = sorted([r for r in kan if r["function"] == f and tuple(r["shape"]) == shape], key=lambda r: r["seed"])
        for G in [s["G"] for s in rs[0]["stages"]]:
            st = [stage(r, G) for r in rs]
            st = [s for s in st if s is not None]
            fl = failed_flags([s["train_rmse"] for s in st], [s["diverged"] for s in st])
            rows.append({"family": "KAN LBFGS + grid ext. (Phase 2)", "function": f, "config": str(list(shape)),
                         "G": G, "n_params": st[0]["n_params"], "n_runs": len(st), "n_failed": int(sum(fl)),
                         "failed_seeds": [rs[i]["seed"] for i, x in enumerate(fl) if x],
                         "train_rmse_worst_over_best": float(max(s["train_rmse"] for s in st) /
                                                             min(s["train_rmse"] for s in st))})

    def by_cfg(runs, family, keyfn, label):
        groups = {}
        for r in runs:
            groups.setdefault(keyfn(r), []).append(r)
        for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            fl = failed_flags([r["train_rmse"] for r in rs], [r["diverged"] for r in rs])
            rows.append({"family": family, "function": rs[0]["function"], "config": label(rs[0]),
                         "G": rs[0].get("G"), "n_params": rs[0]["n_params"], "n_runs": len(rs),
                         "n_failed": int(sum(fl)), "failed_seeds": [r["seed"] for r, x in zip(rs, fl) if x],
                         "train_rmse_worst_over_best": float(max(r["train_rmse"] for r in rs) /
                                                             min(r["train_rmse"] for r in rs))})

    by_cfg([r for r in p2_runs if r["kind"] == "mlp"], "MLP LBFGS (Phase 2 sweep)",
           lambda r: (r["function"], r["activation"], r["depth"], r["width"]),
           lambda r: f"{r['activation']} D{r['depth']} W{r['width']}")
    by_cfg([r for r in p3_runs if r["kind"] == "matched_mlp"], "MLP LBFGS, matched N (Phase 3)",
           lambda r: (r["function"], r["G"]), lambda r: f"tanh D{r['depth']} W{r['width']}")
    by_cfg([r for r in p3_runs if r["kind"] == "adam_kan"], "KAN Adam, fixed G (Phase 3)",
           lambda r: (r["function"], r["G"], r.get("lr")), lambda r: f"{r['shape']} lr={r.get('lr')}")
    by_cfg([r for r in p3_runs if r["kind"] == "adam_mlp"], "MLP Adam (Phase 3)",
           lambda r: (r["function"], r["width"], r.get("lr")), lambda r: f"tanh D{r['depth']} W{r['width']} lr={r.get('lr')}")
    return rows


def failure_summary(rows):
    """Pooled rate per family and function: failed runs / all runs, over all configurations."""
    out = {}
    for r in rows:
        k = (r["family"], r["function"])
        a = out.setdefault(k, [0, 0, 0])
        a[0] += r["n_failed"]
        a[1] += r["n_runs"]
        a[2] += r["n_failed"] > 0
    return [{"family": k[0], "function": k[1], "failed_runs": v[0], "total_runs": v[1],
             "rate": v[0] / v[1] if v[1] else float("nan"),
             "configs_with_a_failure": v[2],
             "configs": sum(1 for r in rows if (r["family"], r["function"]) == k)} for k, v in out.items()]


# ---------------------------------------------------------------------------
# 2. Best-of-R restarts, matched N and matched wall-clock (costs charged)
# ---------------------------------------------------------------------------

def kan_runs_for(p2_runs, f, shape):
    return sorted([r for r in p2_runs if r["kind"] == "kan" and r["function"] == f and r["shape"] == shape],
                  key=lambda r: r["seed"])


def restarts_matched_N(p2_runs, p3_runs):
    rows = []
    for f, shape in PAIRS:
        kan = kan_runs_for(p2_runs, f, shape)
        if not kan:
            continue
        for G in [s["G"] for s in kan[0]["stages"]]:
            st = [stage(r, G) for r in kan]
            if any(s is None for s in st):
                continue
            tr = np.array([s["train_rmse"] for s in st])
            te = [s["test_rmse"] for s in st]
            fl = failed_flags(tr, [s["diverged"] for s in st])
            t1 = float(np.mean([s["seconds_cumulative"] for s in st]))
            ms = sorted([r for r in p3_runs if r["kind"] == "matched_mlp" and r["function"] == f and r["G"] == G],
                        key=lambda r: r["seed"])
            mtr = np.array([m["train_rmse"] for m in ms])
            mfl = failed_flags(mtr, [m["diverged"] for m in ms]) if ms else []
            m1 = float(np.mean([m["seconds"] for m in ms])) if ms else float("nan")
            for R in RESTARTS:
                k = best_of_R(tr, te, fl, R)
                m = best_of_R(mtr, [x["test_rmse"] for x in ms], mfl, R) if ms else None
                if k is None:
                    continue
                rows.append({"function": f, "G": G, "kan_params": st[0]["n_params"], "restarts_R": R,
                             "kan_test_rmse": k["test_rmse"], "kan_p_fail": k["p_fail"],
                             "kan_cost_seconds": R * t1,
                             "mlp_params": ms[0]["n_params"] if ms else None,
                             "mlp_test_rmse": m["test_rmse"] if m else None, "mlp_p_fail": m["p_fail"] if m else None,
                             "mlp_cost_seconds": R * m1, "n_seeds_available": len(st)})
    return rows


def restarts_matched_time(p2_runs, time_points):
    """
    Budget T for the WHOLE procedure. Best-of-R: each of R restarts trains for T/R seconds,
    the one with the lowest train RMSE at T/R is kept. MLP: at each budget the config is chosen
    by train RMSE (as in Phase 3), then best-of-R inside that config.
    """
    rows = []
    for f, shape in PAIRS:
        kan = kan_runs_for(p2_runs, f, shape)
        mlps = [r for r in p2_runs if r["kind"] == "mlp" and r["function"] == f and r["activation"] == "tanh"]
        cfgs = sorted({(r["depth"], r["width"]) for r in mlps})
        for T in time_points:
            for R in RESTARTS:
                t = T / R
                row = {"function": f, "time_budget_s": T, "restarts_R": R, "seconds_per_restart": t}
                ktr = [at_time(r["curve"], t, "train_rmse") for r in kan]
                if kan and all(v is not None for v in ktr):
                    kte = [at_time(r["curve"], t, "test_rmse") for r in kan]
                    k = best_of_R(np.array(ktr), kte, failed_flags(ktr), R)
                    if k:
                        row.update({"kan_test_rmse": k["test_rmse"], "kan_p_fail": k["p_fail"],
                                    "kan_G_reached": int(np.median([at_time(r["curve"], t, "G") for r in kan]))})
                best = None
                for d, w in cfgs:
                    rs = sorted([r for r in mlps if (r["depth"], r["width"]) == (d, w)], key=lambda r: r["seed"])
                    tr = [at_time(r["curve"], t, "train_rmse") for r in rs]
                    if any(v is None for v in tr) or R > len(rs):
                        continue
                    if best is None or gmean(tr) < best[0]:
                        best = (gmean(tr), d, w, rs, tr)
                if best:
                    _, d, w, rs, tr = best
                    m = best_of_R(np.array(tr), [at_time(r["curve"], t, "test_rmse") for r in rs], failed_flags(tr), R)
                    row.update({"mlp_config": f"D{d}W{w}", "mlp_test_rmse": m["test_rmse"], "mlp_p_fail": m["p_fail"]})
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 3. Slopes with restarts, and what limits the rate
# ---------------------------------------------------------------------------

def best_of_R_slope(kan, Gs, R, n_boot=500, rng_seed=0):
    """Slope vs N of the expected best-of-R test RMSE over the fit range Gs. 95% CI: resample
    the 5 seeds with replacement, recompute the best-of-R curve, refit."""
    shape = kan[0]["shape"]
    xs = [p2.kan_params(shape, G) for G in Gs]
    TR = np.array([[stage(r, G)["train_rmse"] for G in Gs] for r in kan])
    TE = np.array([[stage(r, G)["test_rmse"] for G in Gs] for r in kan])

    def curve(idx):
        ys = []
        for j in range(len(Gs)):
            tr, te = TR[idx, j], TE[idx, j]
            picks = [min(c, key=lambda i: tr[i]) for c in itertools.combinations(range(len(idx)), R)]
            ys.append(gmean([te[i] for i in picks]))
        return ys

    if R > len(kan) or len(Gs) < 3:
        return None
    est = p2.loglog_slope(xs, curve(np.arange(len(kan))))
    if len(kan) == 1:
        return {"slope": est, "n_seeds": 1}
    rng = np.random.default_rng(rng_seed)
    boots = [p2.loglog_slope(xs, curve(rng.integers(0, len(kan), len(kan)))) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"slope": est, "ci95": [float(lo), float(hi)], "n_seeds": len(kan)}


def limits_table(p2_runs):
    rows = []
    for f, shapes in p2.KAN_SHAPES.items():
        for shape in shapes:
            kan = kan_runs_for(p2_runs, f, shape)
            if not kan:
                continue
            by_seed = [r["stages"] for r in kan]
            Gs = p2.kan_regime(by_seed, shape, p2.N_TRAIN, p2.MIN_G.get(f, 0))
            if len(Gs) < 3:
                rows.append({"function": f, "shape": str(shape), "fit_G": Gs, "note": "fewer than 3 G in regime"})
                continue
            sel = [[s for s in run if s["G"] in Gs] for run in by_seed]
            best_train = [{"n_params": p2.kan_params(shape, G),
                           "train_rmse": min(stage(r, G)["train_rmse"] for r in kan)} for G in Gs]
            fails = [failed_flags([stage(r, G)["train_rmse"] for r in kan], [stage(r, G)["diverged"] for r in kan])
                     for G in Gs]
            Gmax = Gs[-1]
            rows.append({
                "function": f, "shape": str(shape), "fit_G": Gs, "n_seeds": len(kan),
                "train_slope_all_seeds": p2.bootstrap_slope(sel, "n_params", "train_rmse"),
                "train_slope_best_seed": {"slope": p2.loglog_slope([p["n_params"] for p in best_train],
                                                                   [p["train_rmse"] for p in best_train])},
                "test_slope_mean": p2.bootstrap_slope(sel, "n_params", "test_rmse"),
                "test_slope_median": p2.bootstrap_slope(sel, "n_params", "test_rmse_median"),
                "test_slope_best_of_3": best_of_R_slope(kan, Gs, 3),
                "failed_share_in_fit_range": float(np.mean(fails)),
                "edge_share_of_sq_error_at_Gmax": float(np.mean([stage(r, Gmax)["edge_band_share_of_sq_error"] for r in kan])),
                "edge_share_of_points": kan[0]["stages"][0]["edge_band_share_of_points"],
                "test_over_train_at_Gmax": gmean([stage(r, Gmax)["test_rmse"] / stage(r, Gmax)["train_rmse"] for r in kan]),
                "mean_over_median_test_at_Gmax": gmean([stage(r, Gmax)["test_rmse"] / stage(r, Gmax)["test_rmse_median"]
                                                        for r in kan]),
            })
    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_md(out, path):
    L = ["# Failed fits and restart costs (no run is dropped)", "",
         f"KAN runs used: {out['grid_version']}. Fixed setup: domain [-1,1]^d, 1000 train / 1000 test, "
         f"seeds {out['seeds']}. Metric: RMSE = sqrt(mean sq. error); x-axis N = parameter count.", "",
         f"Failure rule (chosen after the first stuck runs were seen; same for every model family): a run fails at a configuration if it "
         f"diverged or its TRAIN RMSE > {FAIL_FACTOR:.0f}x the best seed's train RMSE at that configuration. "
         "Relative rule: it flags seeds stuck far above what the same model reached with another seed.", "",
         "Best of R restarts = keep the lowest-TRAIN-RMSE run of R seeds. Expected value over all C(n, R) subsets "
         "of the saved seeds (geo-mean test RMSE). Its COST is R x one run's training time.", "",
         "## 1. How often does training fail? (pooled over all sizes / grids of each family)", "",
         "| model family | function | failed runs / all runs | rate | configs with >= 1 failure |", "|---|---|---|---|---|"]
    for r in out["failure_summary"]:
        L.append(f"| {r['family']} | {r['function']} | {r['failed_runs']} / {r['total_runs']} | {r['rate']:.0%} "
                 f"| {r['configs_with_a_failure']} / {r['configs']} |")
    L += ["", "KAN failures per grid size (Phase 2, LBFGS + grid extension):", "",
          "| function | shape | G | N | failed / runs | failed seeds | worst/best train RMSE |", "|---|---|---|---|---|---|---|"]
    for r in out["failure_rates"]:
        if r["family"].startswith("KAN LBFGS"):
            L.append(f"| {r['function']} | {r['config']} | {r['G']} | {r['n_params']} | {r['n_failed']} / {r['n_runs']} "
                     f"| {r['failed_seeds']} | {r['train_rmse_worst_over_best']:.1f} |")
    L += ["", "## 2a. Matched parameter count, with restarts and their cost", "",
          "R = 1 is a single run (all seeds, nothing removed). Cost = R x mean training time of one run.", "",
          "| function | G | N KAN / N MLP | R | KAN test RMSE | KAN P(fail) | KAN cost (s) | MLP test RMSE | MLP P(fail) | MLP cost (s) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["restarts_matched_N"]:
        mt = f"{r['mlp_test_rmse']:.2e}" if r["mlp_test_rmse"] is not None else "n/a"
        mp = f"{r['mlp_p_fail']:.0%}" if r["mlp_p_fail"] is not None else "n/a"
        L.append(f"| {r['function']} | {r['G']} | {r['kan_params']} / {r['mlp_params']} | {r['restarts_R']} "
                 f"| {r['kan_test_rmse']:.2e} | {r['kan_p_fail']:.0%} | {r['kan_cost_seconds']:.0f} "
                 f"| {mt} | {mp} | {r['mlp_cost_seconds']:.0f} |")
    L += ["", "## 2b. Matched wall-clock budget, restarts paid out of the same budget", "",
          "Budget T covers all R restarts: each gets T/R seconds. MLP config chosen by train RMSE at T/R.", "",
          "| function | budget T (s) | R | s per restart | KAN test RMSE | KAN P(fail) | KAN G reached | MLP config | MLP test RMSE | MLP P(fail) |",
          "|---|---|---|---|---|---|---|---|---|---|"]

    def g(r, k, f="{:.2e}"):
        return f.format(r[k]) if r.get(k) is not None and np.isfinite(r[k]) else "n/a"
    for r in out["restarts_matched_time"]:
        L.append(f"| {r['function']} | {r['time_budget_s']} | {r['restarts_R']} | {r['seconds_per_restart']:.1f} "
                 f"| {g(r, 'kan_test_rmse')} | {g(r, 'kan_p_fail', '{:.0%}')} | {r.get('kan_G_reached', 'n/a')} "
                 f"| {r.get('mlp_config', 'n/a')} | {g(r, 'mlp_test_rmse')} | {g(r, 'mlp_p_fail', '{:.0%}')} |")
    L += ["", "## 3. What limits the observed rate? (slopes vs N, RMSE units, Phase 2 fit range, 95% CI over seeds)", "",
          "Reference: 1D least-squares spline fits reach about -4 (Phase 1 unit tests), so the spline basis itself is "
          "not the limit. -4 is the theoretical upper-bound rate, not a prediction.", "",
          "| function | shape | fit range G | train slope (all seeds) | train slope (best seed) | test slope (mean RMSE) "
          "| test slope (median RMSE) | test slope (best of 3) | failed share in range | mean/median test RMSE at max G "
          "| edge-band share of sq. error at max G (share of points) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["limits"]:
        if "note" in r:
            L.append(f"| {r['function']} | {r['shape']} | {r['fit_G']} | {r['note']} |||||||")
            continue
        L.append(f"| {r['function']} | {r['shape']} | {r['fit_G']} | {fmt_s(r['train_slope_all_seeds'])} "
                 f"| {fmt_s(r['train_slope_best_seed'])} | {fmt_s(r['test_slope_mean'])} | {fmt_s(r['test_slope_median'])} "
                 f"| {fmt_s(r['test_slope_best_of_3'])} | {r['failed_share_in_fit_range']:.0%} "
                 f"| {r['mean_over_median_test_at_Gmax']:.1f} "
                 f"| {r['edge_share_of_sq_error_at_Gmax']:.0%} ({r['edge_share_of_points']:.0%}) |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def plots(p2_runs, out, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Every seed, every G: failures drawn, not hidden.
    items = [(f, s) for f, shapes in p2.KAN_SHAPES.items() for s in shapes if kan_runs_for(p2_runs, f, s)]
    if items:
        # Grid layout (up to 3 columns) so each panel stays readable at page width in the report.
        ncol = min(3, len(items))
        nrow = int(np.ceil(len(items) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, 4.6 * nrow), squeeze=False)
        for ax in axes.flat[len(items):]:
            ax.set_visible(False)    # hide unused panels
        for ax, (f, shape) in zip(axes.flat, items):
            kan = kan_runs_for(p2_runs, f, shape)
            Gs = [s["G"] for s in kan[0]["stages"]]
            for G in Gs:
                st = [stage(r, G) for r in kan]
                fl = failed_flags([s["train_rmse"] for s in st], [s["diverged"] for s in st])
                for s, bad in zip(st, fl):
                    ax.loglog(s["n_params"], s["test_rmse"], "x" if bad else "o", color="C3" if bad else "C0",
                              ms=5 if bad else 3.5, alpha=0.8)
            N = [p2.kan_params(shape, G) for G in Gs]
            ax.loglog(N, [gmean([stage(r, G)["test_rmse"] for r in kan]) for G in Gs], "-", color="C0",
                      label="single run (geo-mean, all seeds)")
            for R, sty in ((3, "--"),):
                ys = []
                for G in Gs:
                    st = [stage(r, G) for r in kan]
                    tr = np.array([s["train_rmse"] for s in st])
                    b = best_of_R(tr, [s["test_rmse"] for s in st], failed_flags(tr), R)
                    ys.append(b["test_rmse"] if b else np.nan)
                ax.loglog(N, ys, sty, color="C2", label=f"best of {R} restarts (costs {R}x)")
            ax.plot([], [], "o", color="C0", ms=3.5, label="seed OK")
            ax.plot([], [], "x", color="C3", label=f"seed failed (train > {FAIL_FACTOR:.0f}x best)")
            ax.axvline(p2.N_TRAIN, color="gray", ls=":", lw=1)
            ax.set_xlabel("number of parameters N", fontsize=12)
            ax.set_ylabel("test RMSE (sqrt of mean sq.)", fontsize=12)
            ax.set_title(f"{f} {shape}", fontsize=12)
            ax.tick_params(labelsize=11)
            ax.grid(True, which="both", alpha=0.25)
        # One shared legend: in the empty panel if there is one (keeps data points uncovered).
        handles, labels = axes.flat[0].get_legend_handles_labels()
        spare = list(axes.flat[len(items):])
        if spare:
            spare[0].set_visible(True)
            spare[0].axis("off")
            spare[0].legend(handles, labels, loc="center", fontsize=12, frameon=False)
        else:
            axes.flat[0].legend(fontsize=9)
        fig.suptitle("KAN (LBFGS + grid extension): every seed shown, failed fits marked", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "failures_every_seed.png"), dpi=140)
        fig.savefig(os.path.join(fig_dir, "failures_every_seed.svg"))  # vector copy: stays sharp in the report PDF
        plt.close(fig)

    # Matched wall-clock with restart cost charged.
    rows = out["restarts_matched_time"]
    funcs = [f for f, _ in PAIRS if any(r["function"] == f for r in rows)]
    if funcs:
        fig, axes = plt.subplots(1, len(funcs), figsize=(5.5 * len(funcs), 4.2), squeeze=False)
        for ax, f in zip(axes[0], funcs):
            for R, sty in ((1, "-"), (3, "--")):
                rr = [r for r in rows if r["function"] == f and r["restarts_R"] == R]
                for key, col, lab in (("kan_test_rmse", "C0", "KAN"), ("mlp_test_rmse", "C3", "MLP (best config by train)")):
                    pts = [(r["time_budget_s"], r[key]) for r in rr if r.get(key) is not None and np.isfinite(r[key])]
                    if pts:
                        ax.loglog(*zip(*pts), sty + "o", color=col, ms=4,
                                  label=f"{lab}, {'single run' if R == 1 else f'best of {R}, T/{R} each'}")
            ax.set_xlabel("total training budget T (s)  [restarts paid from the same budget]")
            ax.set_ylabel("test RMSE")
            ax.set_title(f"Matched wall-clock incl. restart cost: {f}", fontsize=9)
            ax.legend(fontsize=7)
            ax.grid(True, which="both", alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "restarts_matched_time.png"), dpi=140)
        plt.close(fig)


def aggregate(mode="full", cfg=None):
    sub = ["quick"] if mode == "quick" else []
    res, fig = os.path.join(ROOT, "results", *sub), os.path.join(ROOT, "figures", *sub)
    os.makedirs(fig, exist_ok=True)
    keeps = p2.CONFIG[mode]["grid_keeps_domain"]
    p2_runs, grid_version = p2.pick_grid_version(load_runs(os.path.join(res, "phase2_runs")), keeps)
    p3_runs, _ = p2.pick_grid_version(load_runs(os.path.join(res, "phase3_runs")), keeps)
    if not p2_runs:
        raise RuntimeError("needs Phase 2 results")
    import phase3_fair as p3
    time_points = p3.CONFIG[mode]["time_points"]
    fr = failure_table(p2_runs, p3_runs)
    out = {"what": "Failure rates and restart costs; no run is removed anywhere",
           "failure_rule": f"diverged, or TRAIN RMSE > {FAIL_FACTOR}x best seed's at the same configuration",
           "restart_rule": "best of R = lowest TRAIN RMSE among R seeds; expected value over all C(n,R) subsets; "
                           "cost = R x one run's training time (matched time: T/R per restart)",
           "metric": "RMSE = sqrt(mean sq. error) unless 'median'; x-axis N = parameter count",
           "domain": "[-1,1]^d", "n_train": 1000, "n_test": 1000, "grid_version": grid_version,
           "seeds": sorted({r["seed"] for r in p2_runs}),
           "failure_rates": fr, "failure_summary": failure_summary(fr),
           "restarts_matched_N": restarts_matched_N(p2_runs, p3_runs),
           "restarts_matched_time": restarts_matched_time(p2_runs, time_points),
           "limits": limits_table(p2_runs)}
    with open(os.path.join(res, "failures_restarts.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    write_csv([{**r, "failed_seeds": " ".join(map(str, r["failed_seeds"]))} for r in fr],
              os.path.join(res, "failure_rates.csv"))
    write_md(out, os.path.join(res, "failures_restarts.md"))
    plots(p2_runs, out, fig)
    return out


CONFIG = {"full": {}, "quick": {}}   # so make_figures.py can call aggregate(mode, CONFIG[mode])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    o = aggregate("quick" if a.quick else "full")
    for r in o["failure_summary"]:
        print(f"  {r['family']:34s} {r['function']:9s} failed {r['failed_runs']}/{r['total_runs']} ({r['rate']:.0%})")
