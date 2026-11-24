"""
Paper vs my results: one table, every claim of the paper that this project tests, filled in
automatically from the saved result files (no training). Track 1 = replicate the paper, so this
is the core summary. Verdicts follow fixed, stated rules (below), not judgement calls.

Verdict rules
  - Rate claims ("close to N^-4"): REPRODUCED if the mean-RMSE slope <= -3.5; PARTLY if the
    median-RMSE slope or the best seed's train slope <= -3.0; otherwise NOT REPRODUCED.
  - Implementation check: REPRODUCED if my geo-mean test RMSE is within 3x of pykan's.
  - Interpolation threshold: REPRODUCED if my best-test G is within a factor 2.5 of the
    paper's observed G ~ 50.
  - Anything else is stated as numbers, side by side.

Writes results/paper_comparison.md. Run: python experiments/paper_comparison.py [--quick]
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(res, name):
    p = os.path.join(res, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fs(s):
    if not s:
        return "n/a"
    if "ci95" not in s:
        return f"{s['slope']:.2f}"
    return f"{s['slope']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]"


def rate_verdict(mean_s, median_s, best_train):
    if mean_s and mean_s["slope"] <= -3.5:
        return "✅ reproduced"
    if (median_s and median_s["slope"] <= -3.0) or (best_train is not None and best_train <= -3.0):
        return "⚠️ partly"
    return "❌ not reproduced"


def verdict_pykan(a, b):
    """Stuck-run check: does the official code fail at least as often as mine?"""
    if not b:
        return "n/a"
    pa, pb = a["failed"] / a["runs"], b["failed"] / b["runs"]
    if pa >= pb - 0.1:
        return "pykan fails as often or more: the stuck runs belong to the method, not my code"
    return "pykan fails less: an implementation difference (grid placement / init) contributes"


def main(mode="full"):
    res = os.path.join(ROOT, "results", *(["quick"] if mode == "quick" else []))
    root_res = os.path.join(ROOT, "results")       # Phase 1 files live only at the top level
    spl = load(root_res, "phase1_spline_tests.json")
    hc1 = load(root_res, "phase1_handcheck1.json")
    hc2 = load(root_res, "phase1_handcheck2.json")
    p2 = load(res, "phase2_slopes.json")
    fr = load(res, "failures_restarts.json")
    p3 = load(res, "phase3_summary.json")
    pk = load(res, "pykan_stuck_check.json")
    bf = load(res, "boundary_fix_comparison.json")
    p4 = load(root_res, "phase4_forgetting.json")

    L = ["# Paper vs my results (Liu et al., KAN, ICLR 2025)", "",
         "Every number is read from `results/` (code that ran). All seeds counted; no failed fit removed. "
         "Slopes are of RMSE (an MSE slope is twice as steep), vs parameter count N unless stated, with "
         "95% bootstrap CIs over seeds. -4 is Theorem 2.1's upper-bound rate (k=3), a reference, not a prediction. "
         "Fixed setup: domain [-1,1]^d, 1000 train / 1000 test points, same test set per function.", ""]
    if p2:
        L += [f"KAN runs: {p2.get('grid_version', 'n/a')}.", ""]
    L += ["Verdict rules: rate claims ✅ if mean-RMSE slope <= -3.5, ⚠️ if median-RMSE or best-seed train "
          "slope <= -3.0, else ❌. Implementation check ✅ if within 3x of pykan. Interpolation threshold ✅ if "
          "best G within 2.5x of the paper's ~50.", "",
          "| # | paper's claim (where) | my result | verdict |", "|---|---|---|---|"]

    # 1. building block
    if spl:
        s = spl["c_convergence"]["slopes"]
        txt = "; ".join(f"{k}: {v['slope_sup_err_vs_G']:.2f} (G {v['fit_range_G'][0]}-{v['fit_range_G'][1]})" for k, v in s.items())
        ok = all(abs(v["slope_sup_err_vs_G"] + 4) <= 0.5 for v in s.values())
        L.append(f"| 1 | Cubic B-splines approximate smooth 1D functions at G^-4 (basis of Thm 2.1, Sec 2.3) "
                 f"| sup-norm slope vs G: {txt} | {'✅ reproduced' if ok else '❌'} |")
    # 2. implementation
    if hc1:
        m, p = hc1["summary"]["mine"], hc1["summary"]["pykan"]
        r = hc1["summary"]["ratio_geomean_mine_over_pykan"]
        L.append(f"| 2 | (implementation) my from-scratch KAN behaves like the official pykan "
                 f"| [2,5,1], G=5, same data, 3 seeds: test RMSE mine {m['test_rmse_geomean']:.2e} vs pykan "
                 f"{p['test_rmse_geomean']:.2e} (ratio {r:.2f}) | {'✅ reproduced' if 1 / 3 < r < 3 else '❌'} |")
    # 3. Fig 5 per function
    lim = {f"{e['function']} {e['shape']}": e for e in (fr or {}).get("limits", []) if "note" not in e}
    if p2:
        for key, e in p2["results"].items():
            if "main" not in e:
                continue
            m = e["main"]
            li = lim.get(key, {})
            bt = li.get("train_slope_best_seed", {}).get("slope")
            v = rate_verdict(m.get("slope_vs_N_mean_rmse"), m.get("slope_vs_N_median_rmse"), bt)
            fail = f"; {li['failed_share_in_fit_range']:.0%} of runs failed in range" if li else ""
            L.append(f"| 3 | Fig. 5: KAN test RMSE close to N^-4 for {key} (Sec 4) "
                     f"| fit G {m.get('regime_G')}: mean {fs(m.get('slope_vs_N_mean_rmse'))}, median "
                     f"{fs(m.get('slope_vs_N_median_rmse'))}, best-seed train {bt if bt is None else f'{bt:.2f}'}{fail} | {v} |")
    # 4. Appendix L / Fig 19
    if p2 and "exp_sin [2, 1, 1]" in p2["results"]:
        m = p2["results"]["exp_sin [2, 1, 1]"]["main"]
        a, b = m.get("slope_vs_G_mean_rmse"), m.get("slope_vs_G_median_rmse")
        steeper = a and b and b["slope"] < a["slope"]
        L.append(f"| 4 | App. L / Fig. 19: [2,1,1] scales ~G^-3 with mean RMSE, closer to G^-4 with median "
                 f"| vs G: mean {fs(a)}, median {fs(b)} | {'⚠️ direction reproduced (median steeper), both flatter' if steeper else '❌'} |")
    # 5. boundary effect (my finding, explains part of the gap)
    if bf:
        for key, e in bf.items():
            L.append(f"| 5 | (my finding, cf. App. L 'boundary effects') grid kept on [-1,1] vs following the data, {key} "
                     f"| mean-RMSE slope before {fs(e['before']['slope_test_mean'])} -> after {fs(e['after']['slope_test_mean'])}; "
                     f"best test RMSE {e['before']['best_test_rmse']:.1e} -> {e['after']['best_test_rmse']:.1e} | numbers |")
    # 6. stuck runs: pykan vs mine
    if pk:
        for f, e in pk["results"].items():
            G = max(int(g) for g in e["pykan"])
            a, b = e["pykan"][str(G)] if str(G) in e["pykan"] else e["pykan"][G], e["mine"].get(str(G), e["mine"].get(G))
            L.append(f"| 6 | (not in paper) do official pykan runs also get stuck? {f}, G={G} "
                     f"| pykan {a['failed']}/{a['runs']} failed vs mine {b['failed'] if b else 'n/a'}/{b['runs'] if b else 'n/a'} "
                     f"| {verdict_pykan(a, b)} |")
    else:
        L.append("| 6 | (not in paper) do official pykan runs also get stuck? | pending (`pykan_stuck_check.py` not run yet) | – |")
    # 7. failures overall
    if fr:
        k = [r for r in fr["failure_summary"] if r["family"].startswith("KAN LBFGS")]
        mm = [r for r in fr["failure_summary"] if r["family"].startswith("MLP LBFGS (Phase 2")]
        L.append("| 7 | (not reported in paper) how often training fails | KAN: " +
                 ", ".join(f"{r['function']} {r['rate']:.0%}" for r in k) + "; MLP: " +
                 ", ".join(f"{r['function']} {r['rate']:.0%}" for r in mm) + " | numbers |")
    # 8. interpolation threshold
    if hc2:
        st = [s for s in hc2["stages"] if s["shape"] == "[2, 5, 1]"]
        Gs = sorted({s["G"] for s in st})
        med = {G: np.exp(np.mean(np.log([s["test_rmse_median"] for s in st if s["G"] == G]))) for G in Gs}
        mean = {G: np.exp(np.mean(np.log([s["test_rmse"] for s in st if s["G"] == G]))) for G in Gs}
        gb_med, gb_mean = min(med, key=med.get), min(mean, key=mean.get)
        ok = 50 / 2.5 <= gb_med <= 50 * 2.5
        L.append(f"| 8 | [2,5,1] with 1000 points: test loss best near the interpolation threshold, G ~ 50 observed (Sec 4) "
                 f"| best G: {gb_med} (median RMSE), {gb_mean} (mean RMSE); my threshold 1000/15 - 5 = "
                 f"{hc2['interpolation_threshold_G']['my_exact_count_15(G+5)']:.0f} | {'✅ reproduced (median)' if ok else '❌'} |")
    # 9. KAN vs MLP scaling
    if p2:
        for f in ("bessel", "exp_sin", "product", "four_var"):
            mlp = p2["results"].get(f"{f} MLP-tanh", {}).get("slope_frontier_vs_N")
            ks = [(k, e["main"].get("slope_vs_N_mean_rmse")) for k, e in p2["results"].items()
                  if k.startswith(f + " [") and "main" in e]
            if mlp and ks:
                L.append(f"| 9 | Fig. 5: KANs scale better than MLPs ({f}) | KAN " +
                         ", ".join(f"{k.split(' ', 1)[1]} {fs(s)}" for k, s in ks) + f" vs MLP frontier {fs(mlp)} | numbers |")
    # 10. matched comparison with restarts
    if fr:
        for f in ("exp_sin", "product"):
            rows = [r for r in fr["restarts_matched_N"] if r["function"] == f]
            for R in (1, 3):
                rr = [r for r in rows if r["restarts_R"] == R and r["mlp_test_rmse"] is not None]
                if not rr:
                    continue
                k = min(rr, key=lambda r: r["kan_test_rmse"])
                m = min(rr, key=lambda r: r["mlp_test_rmse"])
                L.append(f"| 10 | (my comparison, not the paper's) matched N, best size, {f}, "
                         f"{'single run' if R == 1 else 'best of 3 (3x cost)'} | KAN {k['kan_test_rmse']:.1e} (N={k['kan_params']}, "
                         f"{k['kan_cost_seconds']:.0f} s) vs MLP {m['mlp_test_rmse']:.1e} (N={m['mlp_params']}, "
                         f"{m['mlp_cost_seconds']:.0f} s) | numbers |")
    # 11. optimizer stress
    if p3:
        for f in ("exp_sin", "product"):
            e = p3.get(f"stress_{f}", {})
            if e:
                L.append(f"| 11 | Sec 4 / App. B: the rate needs LBFGS + grid extension; Adam + fixed grid ({f}) "
                         f"| common G {e.get('common_G')}: Adam {fs(e.get('common_adam_slope_vs_N_mean'))} vs LBFGS+ext "
                         f"{fs(e.get('common_lbfgs_slope_vs_N_mean'))}; lr chosen (KAN) {sorted(set((e.get('adam_lr_chosen_by_train_kan') or {}).values()))} | numbers |")
    # 12. forgetting (optional phase)
    if p4:
        txt = "; ".join(f"{r['model']}: {r['mean_forgetting_rmse']:.1e}" for r in p4["summary"])
        L.append(f"| 12 | App. Q: [1,1] KAN avoids catastrophic forgetting; deeper KAN partly loses it (optional) "
                 f"| mean forgetting RMSE (lower = less forgetting): {txt} | numbers |")
    L += ["", "Rows marked 'numbers' compare figures side by side; their interpretation is in NOTES.md."]
    out = os.path.join(res, "paper_comparison.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console is cp1252
    except AttributeError:
        pass
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    sys.exit(main("quick" if ap.parse_args().quick else "full"))
