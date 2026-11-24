"""
Rebuild every report figure and table from the SAVED results, in seconds.

    python make_figures.py              rebuild from results/      -> figures/
    python make_figures.py --quick      rebuild from results/quick/ -> figures/quick/

This never trains anything. It exists so the TA (and I) can regenerate every figure
without re-running the experiments, and so a plotting tweak costs seconds instead of
hours. If a phase's results file is missing it is skipped with a clear message rather
than crashing.
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))


def dirs(mode):
    sub = "quick" if mode == "quick" else ""
    results = os.path.join(ROOT, "results", sub) if sub else os.path.join(ROOT, "results")
    figures = os.path.join(ROOT, "figures", sub) if sub else os.path.join(ROOT, "figures")
    os.makedirs(figures, exist_ok=True)
    return results, figures


# ------------------------------------------------------------------ phase 0
def figure_phase0(results, figures):
    """Loss curve from the pykan feasibility run."""
    csv = os.path.join(results, "phase0_loss_curve.csv")
    meta = os.path.join(results, "phase0_feasibility.json")
    if not os.path.exists(csv):
        return None, f"skipped (no {os.path.relpath(csv, ROOT)})"

    df = pd.read_csv(csv)
    rmse = None
    if os.path.exists(meta):
        with open(meta, encoding="utf-8") as f:
            d = json.load(f).get("pykan_demo", {})
        rmse = d.get("test_rmse_mean")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.semilogy(df["step"], df["train_loss_rmse"], label="train", marker="o", ms=3)
    ax.semilogy(df["step"], df["test_loss_rmse"], label="test", marker="s", ms=3)
    ax.set_xlabel("LBFGS step")
    ax.set_ylabel("RMSE (log scale)")
    title = "pykan KAN[2,5,1], grid=5, k=3\n$f(x,y)=\\exp(\\sin(\\pi x)+y^2)$"
    if rmse:
        title += f"\nfinal test RMSE = {rmse:.2e}"
    ax.set_title(title, fontsize=10)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out = os.path.join(figures, "phase0_loss_curve.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out, "ok"


# ------------------------------------------------------------------ tables
def table_runtimes():
    """Markdown runtime table for the README, from measured timings."""
    path = os.path.join(ROOT, "results", "runtimes.json")
    if not os.path.exists(path):
        return None, "skipped (no results/runtimes.json)"
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    if not rows:
        return None, "skipped (runtimes.json is empty)"

    lines = [
        "| mode | phase | what it does | wall-clock | ok | note |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: (r["mode"], r["phase"])):
        secs = r["seconds"]
        pretty = f"{secs:.0f}s" if secs < 90 else f"{secs/60:.1f} min" if secs < 5400 else f"{secs/3600:.1f} h"
        lines.append(
            f"| `--{r['mode']}` | {r['phase']} | {r['label']} | {pretty} | {'yes' if r['ok'] else 'NO'} "
            f"| {r.get('note', '')} |"
        )
    for mode in ("quick", "full"):
        total = sum(r["seconds"] for r in rows if r["mode"] == mode)
        lines.append(f"| `--{mode}` | all | total | {total/60:.1f} min ({total/3600:.1f} h) | | |")
    out = os.path.join(ROOT, "results", "runtimes_table.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out, "ok"


# ------------------------------------------------------------------ phases 1-4
# Each phase script has a function that rebuilds its figures/tables from its saved results
# only (no training); these wrappers call them and report what was written.
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, os.path.join(ROOT, "src"))


def _mode(results):
    return "quick" if os.path.basename(os.path.normpath(results)) == "quick" else "full"


def figure_phase1(results, figures):
    import phase1_kan_scratch as p1
    outs = p1.rebuild_figures(_mode(results))
    return (outs[-1], f"ok ({len(outs)} figures)") if outs else (None, "skipped (no phase 1 results)")


def _aggregate(module_name, results, figures, needs):
    import importlib
    mod = importlib.import_module(module_name)
    mode = _mode(results)
    if not os.path.isdir(os.path.join(results, needs)) or not os.listdir(os.path.join(results, needs)):
        return None, f"skipped (no {os.path.relpath(os.path.join(results, needs), ROOT)})"
    mod.aggregate(mode, mod.CONFIG[mode])
    return results, "ok"


def figure_phase2(results, figures):
    out, status = _aggregate("phase2_scaling", results, figures, "phase2_runs")
    return (os.path.join(results, "phase2_table.md"), status) if out else (None, status)


def figure_phase3(results, figures):
    out, status = _aggregate("phase3_fair", results, figures, "phase3_runs")
    return (os.path.join(results, "phase3_table.md"), status) if out else (None, status)


def figure_phase4(results, figures):
    out, status = _aggregate("phase4_forgetting", results, figures, "phase4_runs")
    return (os.path.join(results, "phase4_forgetting.csv"), status) if out else (None, status)


def table_boundary_fix(results, figures):
    """Before/after the boundary fix (full mode only: needs both grid versions)."""
    if _mode(results) == "quick":
        return None, "skipped (full mode only)"
    import contextlib
    import io
    import boundary_fix_compare as bfc
    with contextlib.redirect_stdout(io.StringIO()):
        bfc.main()
    return os.path.join(results, "boundary_fix_comparison.md"), "ok"


def table_paper_comparison(results, figures):
    """Paper vs my results (reads the files written above; no training)."""
    import contextlib
    import io
    import paper_comparison as pc
    with contextlib.redirect_stdout(io.StringIO()):
        pc.main(_mode(results))
    return os.path.join(results, "paper_comparison.md"), "ok"


BUILDERS = [
    ("phase 0 loss curve", figure_phase0, True),
    ("phase 1 figures", figure_phase1, True),
    ("phase 2 scaling", figure_phase2, True),
    ("phase 3 comparison", figure_phase3, True),
    ("phase 4 forgetting", figure_phase4, True),
    ("boundary fix table", table_boundary_fix, True),
    ("paper vs mine table", table_paper_comparison, True),
    ("runtime table", table_runtimes, False),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="rebuild from results/quick/")
    args = ap.parse_args()
    mode = "quick" if args.quick else "full"
    results, figures = dirs(mode)

    print(f"rebuilding from {os.path.relpath(results, ROOT)}/ -> {os.path.relpath(figures, ROOT)}/\n")
    made = 0
    for label, fn, needs_dirs in BUILDERS:
        out, status = fn(results, figures) if needs_dirs else fn()
        if out:
            print(f"  {label:24s} -> {os.path.relpath(out, ROOT)}")
            made += 1
        else:
            print(f"  {label:24s} {status}")

    print(f"\n{made} output(s) written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
