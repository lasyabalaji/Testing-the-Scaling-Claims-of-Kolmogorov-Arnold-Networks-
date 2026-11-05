"""
Phase 4 (optional) - catastrophic forgetting toy (Appendix Q, Figures 21-22).

Task: 1D regression of 5 Gaussian peaks on [-1,1]. The data around each peak is shown in
turn (5 training phases, left to right); each phase trains only on its own region.
After every phase we measure the error on EVERY region, so we can see whether a model keeps
what it learned on earlier regions ("retention") or overwrites it ("forgetting").

Models:
  KAN [1,1], G=200                      the paper's Figure 21 claim: no forgetting
  KAN [1,1], G=200, no silu base        isolates the spline part (the base silu is global)
  KAN [1,5,5,1], G=200 and G=10         Figure 22: deeper KAN partially loses the effect
  MLP [1,64,64,1] tanh                  the paper's MLP: forgets
  MLP [1,200,1] gauss (exp(-z^2))       ORIGINAL TEST: an MLP with LOCAL activations. The paper
  MLP [1,64,64,1] gauss                 says the effect comes from local activations, not KANs;
                                        if these also avoid forgetting, that supports the caveat.

Settings the paper does not give (recorded in NOTES.md): peak centres -0.8,-0.4,0,0.4,0.8,
width sigma = 0.05, height 1; 1000 random training points split into 5 equal-width regions;
LBFGS 100 steps per phase (pykan fit() default steps); KAN grids FIXED on [-1,1] (no grid
update: updating to the current phase's data range would itself erase earlier regions).

Run:  python experiments/phase4_forgetting.py [--quick] [--aggregate-only]
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from jobs import load_runs, run_jobs           # noqa: E402
from kan_scratch import KAN                    # noqa: E402
from mlp import MLP                            # noqa: E402
from train import fit, set_seeds               # noqa: E402

CENTRES = [-0.8, -0.4, 0.0, 0.4, 0.8]
SIGMA = 0.05
EDGES = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]     # 5 regions, one peak in the middle of each

MODELS = {
    "KAN [1,1] G=200": {"kind": "kan", "widths": [1, 1], "G": 200, "use_base": True},
    "KAN [1,1] G=200 no base": {"kind": "kan", "widths": [1, 1], "G": 200, "use_base": False},
    # Diagnostic added after the first full run: w_s and w_b are single numbers per edge that
    # scale the WHOLE edge function (global, not local). Freezing them at their initial values
    # leaves only the local spline coefficients trainable.
    "KAN [1,1] G=200 scales frozen": {"kind": "kan", "widths": [1, 1], "G": 200, "use_base": True,
                                      "freeze_scales": True},
    "KAN [1,5,5,1] G=200": {"kind": "kan", "widths": [1, 5, 5, 1], "G": 200, "use_base": True},
    "KAN [1,5,5,1] G=10": {"kind": "kan", "widths": [1, 5, 5, 1], "G": 10, "use_base": True},
    "MLP [1,64,64,1] tanh": {"kind": "mlp", "width": 64, "depth": 3, "activation": "tanh"},
    "MLP [1,200,1] gauss (local)": {"kind": "mlp", "width": 200, "depth": 2, "activation": "gauss"},
    "MLP [1,64,64,1] gauss (local)": {"kind": "mlp", "width": 64, "depth": 3, "activation": "gauss"},
}

CONFIG = {
    "full": {"seeds": [0, 1, 2, 3, 4], "steps_per_phase": 100, "models": list(MODELS), "workers": 2},
    "quick": {"seeds": [0], "steps_per_phase": 20,
              "models": ["KAN [1,1] G=200", "KAN [1,5,5,1] G=10", "MLP [1,64,64,1] tanh",
                         "MLP [1,200,1] gauss (local)"], "workers": 2},
}


def target(x):
    return sum(torch.exp(-((x - c) ** 2) / (2 * SIGMA ** 2)) for c in CENTRES)


def make_data():
    g = torch.Generator().manual_seed(0)
    x = 2 * torch.rand(1000, 1, generator=g, dtype=torch.float64) - 1
    xt = torch.linspace(-1, 1, 2001, dtype=torch.float64).unsqueeze(1)
    return x, target(x), xt, target(xt)


def region_of(x):
    r = torch.bucketize(x[:, 0].contiguous(), torch.tensor(EDGES[1:-1], dtype=x.dtype), right=False)
    return r   # 0..4


def job_id(j):
    return f"{j['model'].replace(' ', '_').replace('[', '').replace(']', '').replace(',', '-').replace('=', '').replace('(', '').replace(')', '')}_s{j['seed']}"


def run_job(j):
    spec = MODELS[j["model"]]
    x, y, xt, yt = make_data()
    rx, rt = region_of(x), region_of(xt)
    set_seeds(j["seed"])
    if spec["kind"] == "kan":
        m = KAN(spec["widths"], G=spec["G"], k=3, use_base=spec["use_base"])
        if spec.get("freeze_scales"):
            for layer in m.layers:
                layer.w_s.requires_grad_(False)
                layer.w_b.requires_grad_(False)
    else:
        m = MLP(1, spec["width"], spec["depth"], activation=spec["activation"])
    after, preds = [], []
    for p in range(5):
        sel = rx == p
        data = {"train_x": x[sel], "train_y": y[sel], "test_x": xt, "test_y": yt}
        # grid_update_every=0: KAN grids stay fixed on [-1,1] (see module docstring).
        fit(m, data, j["steps"], opt="lbfgs", grid_update_every=0, log_every=j["steps"])
        with torch.no_grad():
            pt = m(xt)
        err = ((pt - yt) ** 2)[:, 0]
        after.append([float(err[rt == i].mean().sqrt()) for i in range(5)])
        preds.append(pt[::10, 0].tolist())   # every 10th of 2001 points, for the figure
    A = np.array(after)                      # A[p, i] = RMSE on region i after phase p
    forgetting = [A[4, i] - A[i, i] for i in range(4)]
    return {**j, **spec, "n_params": int(sum(q.numel() for q in m.parameters() if q.requires_grad)),
            "rmse_region_after_phase": after, "forgetting_per_region": forgetting,
            "mean_forgetting": float(np.mean(forgetting)),
            "final_rmse_all": float(((m(xt) - yt) ** 2).mean().sqrt().detach()),
            "final_rmse_seen_regions_when_learned": float(np.mean([A[i, i] for i in range(5)])),
            "pred_x": xt[::10, 0].tolist(), "pred_after_phase": preds,
            "metric": "RMSE on each region's test points (2001-point grid on [-1,1])",
            "settings": {"centres": CENTRES, "sigma": SIGMA, "regions": EDGES, "optimizer": "LBFGS lr=1",
                         "steps_per_phase": j["steps"], "n_train": 1000, "grid": "fixed on [-1,1]"}}


def aggregate(mode, cfg):
    sub = ["quick"] if mode == "quick" else []
    res, fig_dir = os.path.join(ROOT, "results", *sub), os.path.join(ROOT, "figures", *sub)
    runs = load_runs(os.path.join(res, "phase4_runs"))
    rows = []
    for name in cfg["models"]:
        rs = [r for r in runs if r["model"] == name]
        if not rs:
            continue
        mf = [r["mean_forgetting"] for r in rs]
        rows.append({"model": name, "n_params": rs[0]["n_params"], "n_seeds": len(rs),
                     "mean_forgetting_rmse": float(np.mean(mf)), "std": float(np.std(mf)),
                     "rmse_when_learned": float(np.mean([r["final_rmse_seen_regions_when_learned"] for r in rs])),
                     "final_rmse_all_regions": float(np.mean([r["final_rmse_all"] for r in rs])),
                     "final_rmse_region0": float(np.mean([r["rmse_region_after_phase"][4][0] for r in rs]))})
    with open(os.path.join(res, "phase4_forgetting.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(res, "phase4_forgetting.json"), "w", encoding="utf-8") as f:
        json.dump({"what": "Phase 4: catastrophic forgetting toy (Appendix Q)",
                   "definition": "forgetting of region i = RMSE_i after phase 5 - RMSE_i right after phase i; "
                                 "mean over regions 1-4; 0 = nothing forgotten",
                   "settings": cfg, "summary": rows}, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["model"] for r in rows]
    xt = torch.linspace(-1, 1, 2001, dtype=torch.float64)
    fig, axes = plt.subplots(len(names) + 1, 5, figsize=(14, 1.7 * (len(names) + 1)), sharex=True, squeeze=False)
    x, y, _, _ = make_data()
    rx = region_of(x)
    for p in range(5):
        ax = axes[0, p]
        ax.plot(xt, target(xt.unsqueeze(1))[:, 0], color="lightgray", lw=1)
        ax.plot(x[rx == p, 0], y[rx == p, 0], ".", ms=2, color="k")
        ax.set_title(f"phase {p + 1}", fontsize=8)
        if p == 0:
            ax.set_ylabel("data", fontsize=7)
        for i, name in enumerate(names, 1):
            r = next(r for r in runs if r["model"] == name and r["seed"] == min(cfg["seeds"]))
            ax = axes[i, p]
            ax.plot(xt, target(xt.unsqueeze(1))[:, 0], color="lightgray", lw=1)
            ax.plot(r["pred_x"], r["pred_after_phase"][p], lw=1.2)
            ax.set_ylim(-0.5, 1.5)
            if p == 0:
                ax.set_ylabel(name, fontsize=6)
    fig.suptitle(f"Phase 4: predictions after each training phase (seed {min(cfg['seeds'])}); gray = target", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "phase4_forgetting.png"), dpi=130)
    plt.close(fig)
    return rows


def main(mode="full", aggregate_only=False):
    cfg = CONFIG[mode]
    sub = ["quick"] if mode == "quick" else []
    runs_dir = os.path.join(ROOT, "results", *sub, "phase4_runs")
    os.makedirs(os.path.join(ROOT, "figures", *sub), exist_ok=True)
    if not aggregate_only:
        jobs = [{"model": m, "seed": s, "steps": cfg["steps_per_phase"]} for m in cfg["models"] for s in cfg["seeds"]]
        run_jobs(jobs, runs_dir, "phase4_forgetting", "run_job", job_id, cfg["workers"],
                 fresh=(mode == "quick"))
    for r in aggregate(mode, cfg):
        print(f"  {r['model']:32s} mean forgetting (RMSE increase) {r['mean_forgetting_rmse']:+.3f}  "
              f"RMSE when learned {r['rmse_when_learned']:.2e}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    sys.exit(main("quick" if a.quick else "full", a.aggregate_only))
