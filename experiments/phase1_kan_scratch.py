"""
Phase 1 - my from-scratch KAN (src/kan_scratch.py) checked against ground truths.

  Hand-check 1  my KAN vs. the official pykan: same shape [2,5,1], G=5, k=3, same data,
                same seeds, same optimizer settings, on f(x,y) = exp(sin(pi x) + y^2).
  Hand-check 2  interpolation threshold (Appendix L, Figure 19): [2,5,1] and [2,1,1] KANs
                trained with grid extension G = 3, 5, 10, ..., 200 LBFGS steps per grid.
                Paper: [2,5,1] has ~15G parameters, so test RMSE should bottom out near
                G = 1000/15 ~ 67; the paper observed G ~ 50.
  Ablation      with vs. without the silu base b(x) (Appendix G says it matters a lot).

Run:  python experiments/phase1_kan_scratch.py [--quick] [--part hc1|hc2|ablation]
      (or through run_all.py). The spline unit tests (Step 1) are in tests/test_splines.py.

pykan is imported ONLY here, as the reference - never inside src/.
"""

import argparse
import csv
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")   # silence pykan's per-step progress bar

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from functions import make_dataset          # noqa: E402
from kan_scratch import KAN                 # noqa: E402
from train import evaluate, fit, fit_with_grid_extension, rmse, rmse_median, set_seeds  # noqa: E402

torch.set_default_dtype(torch.float64)      # so pykan also runs in float64, like my KAN

CONFIG = {
    "quick": {"hc1_steps": 20, "hc1_seeds": [0], "hc2_grids": [3, 5, 10, 20, 50, 100],
              "hc2_steps": 15, "hc2_seeds": [0], "abl_steps": 20},
    "full": {"hc1_steps": 200, "hc1_seeds": [0, 1, 2],
             "hc2_grids": [3, 5, 10, 20, 50, 100, 200, 500, 1000],
             # One seed, like the paper's Figure 19. The [2,1,1] curve is re-run with 5 seeds in
             # Phase 2 (exp_sin), so the seed spread of the threshold shows up there.
             "hc2_steps": 200, "hc2_seeds": [0], "abl_steps": 200},
}
FUNC = "exp_sin"
COMMON = {"function": "exp(sin(pi x) + y^2)", "domain": "[-1,1]^2, inputs sampled U[-1,1] at random",
          "n_train": 1000, "n_test": 1000, "train_seed": 0, "test_seed": 1, "dtype": "float64",
          "optimizer": "LBFGS(lr=1, history_size=10, strong_wolfe, max_iter=20 per step)",
          "grid_update": "every 5 steps during the first 50 steps of each stage (pykan fit() default)",
          "metric": "RMSE; *_rmse = sqrt(mean sq. error), *_rmse_median = sqrt(median sq. error)"}

RESULTS = FIGURES = None


def configure_mode(mode):
    global RESULTS, FIGURES
    sub = ["quick"] if mode == "quick" else []
    RESULTS = os.path.join(ROOT, "results", *sub)
    FIGURES = os.path.join(ROOT, "figures", *sub)
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)


def save_json(obj, name):
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def save_csv(rows, name):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(RESULTS, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------------
# Hand-check 1: my KAN vs pykan
# ---------------------------------------------------------------------------

def train_pykan(data, steps, seed):
    from kan import KAN as PyKAN
    m = PyKAN(width=[2, 5, 1], grid=5, k=3, seed=seed, auto_save=False)
    m.speed()   # switch off the symbolic branch (the project plan: needed for a fair timing)
    ds = {"train_input": data["train_x"], "train_label": data["train_y"],
          "test_input": data["test_x"], "test_label": data["test_y"]}
    t = time.perf_counter()
    res = m.fit(ds, opt="LBFGS", steps=steps, log=steps)   # default grid-update schedule
    seconds = time.perf_counter() - t
    # pykan's fit() logs RMSE (sqrt of the MSE) per step.
    curve = [{"step": i + 1, "train_rmse": float(a), "test_rmse": float(b)}
             for i, (a, b) in enumerate(zip(res["train_loss"], res["test_loss"]))]
    return m, curve, seconds


@torch.no_grad()
def pykan_edges(m, x):
    """Per-edge outputs of pykan's [2,5,1] model, in my layout: list of (inputs, phi (n,in,out))."""
    m(x)
    out = []
    for l in range(len(m.act_fun)):
        _, _, post, _ = m.act_fun[l](m.acts[l])       # post: (n, out, in)
        out.append((m.acts[l], post.permute(0, 2, 1)))
    return out


@torch.no_grad()
def my_edges(m, x):
    ins = m.layer_inputs(x)
    return [(xi, layer.edge_outputs(xi)) for xi, layer in zip(ins, m.layers)]


def match_hidden_nodes(e_mine, e_py):
    """
    KANs are not unique: hidden nodes can be permuted (and reparametrised), so node j of my
    model need not correspond to node j of pykan's. Match them by how similar each node's
    contribution to the output, phi_{j->out}(h_j), is over the test inputs (Hungarian
    assignment on |correlation|). That contribution is a function of (x, y) alone, so it is
    comparable between the two models.
    """
    from scipy.optimize import linear_sum_assignment
    a = e_mine[1][1][:, :, 0].numpy()
    b = e_py[1][1][:, :, 0].numpy()
    c = np.corrcoef(a.T, b.T)[: a.shape[1], a.shape[1]:]
    c = np.nan_to_num(c)
    rows, cols = linear_sum_assignment(-np.abs(c))
    return cols, c[rows, cols]


def save_edges(e_mine, e_py, perm, corr, seed):
    """Save sampled edge functions (every 4th test point) so the figure can be rebuilt later."""
    def pack(e):
        return {"l0_x": e[0][0][::4].tolist(), "l0_phi": e[0][1][::4].tolist(),
                "l1_x": e[1][0][::4].tolist(), "l1_phi": e[1][1][::4].tolist()}
    save_json({"what": "edge functions phi(x) of both [2,5,1] models on test inputs (every 4th point)",
               "seed": seed, "hidden_node_match": [int(p) for p in perm],
               "hidden_node_abs_corr": [abs(float(c)) for c in corr],
               "mine": pack(e_mine), "pykan": pack(e_py)}, "phase1_handcheck1_edges.json")


def plot_edges():
    """Rebuild the edge-function figure from results/.../phase1_handcheck1_edges.json."""
    path = os.path.join(RESULTS, "phase1_handcheck1_edges.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    em = {k: np.array(v) for k, v in d["mine"].items()}
    ep = {k: np.array(v) for k, v in d["pykan"].items()}
    perm, corr = d["hidden_node_match"], d["hidden_node_abs_corr"]
    plt = plt_()
    H = em["l0_phi"].shape[2]
    fig, axes = plt.subplots(3, H, figsize=(2.6 * H, 7.2), squeeze=False)
    labels = ["x -> h", "y -> h", "h -> out"]
    for j in range(H):
        jp = perm[j]
        for r in range(3):
            ax = axes[r, j]
            if r < 2:
                specs = [(em["l0_x"][:, r], em["l0_phi"][:, r, j]), (ep["l0_x"][:, r], ep["l0_phi"][:, r, jp])]
            else:
                specs = [(em["l1_x"][:, j], em["l1_phi"][:, j, 0]), (ep["l1_x"][:, jp], ep["l1_phi"][:, jp, 0])]
            for (xx, yy), lab, sty in zip(specs, ("mine", "pykan"), ("-", "--")):
                o = np.argsort(xx)
                ax.plot(xx[o], yy[o], sty, lw=1.6, label=lab)
            ax.set_title(f"{labels[r]}  (my h{j+1} / pykan h{jp+1})" if r == 0 else labels[r], fontsize=8)
            ax.tick_params(labelsize=7)
        axes[2, j].set_xlabel(f"|corr| of output contribution = {corr[j]:.3f}", fontsize=7)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Hand-check 1: learned edge functions, [2,5,1] KAN, G=5, seed {d['seed']} "
                 "(hidden nodes matched between models)", fontsize=10)
    fig.tight_layout()
    out = os.path.join(FIGURES, "phase1_handcheck1_edges.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def hand_check_1(cfg):
    data = make_dataset(FUNC)
    steps, rows, curves = cfg["hc1_steps"], [], {}
    for seed in cfg["hc1_seeds"]:
        set_seeds(seed)
        mine = KAN([2, 5, 1], G=5, k=3)
        h = fit(mine, data, steps)
        r_mine = evaluate(mine, data)
        rows.append({"model": "mine", "seed": seed, "n_params": mine.n_params(),
                     "train_seconds": round(h[-1]["seconds"], 2), **r_mine})

        set_seeds(seed)
        py, curve, sec = train_pykan(data, steps, seed)
        with torch.no_grad():
            p_tr, p_te = py(data["train_x"]), py(data["test_x"])
        r_py = {"train_rmse": rmse(p_tr, data["train_y"]), "test_rmse": rmse(p_te, data["test_y"]),
                "test_rmse_median": rmse_median(p_te, data["test_y"])}
        n_py = sum(p.numel() for p in py.parameters() if p.requires_grad)
        rows.append({"model": "pykan", "seed": seed, "n_params": n_py,
                     "train_seconds": round(sec, 2), **r_py})
        print(f"  seed {seed}: mine test RMSE {r_mine['test_rmse']:.3e}  |  pykan {r_py['test_rmse']:.3e}")

        if seed == cfg["hc1_seeds"][0]:
            curves = {"mine": h, "pykan": curve}
            e_m, e_p = my_edges(mine, data["test_x"]), pykan_edges(py, data["test_x"])
            perm, corr = match_hidden_nodes(e_m, e_p)
            save_edges(e_m, e_p, perm, corr, seed)
            # Same-input check of the whole network: how different are the two learned functions?
            with torch.no_grad():
                diff = mine(data["test_x"]) - py(data["test_x"])
            model_gap = {"rmse_between_models_on_test": float(diff.pow(2).mean().sqrt()),
                         "max_abs_between_models_on_test": float(diff.abs().max()),
                         "hidden_node_match": [int(p) for p in perm],
                         "hidden_node_abs_corr": [round(abs(float(c)), 4) for c in corr]}

    summary = {}
    for name in ("mine", "pykan"):
        v = np.array([r["test_rmse"] for r in rows if r["model"] == name])
        t = np.array([r["train_seconds"] for r in rows if r["model"] == name])
        summary[name] = {"test_rmse_mean": float(v.mean()), "test_rmse_std": float(v.std(ddof=0)),
                         "test_rmse_geomean": float(np.exp(np.log(v).mean())),
                         "train_seconds_mean": float(t.mean())}
    summary["ratio_geomean_mine_over_pykan"] = summary["mine"]["test_rmse_geomean"] / summary["pykan"]["test_rmse_geomean"]
    save_json({"what": "Hand-check 1: my KAN vs pykan", "settings": {**COMMON, "shape": [2, 5, 1], "G": 5,
               "k": 3, "steps": steps, "seeds": cfg["hc1_seeds"],
               "pykan": "pykan 0.2.8 defaults (noise_scale=0.3, grid_eps=0.02), model.speed(), model.fit()",
               "mine": "src/kan_scratch.py, init per Appendix I (w_s=1, c~N(0,0.1^2), w_b Xavier)",
               "n_params_note": "trainable tensors counted; pykan's count includes its symbolic-branch affine params"},
               "runs": rows, "summary": summary, "seed0_model_gap": model_gap},
              "phase1_handcheck1.json")
    save_csv([{"model": k, **r} for k, c in curves.items() for r in c], "phase1_handcheck1_curves.csv")
    plot_hc1_curves()
    plot_edges()
    return summary


def load_csv(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return [{k: (float(v) if k not in ("model", "shape", "variant", "stopped") and v not in ("", "True", "False")
                     else v) for k, v in r.items()} for r in csv.DictReader(f)]


def plot_hc1_curves():
    rows = load_csv("phase1_handcheck1_curves.csv")
    if rows is None:
        return None
    plt = plt_()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, sty in (("mine", "-"), ("pykan", "--")):
        c = [r for r in rows if r["model"] == name]
        ax.semilogy([r["step"] for r in c], [r["train_rmse"] for r in c], sty, label=f"{name} train")
        ax.semilogy([r["step"] for r in c], [r["test_rmse"] for r in c], sty, label=f"{name} test")
    ax.set_xlabel("LBFGS step")
    ax.set_ylabel("RMSE (sqrt of mean squared error)")
    ax.set_title("Hand-check 1: [2,5,1] KAN, G=5, first seed")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIGURES, "phase1_handcheck1_curves.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Hand-check 2: interpolation threshold
# ---------------------------------------------------------------------------

def hand_check_2(cfg):
    data = make_dataset(FUNC)
    grids, steps = cfg["hc2_grids"], cfg["hc2_steps"]
    stage_rows, curve_rows = [], []
    for shape in ([2, 5, 1], [2, 1, 1]):
        for seed in cfg["hc2_seeds"]:
            set_seeds(seed)
            m = KAN(shape, G=grids[0], k=3)
            t = time.perf_counter()
            h = fit_with_grid_extension(m, data, grids, steps)
            print(f"  {shape} seed {seed}: {time.perf_counter() - t:.0f}s")
            for r in h:
                curve_rows.append({"shape": str(shape), "seed": seed, **r})
            for i, G in enumerate(grids):
                end = [r for r in h if r["step"] == (i + 1) * steps]
                if not end:
                    break
                e = m.n_edges()
                stage_rows.append({"shape": str(shape), "seed": seed, "G": G,
                                   "n_params_mine": e * (G + 3 + 2), "paper_count_EG": e * G,
                                   **{k: end[0][k] for k in ("train_rmse", "test_rmse", "test_rmse_median", "seconds")}})

    # Where does test RMSE bottom out? (per shape, using the mean over seeds at each G)
    best = {}
    for shape in ("[2, 5, 1]", "[2, 1, 1]"):
        by_G = {}
        for r in stage_rows:
            if r["shape"] == shape:
                by_G.setdefault(r["G"], []).append(r["test_rmse"])
        mean_by_G = {G: float(np.mean(v)) for G, v in by_G.items()}
        G_best = min(mean_by_G, key=mean_by_G.get)
        best[shape] = {"G_best_test_rmse": G_best, "test_rmse_at_best": mean_by_G[G_best],
                       "mean_test_rmse_by_G": mean_by_G}
    E = 15
    threshold = {"paper_formula_15G": 1000 / E, "my_exact_count_15(G+5)": 1000 / E - 5,
                 "paper_observed": 50}
    save_json({"what": "Hand-check 2: interpolation threshold", "settings": {**COMMON, "shapes": ["[2,5,1]", "[2,1,1]"],
               "k": 3, "G_schedule": grids, "steps_per_grid": steps, "seeds": cfg["hc2_seeds"],
               "x_axis": "grid size G", "param_count_formula": "E*(G+k+2), E = number of edges (15 for [2,5,1], 3 for [2,1,1])"},
               "stages": stage_rows, "best": best, "interpolation_threshold_G": threshold},
              "phase1_handcheck2.json")
    save_csv(stage_rows, "phase1_handcheck2_stages.csv")
    save_csv(curve_rows, "phase1_handcheck2_curves.csv")
    plot_hc2()
    return best


def plot_hc2():
    path = os.path.join(RESULTS, "phase1_handcheck2.json")
    curve_rows = load_csv("phase1_handcheck2_curves.csv")
    if not os.path.exists(path) or curve_rows is None:
        return None
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    grids, steps = d["settings"]["G_schedule"], d["settings"]["steps_per_grid"]
    seeds = d["settings"]["seeds"]
    stage_rows, threshold = d["stages"], d["interpolation_threshold_G"]
    best = {s: {**b, "mean_test_rmse_by_G": {int(G): v for G, v in b["mean_test_rmse_by_G"].items()}}
            for s, b in d["best"].items()}
    plt = plt_()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.3))
    seed0 = seeds[0]
    for ax, shape in zip(axes[:2], ("[2, 5, 1]", "[2, 1, 1]")):
        c = [r for r in curve_rows if r["shape"] == shape and r["seed"] == seed0]
        ax.semilogy([r["step"] for r in c], [r["train_rmse"] for r in c], label="train")
        ax.semilogy([r["step"] for r in c], [r["test_rmse"] for r in c], label="test")
        for i, G in enumerate(grids):
            ax.axvline(i * steps, color="gray", lw=0.5)
            ax.text(i * steps + 3, 0.97, f"G={G}", transform=ax.get_xaxis_transform(),
                    fontsize=6, rotation=90, va="top")
        ax.set_xlabel("LBFGS step")
        ax.set_ylabel("RMSE (sqrt of mean sq.)")
        ax.set_title(f"KAN {shape}, seed {seed0}, grid extension every {steps} steps", fontsize=9)
        ax.legend(fontsize=8)
    ax = axes[2]
    for shape, mk in (("[2, 5, 1]", "o"), ("[2, 1, 1]", "s")):
        Gs = sorted(best[shape]["mean_test_rmse_by_G"])
        ax.loglog(Gs, [best[shape]["mean_test_rmse_by_G"][G] for G in Gs], mk + "-", label=f"{shape} test")
        tr, med = {}, {}
        for r in stage_rows:
            if r["shape"] == shape:
                tr.setdefault(r["G"], []).append(r["train_rmse"])
                med.setdefault(r["G"], []).append(r["test_rmse_median"])
        ax.loglog(Gs, [np.mean(tr[G]) for G in Gs], mk + ":", alpha=0.6, label=f"{shape} train")
        # Median-based test RMSE ignores the few edge points that dominate the mean
        # (boundary effect), so it shows where the bulk of the test set is best.
        ax.loglog(Gs, [np.mean(med[G]) for G in Gs], mk + "--", alpha=0.8, mfc="none",
                  label=f"{shape} test (median)")
    ax.axvline(threshold["paper_formula_15G"], color="k", ls="--", lw=1, label="1000/15 = 67 (paper's estimate)")
    ax.axvline(threshold["my_exact_count_15(G+5)"], color="k", ls=":", lw=1, label="15(G+5) = 1000 -> G = 62")
    ax.axvline(50, color="r", ls="--", lw=1, label="paper observed G ~ 50")
    ax.set_xlabel("grid size G")
    ax.set_ylabel(f"RMSE at end of each stage (mean over {len(seeds)} seed(s))")
    ax.set_title("Interpolation threshold, [2,5,1] vs [2,1,1]", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIGURES, "phase1_handcheck2_threshold.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Ablation: with vs without the silu base
# ---------------------------------------------------------------------------

def ablation(cfg):
    data = make_dataset(FUNC)
    out, curves = {}, {}
    for use_base in (True, False):
        set_seeds(0)
        m = KAN([2, 5, 1], G=5, k=3, use_base=use_base)
        h = fit(m, data, cfg["abl_steps"])
        key = "with_base" if use_base else "without_base"
        out[key] = {"n_params": m.n_params(), **evaluate(m, data), "train_seconds": h[-1]["seconds"]}
        curves[key] = h
        print(f"  {key}: test RMSE {out[key]['test_rmse']:.3e}")
    save_json({"what": "Ablation: silu base b(x) on/off (Appendix G)",
               "settings": {**COMMON, "shape": [2, 5, 1], "G": 5, "k": 3, "steps": cfg["abl_steps"], "seed": 0},
               "results": out}, "phase1_base_ablation.json")
    save_csv([{"variant": k, **r} for k, c in curves.items() for r in c], "phase1_base_ablation_curves.csv")
    plot_ablation()
    return out


def plot_ablation():
    rows = load_csv("phase1_base_ablation_curves.csv")
    if rows is None:
        return None
    plt = plt_()
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in ("with_base", "without_base"):
        c = [r for r in rows if r["variant"] == k]
        ax.semilogy([r["step"] for r in c], [r["test_rmse"] for r in c], label=f"{k} (test)")
    ax.set_xlabel("LBFGS step")
    ax.set_ylabel("test RMSE (sqrt of mean sq.)")
    ax.set_title("Ablation: silu base on/off, [2,5,1], G=5, seed 0")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIGURES, "phase1_base_ablation.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def rebuild_figures(mode):
    """Used by make_figures.py: every Phase 1 figure from saved files, no training."""
    configure_mode(mode)
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import test_splines
    outs = [test_splines.plot_from_file(), plot_hc1_curves(), plot_edges(), plot_hc2(), plot_ablation()]
    return [o for o in outs if o]


def unit_tests(cfg):
    """Step 1 first: the spline and layer tests must pass before any network result counts.
    Also re-saves results/phase1_spline_tests.json and its figure (cheap, deterministic)."""
    import pytest
    rc = pytest.main(["-q", os.path.join(ROOT, "tests")])
    if rc != 0:
        raise RuntimeError(f"unit tests failed (pytest exit code {rc})")
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import test_splines
    test_splines.main()


PARTS = {"tests": unit_tests, "hc1": hand_check_1, "hc2": hand_check_2, "ablation": ablation}


def main(mode="full", parts=None):
    configure_mode(mode)
    cfg = CONFIG[mode]
    for name in parts or PARTS:
        print(f"\n--- {name} [{mode}] ---")
        t = time.perf_counter()
        PARTS[name](cfg)
        print(f"--- {name} done in {time.perf_counter() - t:.0f}s")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--part", choices=list(PARTS), action="append")
    a = ap.parse_args()
    sys.exit(main("quick" if a.quick else "full", a.part))
