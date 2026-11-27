"""
Phase 1, Step 1 - validate the B-spline building block BEFORE any network is trained.
(Instructor feedback item 3.)

Four checks, (a)-(d) as listed in the project plan:
  (a) partition of unity      - the basis functions sum to 1 everywhere inside the grid
  (b) polynomial reproduction - every polynomial of degree <= k is represented exactly
  (c) convergence rate        - least-squares fits of smooth 1D functions have sup-norm
                                error falling at about G^-(k+1) = G^-4 for cubic splines
  (d) grid extension          - refitting a coarse spline on a finer grid keeps the function

Two ways to run:
  python -m pytest tests/test_splines.py     pass/fail checks
  python tests/test_splines.py               same checks, plus saves
                                             results/phase1_spline_tests.json and
                                             figures/phase1_spline_convergence.png

Everything is in float64 so that "exact" really means "round-off level" (~1e-13).
"""

import json
import os
import sys

import numpy as np
import torch
from scipy.special import j0

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kan_scratch import bspline_basis, fit_spline_coeffs, make_grid, spline_eval  # noqa: E402

DT = torch.float64
SEED = 0
LO, HI = -1.0, 1.0
N_FIT = 10_000      # random fit points, U[-1,1]
N_EVAL = 20_001     # dense evaluation points for the sup-norm (includes both endpoints)
G_LIST = [5, 10, 20, 50, 100]

TARGETS = {
    "sin(pi x)": lambda x: np.sin(np.pi * x),
    "J0(20x)": lambda x: j0(20 * x),
}
# Slope-fit ranges. J0(20x) oscillates (about 6 zeros on each side of 0), so a coarse grid
# cannot resolve it yet; the G^-4 rate is only expected once h is small compared with the
# oscillation. The range is stated up front, not picked after looking at the slope.
FIT_RANGES = {"sin(pi x)": (5, 100), "J0(20x)": (20, 100)}


def dense_x():
    return torch.linspace(LO, HI, N_EVAL, dtype=DT).unsqueeze(1)          # (N_EVAL, 1)


def random_x(n, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    return (LO + (HI - LO) * torch.rand(n, 1, generator=g, dtype=DT))     # (n, 1)


def fit_and_eval(f_np, G, k=3, x_fit=None):
    """Least-squares fit f on G intervals; return the fitted values on the dense grid."""
    x_fit = random_x(N_FIT) if x_fit is None else x_fit
    knots = make_grid(G, k, LO, HI, dtype=DT)
    y = torch.from_numpy(f_np(x_fit.numpy())).unsqueeze(-1)               # (n, 1, 1)
    c = fit_spline_coeffs(x_fit, y, knots, k)
    xe = dense_x()
    return xe, spline_eval(xe, knots, c, k)[:, 0, 0]


def loglog_slope(Gs, errs):
    """Least-squares slope of log(err) vs log(G)."""
    return float(np.polyfit(np.log(Gs), np.log(errs), 1)[0])


# ---------------------------------------------------------------------------
# The four checks, each returning numbers so __main__ can save them
# ---------------------------------------------------------------------------

def check_partition_of_unity():
    out = {}
    xe = dense_x()
    for k in (1, 2, 3):
        for G in (3, 5, 10, 50, 100):
            s = bspline_basis(xe, make_grid(G, k, dtype=DT), k).sum(-1)
            out[f"k={k},G={G}"] = float((s - 1).abs().max())
    return out


def check_polynomial_reproduction(G=5):
    out = {}
    xf, xe = random_x(N_FIT), dense_x()
    for k in (1, 2, 3):
        for q in range(0, k + 2):          # q = k+1 is the negative control: must NOT be exact
            f = lambda x, q=q: x ** q
            _, s = fit_and_eval(f, G, k, xf)
            out[f"k={k},degree={q}"] = float((s - xe[:, 0] ** q).abs().max())
    return out


def check_convergence(k=3):
    rows, slopes = [], {}
    xf, xe = random_x(N_FIT), dense_x()
    for name, f in TARGETS.items():
        truth = torch.from_numpy(f(xe[:, 0].numpy()))
        errs = []
        for G in G_LIST:
            _, s = fit_and_eval(f, G, k, xf)
            err = (s - truth).abs()
            i_max = int(err.argmax())
            errs.append(float(err.max()))
            rows.append({"function": name, "G": G, "n_params": G + k,
                         "sup_err": float(err.max()),
                         "rmse": float(err.pow(2).mean().sqrt()),
                         "x_at_max_err": float(xe[i_max, 0])})
        lo, hi = FIT_RANGES[name]
        sel = [i for i, G in enumerate(G_LIST) if lo <= G <= hi]
        slopes[name] = {
            "fit_range_G": [lo, hi],
            "slope_sup_err_vs_G": loglog_slope([G_LIST[i] for i in sel], [errs[i] for i in sel]),
            "slope_all_G": loglog_slope(G_LIST, errs),
        }
    return rows, slopes


def check_grid_extension(k=3):
    """
    Use the paper's grid schedule (Sec 4: G = 3, 5, 10, 20, 50, 100, ...).
    Start from a random coarse spline, refit it on the next grid by least squares
    (Appendix L, Eq. 18), and measure how much the function changed.

    If the coarse knots are a subset of the fine knots (5->10, 10->20, 50->100), the coarse
    spline lives inside the fine spline space, so the refit should be exact up to round-off.
    Otherwise (3->5, 20->50) the fine space cannot represent it exactly and some small change
    is expected.
    """
    out = []
    g = torch.Generator().manual_seed(SEED)
    xf, xe = random_x(N_FIT), dense_x()
    for G1, G2 in [(3, 5), (5, 10), (10, 20), (20, 50), (50, 100)]:
        k1, k2 = make_grid(G1, k, dtype=DT), make_grid(G2, k, dtype=DT)
        c1 = torch.randn(1, 1, G1 + k, generator=g, dtype=DT)
        y_coarse = spline_eval(xf, k1, c1, k)                      # (n, 1, 1)
        c2 = fit_spline_coeffs(xf, y_coarse, k2, k)
        before = spline_eval(xe, k1, c1, k)[:, 0, 0]
        after = spline_eval(xe, k2, c2, k)[:, 0, 0]
        diff = float((after - before).abs().max())
        out.append({"G_coarse": G1, "G_fine": G2, "nested": G2 % G1 == 0,
                    "sup_diff": diff, "rel_sup_diff": diff / float(before.abs().max())})
    return out


# ---------------------------------------------------------------------------
# pytest entry points
# ---------------------------------------------------------------------------

def test_partition_of_unity():
    for key, err in check_partition_of_unity().items():
        assert err < 1e-12, f"{key}: basis sums deviate from 1 by {err:.2e}"


def test_polynomial_reproduction():
    for key, err in check_polynomial_reproduction().items():
        k, q = (int(s.split("=")[1]) for s in key.split(","))
        if q <= k:
            assert err < 1e-10, f"{key}: degree {q} not reproduced (err {err:.2e})"
        else:
            assert err > 1e-6, f"{key}: degree {q} > k reproduced exactly - test is not discriminating"


def test_convergence_rate():
    _, slopes = check_convergence()
    for name, s in slopes.items():
        assert -4.5 < s["slope_sup_err_vs_G"] < -3.5, f"{name}: slope {s['slope_sup_err_vs_G']:.2f}"


def test_grid_extension():
    for r in check_grid_extension():
        if r["nested"]:
            assert r["sup_diff"] < 1e-10, f"{r['G_coarse']}->{r['G_fine']}: changed by {r['sup_diff']:.2e}"


# ---------------------------------------------------------------------------
# Script mode: run everything and save results + figure
# ---------------------------------------------------------------------------

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pou = check_partition_of_unity()
    poly = check_polynomial_reproduction()
    conv_rows, slopes = check_convergence()
    ext = check_grid_extension()

    result = {
        "what": "Phase 1 Step 1 - B-spline unit tests for src/kan_scratch.py",
        "settings": {"dtype": "float64", "seed": SEED, "domain": [LO, HI],
                     "n_fit_points": N_FIT, "fit_points": "U[-1,1], random",
                     "n_eval_points": N_EVAL, "eval_points": "uniform linspace incl. endpoints",
                     "spline_degree_k": 3, "G_list": G_LIST},
        "metric": "sup-norm error = max |spline - f| over the eval points; x-axis = grid size G "
                  "(1D spline has G + k coefficients)",
        "a_partition_of_unity_max_abs_dev": pou,
        "b_polynomial_reproduction_sup_err_G5": poly,
        "c_convergence": {"rows": conv_rows, "slopes": slopes, "reference_slope": -4},
        "d_grid_extension": ext,
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "phase1_spline_tests.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    plot_from_file()

    print(json.dumps({k: result[k] for k in ("a_partition_of_unity_max_abs_dev",
                                             "b_polynomial_reproduction_sup_err_G5")}, indent=1))
    for r in conv_rows:
        print(f"{r['function']:10s} G={r['G']:4d}  sup={r['sup_err']:.3e}  at x={r['x_at_max_err']:+.4f}")
    print(json.dumps(slopes, indent=1))
    for r in ext:
        print(r)


def plot_from_file():
    """Rebuild figures/phase1_spline_convergence.png from results/phase1_spline_tests.json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = os.path.join(ROOT, "results", "phase1_spline_tests.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        result = json.load(f)
    conv_rows, slopes = result["c_convergence"]["rows"], result["c_convergence"]["slopes"]
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, marker in zip(TARGETS, ("o", "s")):
        Gs = [r["G"] for r in conv_rows if r["function"] == name]
        es = [r["sup_err"] for r in conv_rows if r["function"] == name]
        ax.loglog(Gs, es, marker + "-", label=f"{name}  (slope {slopes[name]['slope_sup_err_vs_G']:.2f}, "
                                              f"G in {slopes[name]['fit_range_G']})")
    Gr = np.array([5, 100], dtype=float)
    ax.loglog(Gr, 0.5 * (Gr / 5) ** -4, "k--", label="reference slope -4")
    ax.set_xlabel("grid size G (number of intervals)")
    ax.set_ylabel("sup-norm error  max|spline - f|")
    ax.set_title("1D cubic least-squares spline fits")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "phase1_spline_convergence.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
