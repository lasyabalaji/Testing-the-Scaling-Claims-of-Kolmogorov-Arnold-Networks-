"""
Phase 0 - Setup and feasibility check.

What this script proves (this is the proposal's feasibility evidence):
  1. pykan actually installs and TRAINS on this laptop, and the loss goes down.
     Target function (paper Sec 2.6 / Appendix G):  f(x,y) = exp(sin(pi*x) + y^2)
     Model: KAN(width=[2,5,1], grid=5, k=3)  <- the paper's running example.
  2. The real dataset for Phase 3 (California housing) downloads and has the
     expected shape (20640 rows, 8 features).
  3. Which optional related-work tools (FastKAN, PySR) are importable.

Outputs:
  figures/phase0_pykan_demo.png     loss curve (train/test) + fit quality
  results/phase0_loss_curve.csv     the numbers behind that plot
  results/phase0_feasibility.txt    versions, dataset shape, tool availability

Why a fixed seed everywhere: the project plan requires deterministic runs so the TA
gets the same numbers we report. SEED is used for torch, numpy, and pykan.
"""

import json
import os
import platform
import sys
import time

# ---------------------------------------------------------------- paths
# All outputs go next to the project root, not next to this file, so the
# script works no matter which directory the TA runs it from.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

# RESULTS/FIGURES depend on the run mode: --quick writes to results/quick/ and
# figures/quick/ so a fast TA run can never overwrite the full-run numbers that
# the report cites. configure_mode() sets them before anything else runs.
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

SEED = 0


def configure_mode(mode="full"):
    """Point the output directories at results/ or results/quick/."""
    global RESULTS, FIGURES
    sub = "quick" if mode == "quick" else ""
    RESULTS = os.path.join(ROOT, "results", sub) if sub else os.path.join(ROOT, "results")
    FIGURES = os.path.join(ROOT, "figures", sub) if sub else os.path.join(ROOT, "figures")
    for d in (RESULTS, FIGURES, DATA):
        os.makedirs(d, exist_ok=True)
    return RESULTS, FIGURES
# Keep the demo small: this laptop has 2 physical cores, so a wide thread pool
# only adds contention. Set before torch does its first parallel op.
os.environ.setdefault("OMP_NUM_THREADS", "2")

import matplotlib

matplotlib.use("Agg")  # no GUI window; we only ever save PNGs
import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seeds(seed=SEED):
    """One place to seed everything, so results repeat exactly."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(False)  # CPU spline ops are already deterministic


# ================================================================ 1. pykan demo
def run_pykan_demo(steps=30):
    """Train the paper's example KAN with pykan and record the loss curve.

    Returns a dict of results, or raises if pykan cannot train.
    """
    from kan import KAN, create_dataset

    set_seeds()

    # The target function. x[:, [0]] keeps the column shape (n,1) that pykan wants.
    def target(x):
        return torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)

    # 1000 train / 1000 test points sampled uniformly from [-1,1]^2.
    # This matches the default recorded in the project plan for the paper's experiments.
    dataset = create_dataset(target, n_var=2, train_num=1000, test_num=1000, device="cpu")

    model = KAN(width=[2, 5, 1], grid=5, k=3, seed=SEED, device="cpu")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    t0 = time.perf_counter()
    # LBFGS is what the paper uses for the toy datasets (Sec 4 / Appendix N).
    history = model.fit(dataset, opt="LBFGS", steps=steps)
    train_seconds = time.perf_counter() - t0

    # pykan reports sqrt(MSE) in `history`. We recompute the test RMSE ourselves
    # from predictions so the headline number is one we control end-to-end.
    model.eval()
    with torch.no_grad():
        pred = model(dataset["test_input"])
        true = dataset["test_label"]
        sq_err = (pred - true) ** 2
        rmse_mean = float(torch.sqrt(sq_err.mean()))
        # The median variant matters later: the paper admits mean-RMSE scales
        # like G^-3 while median gets nearer G^-4 (Appendix L). Start logging it now.
        rmse_median = float(torch.sqrt(sq_err.median()))

    train_curve = [float(v) for v in history["train_loss"]]
    test_curve = [float(v) for v in history["test_loss"]]

    return {
        "shape": [2, 5, 1],
        "grid": 5,
        "k": 3,
        "steps": steps,
        "optimizer": "LBFGS",
        "seed": SEED,
        "n_train": 1000,
        "n_test": 1000,
        "n_params": int(n_params),
        "train_seconds": train_seconds,
        "first_train_loss": train_curve[0],
        "final_train_loss": train_curve[-1],
        "first_test_loss": test_curve[0],
        "final_test_loss": test_curve[-1],
        "test_rmse_mean": rmse_mean,
        "test_rmse_median": rmse_median,
        "loss_decreased": test_curve[-1] < test_curve[0],
        "train_curve": train_curve,
        "test_curve": test_curve,
        "_pred": pred.squeeze().numpy(),
        "_true": true.squeeze().numpy(),
    }


def save_demo_outputs(demo):
    """Write the loss-curve CSV and the two-panel PNG."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "step": np.arange(1, len(demo["train_curve"]) + 1),
            "train_loss_rmse": demo["train_curve"],
            "test_loss_rmse": demo["test_curve"],
        }
    )
    csv_path = os.path.join(RESULTS, "phase0_loss_curve.csv")
    df.to_csv(csv_path, index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Left: does the loss actually go down? (the Phase 0 "done when" condition)
    ax1.semilogy(df["step"], df["train_loss_rmse"], label="train", marker="o", ms=3)
    ax1.semilogy(df["step"], df["test_loss_rmse"], label="test", marker="s", ms=3)
    ax1.set_xlabel("LBFGS step")
    ax1.set_ylabel("RMSE (log scale)")
    ax1.set_title("pykan KAN[2,5,1], grid=5, k=3")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    # Right: predicted vs true on the test set. A tight diagonal means it fit.
    ax2.scatter(demo["_true"], demo["_pred"], s=4, alpha=0.3)
    lo = float(min(demo["_true"].min(), demo["_pred"].min()))
    hi = float(max(demo["_true"].max(), demo["_pred"].max()))
    ax2.plot([lo, hi], [lo, hi], "r--", lw=1, label="perfect")
    ax2.set_xlabel("true  f(x,y)")
    ax2.set_ylabel("predicted")
    ax2.set_title(f"test RMSE = {demo['test_rmse_mean']:.2e}")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle("Phase 0 feasibility: pykan trains on f(x,y) = exp(sin(pi x) + y^2)")
    fig.tight_layout()
    png_path = os.path.join(FIGURES, "phase0_pykan_demo.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return csv_path, png_path


# ========================================================== 2. California housing
def check_california_housing():
    """Download + cache the Phase 3 real dataset and report its shape."""
    from sklearn.datasets import fetch_california_housing

    t0 = time.perf_counter()
    # data_home keeps the cache inside the project so the TA isn't re-downloading
    # into a random home directory.
    bunch = fetch_california_housing(data_home=DATA, download_if_missing=True)
    seconds = time.perf_counter() - t0

    X, y = bunch.data, bunch.target
    # Save a local .npz too, so later phases never need the network at all.
    npz = os.path.join(DATA, "california_housing.npz")
    np.savez_compressed(npz, X=X, y=y, feature_names=np.array(bunch.feature_names))

    return {
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "expected": "20640 rows x 8 features",
        "matches_expected": X.shape == (20640, 8),
        "feature_names": list(bunch.feature_names),
        "target_min": float(y.min()),
        "target_max": float(y.max()),
        "seconds": seconds,
        "cached_npz": npz,
    }


# =============================================================== 3. optional tools
def _installed_version(dist):
    """Version of an installed distribution, or None. Does not import it."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(dist)
    except PackageNotFoundError:
        return None


def check_optional_tools():
    """Report which related-work tools are available. Never fatal, never slow.

    The two torch-based KAN libraries are actually imported and run on a dummy
    input, which is cheap and is the only way to know they really work.

    PySR is deliberately NOT imported here. `import pysr` boots a Julia runtime,
    which on a cold machine downloads ~1.3 GB and precompiles for tens of minutes
    -- that would hang this script for the TA. So we only report that the Python
    package is installed, and read the Julia-backend verdict from the separate
    check written by experiments/check_pysr.py.
    """
    out = {}

    for label, module in [("fastkan", "fastkan"), ("efficient_kan", "efficient_kan")]:
        try:
            mod = __import__(module)
            KANClass = getattr(mod, "FastKAN", None) or getattr(mod, "KAN")
            net = KANClass([2, 5, 1])
            with torch.no_grad():
                shape = tuple(net(torch.randn(4, 2)).shape)
            out[label] = {
                "available": True,
                "version": _installed_version(module.replace("_", "-")) or "unknown",
                "smoke_test": f"forward pass ok, output {shape}",
            }
        except Exception as e:
            out[label] = {"available": False, "error": f"{type(e).__name__}: {e}"}

    # --- PySR: package presence only, plus the cached Julia-backend result
    pysr_version = _installed_version("pysr")
    entry = {
        "available": pysr_version is not None,
        "version": pysr_version or "not installed",
        "note": "Python package only; Julia backend checked by experiments/check_pysr.py",
    }
    cached = os.path.join(ROOT, "results", "phase0_pysr_check.json")
    if os.path.exists(cached):
        try:
            with open(cached, encoding="utf-8") as f:
                entry["julia_backend"] = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            entry["julia_backend"] = {"ok": False, "error": f"unreadable cache: {e}"}
    else:
        entry["julia_backend"] = {"ok": None, "error": "not checked yet (run experiments/check_pysr.py)"}
    out["pysr"] = entry

    return out


# ================================================================== 4. the report
def versions():
    import sklearn

    import matplotlib as mpl
    import pandas as pd
    import scipy

    v = {
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()}",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": mpl.__version__,
        "scikit-learn": sklearn.__version__,
        "torch_num_threads": torch.get_num_threads(),
    }
    try:
        from importlib.metadata import version

        v["pykan"] = version("pykan")
    except Exception as e:
        v["pykan"] = f"unknown ({e})"
    return v


def main(mode="full"):
    configure_mode(mode)
    # Quick mode halves the demo steps. Phase 0 only has to show the loss falls,
    # and the full 30 steps already cost ~16 s on a 2-core laptop.
    steps = 15 if mode == "quick" else 30

    report = {"mode": mode, "versions": versions()}
    status = {}

    print("=" * 70)
    print(f"PHASE 0 - setup / feasibility  [mode={mode}]")
    print("=" * 70)
    for k, val in report["versions"].items():
        print(f"  {k:22s} {val}")

    print(f"\n[1/3] pykan demo: KAN[2,5,1] on exp(sin(pi x) + y^2), {steps} LBFGS steps ...")
    try:
        demo = run_pykan_demo(steps=steps)
        csv_path, png_path = save_demo_outputs(demo)
        demo.pop("_pred"), demo.pop("_true")
        report["pykan_demo"] = demo
        status["pykan_trains"] = demo["loss_decreased"]
        print(f"      params={demo['n_params']}  time={demo['train_seconds']:.1f}s")
        print(f"      test RMSE {demo['first_test_loss']:.4f} -> {demo['final_test_loss']:.6f}")
        print(f"      loss decreased: {demo['loss_decreased']}")
        print(f"      saved {png_path}")
    except Exception as e:
        import traceback

        traceback.print_exc()
        report["pykan_demo"] = {"error": f"{type(e).__name__}: {e}"}
        status["pykan_trains"] = False

    print("\n[2/3] California housing download ...")
    try:
        ch = check_california_housing()
        report["california_housing"] = ch
        status["dataset_ok"] = ch["matches_expected"]
        print(f"      shape = ({ch['n_rows']}, {ch['n_features']})  expected {ch['expected']}")
        print(f"      matches expected: {ch['matches_expected']}  ({ch['seconds']:.1f}s)")
    except Exception as e:
        report["california_housing"] = {"error": f"{type(e).__name__}: {e}"}
        status["dataset_ok"] = False
        print(f"      FAILED: {e}")

    print("\n[3/3] optional related-work tools ...")
    tools = check_optional_tools()
    report["optional_tools"] = tools
    for name, info in tools.items():
        mark = "OK" if info["available"] else "not installed"
        print(f"      {name:16s} {mark}")

    report["status"] = status
    report["phase0_done"] = bool(status.get("pykan_trains") and status.get("dataset_ok"))

    # ---- human-readable feasibility file (the proposal artifact)
    txt = os.path.join(RESULTS, "phase0_feasibility.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("PHASE 0 FEASIBILITY REPORT\n")
        f.write(f"generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"mode: {mode}\n")
        f.write(f"seed: {SEED}\n\n")

        f.write("-- Environment ----------------------------------------------\n")
        for k, val in report["versions"].items():
            f.write(f"  {k:22s} {val}\n")

        f.write("\n-- pykan training check --------------------------------------\n")
        d = report["pykan_demo"]
        if "error" in d:
            f.write(f"  FAILED: {d['error']}\n")
        else:
            f.write(f"  target function     f(x,y) = exp(sin(pi*x) + y^2)\n")
            f.write(f"  model               KAN{d['shape']} grid={d['grid']} k={d['k']}\n")
            f.write(f"  trainable params    {d['n_params']}\n")
            f.write(f"  optimizer / steps   {d['optimizer']} / {d['steps']}\n")
            f.write(f"  train / test points {d['n_train']} / {d['n_test']}  (U[-1,1]^2)\n")
            f.write(f"  wall-clock train    {d['train_seconds']:.1f} s\n")
            f.write(f"  train loss (RMSE)   {d['first_train_loss']:.6f} -> {d['final_train_loss']:.6f}\n")
            f.write(f"  test  loss (RMSE)   {d['first_test_loss']:.6f} -> {d['final_test_loss']:.6f}\n")
            f.write(f"  test RMSE (mean)    {d['test_rmse_mean']:.6e}\n")
            f.write(f"  test RMSE (median)  {d['test_rmse_median']:.6e}\n")
            f.write(f"  LOSS DECREASED      {d['loss_decreased']}\n")

        f.write("\n-- Real dataset (Phase 3) ------------------------------------\n")
        c = report["california_housing"]
        if "error" in c:
            f.write(f"  FAILED: {c['error']}\n")
        else:
            f.write(f"  California housing  {c['n_rows']} rows x {c['n_features']} features\n")
            f.write(f"  expected            {c['expected']}\n")
            f.write(f"  matches expected    {c['matches_expected']}\n")
            f.write(f"  features            {', '.join(c['feature_names'])}\n")
            f.write(f"  target range        [{c['target_min']:.3f}, {c['target_max']:.3f}]\n")
            f.write(f"  cached to           {os.path.relpath(c['cached_npz'], ROOT)}\n")

        f.write("\n-- Optional related-work tools -------------------------------\n")
        f.write("  (optional; not needed by run_all.py)\n")
        for name, info in tools.items():
            if info["available"]:
                f.write(f"  {name:16s} OK (version {info['version']})\n")
                if info.get("smoke_test"):
                    f.write(f"  {'':16s}    {info['smoke_test']}\n")
            else:
                # PySR's entry has no 'error' when the package is simply not installed.
                f.write(f"  {name:16s} NOT INSTALLED - {info.get('error', 'package not installed')}\n")
            jb = info.get("julia_backend")
            if jb is not None:
                if jb.get("ok") is True:
                    f.write(
                        f"  {'':16s}    Julia backend OK in {jb.get('seconds', '?')}s; "
                        f"recovered equation: {jb.get('best_equation', '?')}\n"
                    )
                elif jb.get("ok") is False:
                    f.write(f"  {'':16s}    Julia backend FAILED - {jb.get('error')}\n")
                    f.write(f"  {'':16s}    fallback: pykan's built-in symbolic regression\n")
                else:
                    f.write(f"  {'':16s}    Julia backend NOT CHECKED - {jb.get('error')}\n")

        f.write("\n-- Verdict ---------------------------------------------------\n")
        f.write(f"  pykan trains and loss decreases : {status.get('pykan_trains')}\n")
        f.write(f"  dataset downloaded, shape ok    : {status.get('dataset_ok')}\n")
        f.write(f"  PHASE 0 DONE                    : {report['phase0_done']}\n")

    # ---- machine-readable copy, for make_figures.py later
    with open(os.path.join(RESULTS, "phase0_feasibility.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print(f"PHASE 0 DONE = {report['phase0_done']}")
    print(f"wrote {txt}")
    print("=" * 70)
    return 0 if report["phase0_done"] else 1


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 0 setup / feasibility check")
    ap.add_argument("--quick", action="store_true", help="reduced run, writes to results/quick/")
    args = ap.parse_args()
    sys.exit(main(mode="quick" if args.quick else "full"))
