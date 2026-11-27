"""
Standalone PySR feasibility check — kept OUT of phase0_setup.py on purpose.

`import pysr` boots a Julia runtime. On a cold machine juliapkg downloads ~1.3 GB
and then precompiles SymbolicRegression.jl, which on a 2-core / 8 GB laptop takes
tens of minutes. Putting that inside the main Phase 0 script would make it look
like a hang, so PySR gets its own script that you run once, by hand:

    python experiments/check_pysr.py

It writes results/phase0_pysr_check.json, which phase0_setup.py then reads and
folds into the feasibility report. Re-running Phase 0 never re-pays the Julia cost.

The test itself is deliberately tiny: recover y = 2*x0 from 50 points. We only
need to know the backend runs at all. PySR is an optional related-work baseline;
if this fails, the project plan's fallback is pykan's built-in symbolic regression.
"""

import json
import os
import sys
import time

# 2 physical cores on this machine: no worker processes, no thread oversubscription.
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "phase0_pysr_check.json")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    result = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.perf_counter()

    try:
        print("importing pysr (this boots Julia; first run can take 20+ minutes) ...", flush=True)
        import pysr

        result["pysr_version"] = getattr(pysr, "__version__", "unknown")
        print(f"  pysr {result['pysr_version']} imported", flush=True)

        import numpy as np
        from pysr import PySRRegressor

        rng = np.random.default_rng(0)
        X = rng.uniform(-1, 1, size=(50, 1))
        y = 2.0 * X[:, 0]

        print("fitting y = 2*x0 on 50 points ...", flush=True)
        model = PySRRegressor(
            niterations=2,
            binary_operators=["+", "*"],
            unary_operators=[],
            populations=2,
            # Do NOT shrink population_size here: PySR asserts
            # tournament_selection_n < population_size, and its default
            # tournament_selection_n is 15, so population_size=15 fails with
            # "AssertionError: `tournament_selection_n` must be less than
            # `population_size`". Leaving it at the default avoids that.
            progress=False,
            verbosity=0,
            temp_equation_file=True,
            # 2 physical cores: run serial. `procs=0, multithreading=False` is
            # the deprecated spelling of this in PySR >= 1.0.
            parallelism="serial",
            deterministic=True,     # requires serial parallelism
            random_state=0,
        )
        model.fit(X, y)
        result["best_equation"] = str(model.get_best()["equation"])
        result["ok"] = True
        print(f"  recovered: {result['best_equation']}", flush=True)

    except Exception as e:
        import traceback

        traceback.print_exc()
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"
        print("\nPySR backend FAILED. Fallback per the project plan: pykan's symbolic regression.")

    result["seconds"] = round(time.perf_counter() - t0, 1)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {os.path.relpath(OUT, ROOT)}  (ok={result.get('ok')}, {result['seconds']}s)")

    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
