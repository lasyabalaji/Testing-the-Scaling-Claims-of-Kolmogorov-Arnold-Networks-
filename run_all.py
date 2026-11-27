"""
Single entry point for the whole project.

    python run_all.py --quick     reduced run of every finished phase; target < 10 min on a
                                  laptop CPU. Writes to results/quick/ and figures/quick/.
    python run_all.py --full      the complete experiments behind the report's numbers.
                                  Writes to results/ and figures/.
    python run_all.py --quick --phase 0    run just one phase.
    python run_all.py --list      show which phases are wired up.

Quick and full write to different directories on purpose, so a fast TA run can
never overwrite the full-run numbers the report cites.

Wall-clock time for every phase is appended to results/runtimes.json; the README's
"How to run" table is built from that file, so the times quoted there are measured,
not estimated.
"""

import argparse
import importlib
import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
# experiments/ holds one module per phase; make them importable by name.
sys.path.insert(0, os.path.join(ROOT, "experiments"))

# Phase registry. Add a phase here once its script exposes main(mode) and
# returns 0 on success. Keep the ordering: later phases reuse earlier outputs.
PHASES = [
    (0, "setup / feasibility", "phase0_setup"),
    (1, "KAN from scratch + hand-checks", "phase1_kan_scratch"),
    (2, "scaling reproduction",           "phase2_scaling"),
    (3, "matched comparison + Adam stress", "phase3_fair"),
    (4, "catastrophic forgetting",        "phase4_forgetting"),
    (6, "official pykan failure-rate check", "pykan_stuck_check"),   # post-checkpoint ground truth
    (7, "pykan with a uniform grid (product)", "pykan_grid_check"),  # needs phase 6's runs
]


def record_runtime(mode, phase, label, seconds, ok):
    """Append one timing row to results/runtimes.json."""
    path = os.path.join(ROOT, "results", "runtimes.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                rows = json.load(f)
        except (json.JSONDecodeError, OSError):
            rows = []  # corrupt or unreadable: start a fresh log rather than crash a long run
    rows = [r for r in rows if not (r.get("mode") == mode and r.get("phase") == phase)]
    rows.append(
        {
            "mode": mode,
            "phase": phase,
            "label": label,
            "seconds": round(seconds, 1),
            "ok": ok,
            "machine": f"{platform.system()} {platform.machine()}",
            "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    rows.sort(key=lambda r: (r["mode"], r["phase"]))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def run_phase(phase, label, module_name, mode):
    print("\n" + "#" * 70)
    print(f"# PHASE {phase} - {label}   [mode={mode}]")
    print("#" * 70)

    t0 = time.perf_counter()
    try:
        mod = importlib.import_module(module_name)
        rc = mod.main(mode=mode)
        ok = rc == 0
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"\n!! PHASE {phase} FAILED: {type(e).__name__}: {e}")
        ok = False
    seconds = time.perf_counter() - t0

    record_runtime(mode, phase, label, seconds, ok)
    print(f"\n-> phase {phase} {'OK' if ok else 'FAILED'} in {seconds:.1f}s")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", help="reduced run, target < 10 min")
    g.add_argument("--full", action="store_true", help="complete experiments")
    ap.add_argument("--phase", type=int, default=None, help="run only this phase number")
    ap.add_argument("--list", action="store_true", help="list wired-up phases and exit")
    args = ap.parse_args()

    if args.list:
        print("Wired-up phases:")
        for p, label, mod in PHASES:
            print(f"  {p}  {label:36s} ({mod}.py)")
        return 0

    if not args.quick and not args.full:
        ap.error("pick one of --quick or --full")
    mode = "quick" if args.quick else "full"

    selected = [p for p in PHASES if args.phase is None or p[0] == args.phase]
    if not selected:
        ap.error(f"phase {args.phase} is not wired up yet; try --list")

    t0 = time.perf_counter()
    results = [(p, label, run_phase(p, label, mod, mode)) for p, label, mod in selected]
    total = time.perf_counter() - t0

    print("\n" + "=" * 70)
    print(f"SUMMARY  [mode={mode}]")
    print("=" * 70)
    for p, label, ok in results:
        print(f"  phase {p}  {label:36s} {'OK' if ok else 'FAILED'}")
    print(f"\n  total wall-clock: {total:.1f}s ({total/60:.1f} min)")
    if mode == "quick":
        budget = 600
        verdict = "within" if total < budget else "OVER"
        print(f"  quick-mode budget: {budget}s -> {verdict} budget")
    print(f"  timings appended to results/runtimes.json")
    print("=" * 70)

    return 0 if all(ok for _, _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
