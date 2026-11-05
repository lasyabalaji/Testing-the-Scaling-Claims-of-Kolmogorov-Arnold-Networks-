"""
Tiny resumable job runner shared by the experiment scripts.

Each job is a dict; its result is written to <runs_dir>/<job_id>.json. Jobs whose file already
exists are skipped, so a long run can be stopped and restarted. Files are written atomically
(write to .tmp, then rename), so a killed run never leaves a half-written result.

Jobs run in `workers` processes with 1 torch thread each (2 cores on the development laptop).
"""

import importlib
import json
import os
import time


def _run_one(args):
    module_name, func_name, job, path = args
    import torch
    torch.set_num_threads(1)
    fn = getattr(importlib.import_module(module_name), func_name)
    t0 = time.perf_counter()
    res = fn(job)
    res["wall_seconds_total"] = time.perf_counter() - t0
    res["timing_note"] = "1 torch thread per run, runs in parallel on a 2-core laptop"
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, path)
    return os.path.basename(path), res["wall_seconds_total"]


def run_jobs(jobs, runs_dir, module_name, func_name, id_fn, workers=2, fresh=False):
    """fresh=True deletes earlier results first (quick mode always re-runs everything)."""
    if fresh:
        import shutil
        shutil.rmtree(runs_dir, ignore_errors=True)
    os.makedirs(runs_dir, exist_ok=True)
    todo = [(module_name, func_name, j, os.path.join(runs_dir, id_fn(j) + ".json")) for j in jobs]
    todo = [t for t in todo if not os.path.exists(t[3])]
    print(f"  {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, (name, sec) in enumerate(pool.imap_unordered(_run_one, todo), 1):
                print(f"  [{i}/{len(todo)}] {name}  {sec:.0f}s  (elapsed {time.perf_counter() - t0:.0f}s)", flush=True)
    else:
        for i, t in enumerate(todo, 1):
            name, sec = _run_one(t)
            print(f"  [{i}/{len(todo)}] {name}  {sec:.0f}s", flush=True)


def load_runs(runs_dir):
    out = []
    if not os.path.isdir(runs_dir):
        return out
    for fn in sorted(os.listdir(runs_dir)):
        if fn.endswith(".json"):
            with open(os.path.join(runs_dir, fn), encoding="utf-8") as f:
                out.append(json.load(f))
    return out
