"""Ablation of rank-opposition jumping at equal decodes on the 2,430 E1 instances.

jump_ablation.py gives every variant 20n steps. ROCS skips a step without decoding when the move leaves
the VM unchanged, and the EFT variant spends m - 1 decodes per jump, so the variants decode different
numbers of schedules there. Here ROCS first runs its 20n steps and counts its decodes D, and every other
variant then runs until it has performed exactly D decodes, so all variants of an instance decode the same
number of schedules. ROCS under this rule reproduces its E1 makespan exactly. Every variant starts from
the same seed, priority order, and random stream random.Random(seed).

- J0: no jump (J = 0), so every move is a crow move.
- UNIFORM: VM drawn uniformly at random.
- LEAST: VM with the smallest busy time.
- EFT: VM that minimises the makespan when only the task moves. Every trial decode counts, and the
  accepted move reuses the stored result of its trial decode.

Run from the repository root: python revision/jump_ablation_equal_decodes.py [--workers 7]
A rerun continues from the rows already in the output file. With --summary the script only summarizes the
output file: mean improvement over the best heuristic, ROCS wins/ties/losses, the Wilcoxon test over the
runs and over the nine family means of the improvement difference, decodes and steps per task, and seconds.
"""
import argparse
import csv
import os
import random
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
os.chdir(CODE)
from model import evaluate, fleet, generate, heuristic_seeds, prepare  # noqa: E402
from rocs import opposite_rank  # noqa: E402

RECIPES = ["Blast", "Bwa", "Cycles", "Epigenomics", "Genome", "Montage", "Seismology", "Soykb", "Srasearch"]
VARIANTS = ["ROCS", "J0", "UNIFORM", "LEAST", "EFT"]


def search(problem, x, rng, variant, steps=None, decodes=None, J=0.3, AP=0.1, FL=0.5):
    """Algorithm 1 with the jump destination replaced by the variant. Stops after `steps` steps or
    after `decodes` decodes. Returns the makespan, the steps, and the decodes performed."""
    n, m = problem.exe.shape
    makespan, busy = evaluate(problem, x)
    step, used = 0, 0
    while (steps is None or step < steps) and (decodes is None or used < decodes):
        step += 1
        i = rng.randrange(n)
        v = x[i]
        stored = None
        if variant != "J0" and rng.random() < J:
            if variant == "ROCS":
                alt = opposite_rank(busy, v)
            elif variant == "UNIFORM":
                alt = rng.randrange(m)
            elif variant == "LEAST":
                alt = int(np.argmin(busy))
            else:
                alt = v
                for k in range(m):
                    if k == v or (decodes is not None and used >= decodes):
                        continue
                    x[i] = k
                    out = evaluate(problem, x)
                    used += 1
                    if stored is None or out[0] < stored[0]:
                        stored, alt = out, k
                x[i] = v
        else:
            j = rng.randrange(n)
            if rng.random() >= AP:
                alt = int(v + rng.random() * FL * (x[j] - v))
            else:
                alt = rng.randrange(m)
        if alt == v:
            continue
        x[i] = alt
        if stored is None:
            stored = evaluate(problem, x)
            used += 1
        if stored[0] <= makespan:
            makespan, busy = stored
        else:
            x[i] = v
    return makespan, step, used


def run(job):
    recipe, size, ccr, seed = job
    warnings.filterwarnings("ignore")
    runtime, edges = generate(recipe, size, 1000 + seed)
    wf = prepare(runtime, edges, ccr, fleet(16))
    problem, base, ez_seeds, _ = heuristic_seeds(wf)
    n = wf.exe.shape[0]
    row = [recipe, size, ccr, seed, n, min(base.values())]
    t = time.perf_counter()
    mk, step, used = search(problem, ez_seeds[0].copy(), random.Random(seed), "ROCS", steps=20 * n)
    row += [mk, time.perf_counter() - t, step, used]
    budget = used
    for variant in VARIANTS[1:]:
        t = time.perf_counter()
        mk, step, used = search(problem, ez_seeds[0].copy(), random.Random(seed), variant, decodes=budget)
        row += [mk, time.perf_counter() - t, step, used]
    return row


def summarize(path):
    import pandas as pd
    from scipy.stats import wilcoxon
    d = pd.read_csv(path)
    tol, rows = 1e-9, []
    rocs_imp = (d.best_heuristic - d.ROCS) / d.best_heuristic * 100
    for v in VARIANTS:
        imp = (d.best_heuristic - d[v]) / d.best_heuristic * 100
        r = dict(variant=v, improvement=imp.mean(), seconds=d["seconds_" + v].mean(),
                 decodes_per_task=(d["decodes_" + v] / d.n_tasks).mean(), steps_per_task=(d["steps_" + v] / d.n_tasks).mean())
        if v != "ROCS":
            w, l = (d.ROCS < d[v] - tol).sum(), (d.ROCS > d[v] + tol).sum()
            fam = d.assign(diff=rocs_imp - imp).groupby("workflow")["diff"].mean()
            r.update(wins=w, ties=len(d) - w - l, losses=l, p_run=wilcoxon(d.ROCS, d[v], zero_method="zsplit").pvalue,
                     p_family=wilcoxon(fam, zero_method="zsplit").pvalue, families_rocs_better=int((fam > 0).sum()))
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--out", default=str(HERE.parent / "results" / "revision" / "jump_ablation_equal_decodes.csv"))
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.summary:
        summarize(Path(a.out))
        return
    jobs = [(r, n, c, s) for n in (200, 500, 1000) for s in range(a.seeds) for r in RECIPES for c in (0.1, 1.0, 5.0)]
    head = ["workflow", "size", "ccr", "seed", "n_tasks", "best_heuristic"]
    for v in VARIANTS:
        head += [v, "seconds_" + v, "steps_" + v, "decodes_" + v]
    out = Path(a.out)
    done_keys = set()
    if out.exists():  # continue from complete rows
        with open(out, newline="") as f:
            for r in csv.reader(f):
                if len(r) == len(head) and r[0] != "workflow":
                    done_keys.add((r[0], int(r[1]), float(r[2]), int(r[3])))
    jobs = [j for j in jobs if j not in done_keys]
    print(f"sudah {len(done_keys)}, sisa {len(jobs)}", flush=True)
    with Pool(a.workers) as pool, open(out, "a" if done_keys else "w", newline="") as f:
        w = csv.writer(f)
        if not done_keys:
            w.writerow(head)
        for done, row in enumerate(pool.imap_unordered(run, jobs), 1):
            w.writerow(row)
            f.flush()
            if done % 50 == 0:
                print(f"{done}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
