"""Raw and Holm-adjusted p-values of every reported pairwise comparison.

All tests are two-sided paired Wilcoxon signed-rank tests (zero_method="zsplit"). The Holm correction is
applied within each correction family, which contains all pairwise tests of one comparison table at one
sampling level (runs or the nine workflow family means):
- independent_tasks: CSA-OBL and CSA-ROJ against CSA on three datasets (6 tests, makespan);
- benchmark_runs, benchmark_families: ROCS against EZ, EZ+GA, and EZ+PCSA (3 tests each);
- ablation_runs, ablation_families: ROCS against four jump variants and four comparators (8 tests each);
- equal_budget: ROCS against four methods at three decode levels and three time levels (24 tests, improvement);
- budget_curves: DCSA against four methods at four budgets on the small instances (16 tests, makespan);
- dual_encoding: DCSA against six methods (6 tests, makespan).
family_stats.py and jump_ablation_equal_decodes.py --summary store raw p-values only.
Run from the repository root: python revision/pairwise_tests.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = Path(__file__).resolve().parents[1] / "results"
REV = RES / "revision"
rows = []


def raw_p(a, b):
    return 1.0 if np.allclose(a, b) else wilcoxon(a, b, zero_method="zsplit").pvalue


def holm(p):
    p = np.asarray(p, float)
    adjusted, running = np.empty_like(p), 0.0
    for r, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - r) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def add(family, tests):
    """tests: list of (comparison, a, b), where a and b are paired values of the two methods."""
    raw = [raw_p(np.asarray(a, float), np.asarray(b, float)) for _, a, b in tests]
    for (name, a, _), p, h in zip(tests, raw, holm(raw)):
        rows.append(dict(correction_family=family, tests=len(tests), comparison=name, pairs=len(a), p_raw=p, p_holm=h,
                         significant=h < 0.05))


def main():
    e5 = pd.read_csv(RES / "e5.csv")
    add("independent_tasks", [(f"{m} vs CSA, {n}", g[m], g.CSA) for m in ("CSA_OBL", "CSA_ROJ") for n, g in e5.groupby("dataset")])

    e1 = pd.read_csv(RES / "e1.csv")
    opponents = ["EZ", "EZ_GA", "EZ_PCSA"]
    add("benchmark_runs", [(f"ROCS vs {m}", e1.ROCS, e1[m]) for m in opponents])
    fam = {m: ((e1[m] - e1.ROCS) / e1[m] * 100).groupby(e1.workflow).mean() for m in opponents}
    add("benchmark_families", [(f"ROCS vs {m}", fam[m], 0 * fam[m]) for m in opponents])

    key = ["workflow", "size", "ccr", "seed"]
    d = pd.read_csv(REV / "jump_ablation_equal_decodes.csv").merge(
        pd.read_csv(REV / "comparators.csv").drop(columns=["n_tasks", "best_heuristic"]), on=key)
    methods = ["J0", "UNIFORM", "LEAST", "EFT", "WS_SSA", "WS_SSA_SD", "EZ_WS_SSA", "EZ_LS"]
    add("ablation_runs", [(f"ROCS vs {m}", d.ROCS, d[m]) for m in methods])
    # difference of the improvements over the best heuristic, in percentage points
    gap = {m: ((d.best_heuristic - d.ROCS) / d.best_heuristic * 100
               - (d.best_heuristic - d[m]) / d.best_heuristic * 100).groupby(d.workflow).mean() for m in methods}
    add("ablation_families", [(f"ROCS vs {m}", gap[m], 0 * gap[m]) for m in methods])

    s = pd.read_csv(REV / "equal_time_summary.csv")
    tests = []
    for column, label in (("eq_eval", "equal decodes"), ("eq_time", "equal time")):
        w = s.pivot(index=["workflow", "ccr", "seed", "level"], columns="method", values=column).reset_index()
        tests += [(f"ROCS vs {m}, {label}, {level}n", g.ROCS, g[m]) for level, g in w.groupby("level")
                  for m in ("EZ_GA", "EZ_PCSA", "EZ_WS_SSA", "EZ_LS")]
    add("equal_budget", tests)

    b = pd.read_csv(REV / "budget_curves.csv").pivot(index=["workflow", "ccr", "seed", "budget_factor"], columns="method",
                                                     values="makespan").reset_index()
    others = [m for m in b.columns if m not in ("workflow", "ccr", "seed", "budget_factor", "DCSA")]
    add("budget_curves", [(f"DCSA vs {m}, {f}n", g.DCSA, g[m]) for f, g in b.groupby("budget_factor") for m in others])

    e7 = pd.read_csv(RES / "e7.csv")
    add("dual_encoding", [(f"DCSA vs {m}", e7.DCSA, e7[m])
                          for m in ("GA_DUAL", "EZ_GA", "DCSA_NO_KEYS", "DCSA_NO_OBL", "ROCS", "EZ_PCSA")])
    t = pd.DataFrame(rows)
    t.to_csv(REV / "pairwise_tests.csv", index=False)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
