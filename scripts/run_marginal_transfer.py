"""#1 DIAGNOSTIC (docs/12 §7.1, step 1) — 0-API marginal-transfer-AUC probe.

Before rewiring the search objective, answer the cheap question: do the ALREADY-discovered
gate-passing novels carry cross-site transfer signal COMPLEMENTARY to a small anchor base (signal
the strictly-univariate ``nested_cv_auc`` fitness cannot see, so the univariate ``top_k`` may have
truncated them before the downstream L1 selector ever saw them)?

  * If some novels have positive marginal cold-LOTO AUC over the base AND rank below top_k
    univariately -> the full fitness rewire (config.marginal_base) is justified.
  * If none do -> you have a FAIR Thesis-B null for free, and stop (do not spend the M-effort).

Base = the two transfer-safe anchors (PRI = NormDiff(531,570); nir_ratio_930_860 = Ratio(930,860);
catalogue.py). Novels come from the deterministic mock discovery (0-API) by default, or from a
paid run's ledger (``--ledger <path>``) so an old run can be probed for free.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_marginal_transfer.py [--ledger path]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery import stats as st
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.gate import Candidate, NoveltyGate
from tomato_fl.discovery.mock_operator import MockOperator
from tomato_fl.discovery.program import NormDiff, Ratio, column

# the 1-3 anchor base: the project's transfer-safe anchors (docs/12 §7.1)
BASE = [NormDiff(531.0, 570.0), Ratio(930.0, 860.0)]        # PRI, nir_ratio_930_860


def _discover(X, wl, y, groups, seed, ledger_path=None):
    """Gate-passing novels (is_novel & grounded) + their univariate fitness, from the mock (0-API)
    or a ledger. Returns list of (program, univariate_fitness), full-search (large top_k) so we can
    see what a univariate top_k would have truncated."""
    if ledger_path:
        from tomato_fl.discovery.ledger import fitness_from_records, programs_from_ledger, read_records
        fit = fitness_from_records(read_records(ledger_path))
        progs = programs_from_ledger(ledger_path)
        scored = [(p, fit.get(p.describe(), float(st.nested_cv_auc(column(p, X, wl), y, groups))))
                  for p in progs]
    else:
        disc = evolve(X, wl, y, groups, operator=MockOperator(),
                      config=DiscoveryConfig(generations=8, seed=seed), top_k=60)
        scored = [(d.program, d.fitness) for d in disc]
    scored = [(p, f) for p, f in scored if f > 0.0]
    gate = NoveltyGate(X, wl, y, groups, n_perm=1000, seed=seed)
    reports = gate.evaluate([Candidate(p.describe(), column(p, X, wl), spec=p.canonical_spec(),
                                       bands_nm=p.bands(), program=p) for p, _f in scored])
    return [(p, f) for (p, f), r in zip(scored, reports) if r.is_novel and r.grounding.passed]


def main(seed: int = 0, ledger_path=None, top_k: int = 15):
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    base_cols = np.column_stack([column(p, X, wl) for p in BASE])

    novels = _discover(X, wl, y, groups, seed, ledger_path)
    # univariate ranking (what top_k selects on)
    novels_sorted = sorted(novels, key=lambda t: -t[1])
    rows = []
    for rank, (p, uf) in enumerate(novels_sorted):
        col = column(p, X, wl)
        marg = st.marginal_transfer_auc(col, base_cols, y, groups)
        rows.append({"program": p.describe(), "univariate_fitness": round(float(uf), 4),
                     "univariate_rank": rank, "marginal_over_base": round(float(marg), 4),
                     "positive_marginal": bool(marg > 1e-4),
                     "truncated_by_top_k": bool(rank >= top_k)})

    pos = [r for r in rows if r["positive_marginal"]]
    pos_and_truncated = [r for r in pos if r["truncated_by_top_k"]]
    verdict = ("REWIRE JUSTIFIED (some complementary novels were truncated by univariate top_k)"
               if pos_and_truncated else
               ("complementary novels exist but all within top_k (small upside; fair to keep univariate)"
                if pos else "FAIR NULL — no novel adds positive marginal transfer AUC over the base"))

    summary = {"seed": seed, "source": (ledger_path or "mock"), "top_k": top_k,
               "base": [p.describe() for p in BASE],
               "n_gatepassing_novels": len(rows), "n_positive_marginal": len(pos),
               "n_positive_and_truncated": len(pos_and_truncated), "verdict": verdict, "rows": rows}
    out = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "00_eda",
                                       "marginal_transfer.json"))
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== #1 marginal-transfer diagnostic (0-API), base=%s ===" % [p.describe() for p in BASE])
    print("gate-passing novels: %d   positive marginal: %d   positive AND truncated by top_%d: %d"
          % (len(rows), len(pos), top_k, len(pos_and_truncated)))
    print("VERDICT:", verdict, "\n")
    print("uni_fit uni_rank  marginal  pos  trunc  program")
    for r in rows:
        print("%.3f   %-8s %+.4f  %-4s %-5s  %s" % (
            r["univariate_fitness"], r["univariate_rank"], r["marginal_over_base"],
            r["positive_marginal"], r["truncated_by_top_k"], r["program"][:52]))
    print("\nJSON ->", out)
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    lp = None
    if "--ledger" in args:
        lp = args[args.index("--ledger") + 1]
    main(ledger_path=lp)
