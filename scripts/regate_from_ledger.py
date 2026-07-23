"""0-API RE-GATE from a discovery run-ledger (improvement #2, docs/12 §7.2).

Reconstructs the typed programs a paid LLM discovery run evaluated (from the JSONL ledger written
by ``discovery.ledger.RunLedger`` / ``evolve(ledger=...)`` / ``LLMOperator(ledger=...)``), rebuilds
their columns ROW-INDEPENDENTLY on the data, and re-runs the 5-stage ``NoveltyGate`` completely
offline -- ZERO LLM calls. This lets you re-score an old run under a tweaked alpha, a new gate, or
the #1 complementarity fitness for FREE, and is the enabler for cheap multi-seed error bars.

The gate is already pure-numpy 0-API (``gate.py``), so the only thing needed to make a paid run
re-scorable was to persist the programs -- which the ledger now does. Emits the SAME
``discovery_llm_*.json`` shape as ``run_discovery_llm.py`` so downstream readers are unchanged.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/regate_from_ledger.py <ledger.jsonl> [tomato|milk] [seed]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from tomato_fl.discovery.gate import Candidate, NoveltyGate
from tomato_fl.discovery.ledger import (evaluated_programs_from_records, fitness_from_records,
                                        read_records, run_meta_from_records)
from tomato_fl.discovery.program import column


def _spec(p):
    """Canonical spec (algebraic-simplification aware, #11) when available, else the raw spec."""
    return p.canonical_spec() if hasattr(p, "canonical_spec") else p.to_spec()


def _load(dataset: str):
    if dataset == "milk":
        from tomato_fl.domain import MilkNIRDomain
        CSV = r"C:/Users/ziyou.tian/Desktop/Milk Near Infared Data/data_table.csv"
        dom = MilkNIRDomain(CSV, group="SET", target="SCC", scc_thresh=200.0, feature_mode="named")
        X, y, groups, meta = dom.load()
    else:
        from tomato_fl.domain import TomatoSpectraDomain
        X, y, groups, meta = TomatoSpectraDomain(clip_saturation=False).load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    return X, y, groups, wl


def main(ledger_path: str, dataset: str = "tomato", seed: int = 0, top_k: int = None,
         alpha: float = 0.05):
    X, y, groups, wl = _load(dataset)
    records = read_records(ledger_path)
    meta = run_meta_from_records(records)
    ledger_fit = fitness_from_records(records)               # describe -> RECORDED fitness (the run's)
    # Use ONLY the programs the run actually EVALUATED (not the programs_from_ledger union of
    # LLM-parsed surplus + unscored offspring) so the candidate SET == the set the run gated ->
    # identical Stage-4 BH-FDR -> identical verdicts. Rank by the RUN'S OWN recorded fitness (do NOT
    # recompute a possibly-different objective, e.g. #1 marginal deltas vs univariate AUC); drop any
    # evaluated program that carried no fitness rather than invent an incompatible score.
    progs = evaluated_programs_from_records(records)
    if top_k is None:                                        # prefer the run's own top_k
        top_k = int(meta.get("top_k", 15))
    scored = [(p, ledger_fit[p.describe()]) for p in progs if p.describe() in ledger_fit]
    scored = sorted(((p, f) for p, f in scored if f > 0.0), key=lambda t: -t[1])[:top_k]

    gate = NoveltyGate(X, wl, y, groups, n_perm=1000, alpha=alpha, seed=seed)
    cands = [Candidate(p.describe(), column(p, X, wl), spec=_spec(p),
                       bands_nm=p.bands(), program=p) for p, _f in scored]
    reports = gate.evaluate(cands)

    rows = [{"describe": p.describe(), "fitness": round(f, 4), "category": r.category,
             "is_novel": r.is_novel, "promoted": r.promoted, "grounded": r.grounding.passed,
             "complexity": p.complexity()}
            for (p, f), r in zip(scored, reports)]
    summary = {"model": "regate:%s" % os.path.basename(ledger_path), "llm_query_calls": 0,
               "source_ledger": os.path.abspath(ledger_path), "dataset": dataset,
               "run_meta": meta, "objective": meta.get("objective", "nested_cv_auc"),
               "n_evaluated_in_ledger": len(progs), "top_k": top_k, "n_discovered": len(scored),
               "n_novel": sum(x["is_novel"] for x in rows),
               "n_promoted": sum(x["promoted"] for x in rows), "rows": rows}
    out = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "00_eda",
                                       "regate_%s.json" % os.path.splitext(os.path.basename(ledger_path))[0]))
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== 0-API re-gate from ledger (%s, %s, objective=%s) ===" % (
        os.path.basename(ledger_path), dataset, summary["objective"]))
    print("evaluated programs in ledger: %d   re-gated (run's top %d by recorded fitness): %d   LLM calls: 0"
          % (len(progs), top_k, len(scored)))
    print("novel=%d  promoted=%d\n" % (summary["n_novel"], summary["n_promoted"]))
    print("fit    category           novel promoted cplx  program")
    for x in rows:
        print("%.3f  %-18s %-5s %-8s %-4s  %s" % (x["fitness"], x["category"], x["is_novel"],
                                                  x["promoted"], x["complexity"], x["describe"][:60]))
    print("\nJSON ->", out)
    return summary


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: regate_from_ledger.py <ledger.jsonl> [tomato|milk] [seed]")
    ds = sys.argv[2] if len(sys.argv) > 2 else "tomato"
    sd = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    main(sys.argv[1], dataset=ds, seed=sd)
