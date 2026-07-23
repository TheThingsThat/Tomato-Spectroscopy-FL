"""Phase C driver: run the evolutionary feature-discovery loop (mock-first, 0-API) and
adjudicate every survivor through the 5-stage novelty gate.

Reports, for the top discovered programs: transfer fitness, the gate category
(named_structural / named_numeric / family / novel), and whether it is PROMOTED (novel +
grounded + BH-significant + cross-site-replicating). The headline is how many genuinely-novel
(structurally-rich) features the loop finds that also survive the gate -- the within-site
precursor to the Phase-D cross-site survival rate.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_discovery.py
     (add --live once a real-LLM operator is wired; default is the deterministic mock)
"""

from __future__ import annotations

import json
import os

import numpy as np

from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.gate import Candidate, NoveltyGate, provenance_line
from tomato_fl.discovery.ledger import RunLedger
from tomato_fl.discovery.mock_operator import MockOperator


def main(seed: int = 0, generations: int = 8, top_k: int = 20, ledger_path: str = None):
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    y = np.asarray(y).astype(int)

    ledger = (RunLedger(ledger_path, meta={"operator": "mock", "seed": seed, "top_k": top_k,
                                           "objective": "nested_cv_auc"})
              if ledger_path else None)
    disc = evolve(X, wl, y, groups, operator=MockOperator(),
                  config=DiscoveryConfig(generations=generations, seed=seed), top_k=top_k,
                  ledger=ledger)

    gate = NoveltyGate(X, wl, y, groups, n_perm=1000, seed=seed)
    cands = [Candidate(name=d.describe[:48], column=d.column, spec=d.spec,
                       bands_nm=d.bands, program=d.program) for d in disc]
    reports = gate.evaluate(cands)

    rows = []
    for d, r in zip(disc, reports):
        gmap = r.grounding.detail.get("grounding")           # #6 {band -> chromophore}
        rows.append({"describe": d.describe, "fitness": round(d.fitness, 4),
                     "simple": d.spec is not None, "category": r.category,
                     "is_novel": r.is_novel, "promoted": r.promoted,
                     "grounded": r.grounding.passed, "complexity": d.complexity,   # #5
                     "grounding": gmap, "provenance": provenance_line(d.describe, gmap),  # #6
                     "bh_q": r.robustness.detail.get("bh_q"),
                     "nested_cv_auc": r.robustness.detail.get("nested_cv_auc"),
                     "replicates": r.replication.passed,
                     "n_agree": r.replication.detail.get("n_agree")})

    n_novel = sum(1 for x in rows if x["is_novel"])
    n_promoted = sum(1 for x in rows if x["promoted"])
    cats = {}
    for x in rows:
        cats[x["category"]] = cats.get(x["category"], 0) + 1

    summary = {"seed": seed, "generations": generations, "n_discovered": len(disc),
               "n_novel": n_novel, "n_promoted": n_promoted, "categories": cats, "rows": rows}
    out = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "00_eda", "discovery.json"))
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== Phase C evolutionary discovery (tomato, mock operator, seed=%d) ===" % seed)
    print("discovered=%d  novel=%d  promoted=%d  categories=%s" % (
        len(disc), n_novel, n_promoted, cats))
    print("\nfit    category           novel promoted grounded cplx bh_q    ncv   repl  program")
    for x in rows:
        print("%.3f  %-18s %-5s %-8s %-8s %-4s %-7s %-5s %-5s %s" % (
            x["fitness"], x["category"], x["is_novel"], x["promoted"], x["grounded"],
            x["complexity"], x["bh_q"], x["nested_cv_auc"], x["n_agree"], x["describe"][:52]))
    if ledger is not None:
        print("\nledger -> %s (re-gate 0-API with scripts/regate_from_ledger.py)" % os.path.abspath(ledger_path))
    print("\nJSON ->", out)
    return summary


if __name__ == "__main__":
    import sys
    lp = None
    if "--ledger" in sys.argv:
        i = sys.argv.index("--ledger")
        lp = sys.argv[i + 1] if i + 1 < len(sys.argv) else None
    main(ledger_path=lp)
