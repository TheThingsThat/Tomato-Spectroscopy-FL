"""LIVE LLM-driven feature discovery (the real LLM-FE/FunSearch search, not the mock).

Runs the evolutionary loop with the NaviGator BlackBoxLLM as the mutation/crossover operator,
then adjudicates every survivor through the novelty gate. Bounded on purpose (small population /
few generations) to keep wall-clock and rate-limit usage sane; the exact query count is printed.
(There is NO dollar budget cap -- the "~$25/key" figure this file used to cite was false.)

Run: PYTHONPATH=. .venv/bin/python scripts/run_discovery_llm.py [model] [data|curves]
             [--seed N] [--variant NAME] [--ledger PATH] [--sdaap-avoid RAG.json] [--out PATH]
Requires a NaviGator key (~/.navigator_key or $NAVIGATOR_API_KEY).
"""

from __future__ import annotations

import json
import os

import numpy as np

from tomato_fl.black_box_llm import BlackBoxLLM
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.gate import Candidate, NoveltyGate, provenance_line
from tomato_fl.discovery.ledger import RunLedger
from tomato_fl.discovery.llm_operator import LLMOperator
from tomato_fl import run_io as RIO
from tomato_fl import llm_budget as LB


def main(model: str = None, islands: int = 2, pop: int = 8, generations: int = 3, seed: int = 0,
         max_tokens: int = 2000, timeout: int = 90, data_mode: str = None,
         ledger_path: str = None, sdaap_avoid: str = None,
         variant: str = None, out_path: str = None):
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)

    llm = BlackBoxLLM(mock=False, model=model, temperature=0.8, max_tokens=max_tokens, timeout=timeout)
    # #2: a run-ledger persists every prompt+reply+program so this paid run can be re-gated 0-API.
    # Record top_k + objective so the re-gate reproduces the EXACT gated set + ranking objective.
    ledger = (RunLedger(ledger_path, meta={"model": llm.model, "seed": seed, "top_k": 15,
                                           "objective": "nested_cv_auc"})
              if ledger_path else None)
    op = LLMOperator(llm, ledger=ledger)
    if data_mode:  # central run (no eval split) -> full-data block is fine
        from tomato_fl.discovery import llm_operator as lo
        op.data_context = (lo.class_mean_curves(X, wl, y) if data_mode == "curves"
                           else lo.spectral_summary(X, wl, y, groups))
        print("DATA-GROUNDED (%s): injected a %d-line data block into the prompt"
              % (data_mode, len(op.data_context.splitlines()) - 2))
    if sdaap_avoid:  # #8: 0-API monotone augment of the avoid-slot with gate-flagged inverters
        from tomato_fl.discovery import catalogue as cat
        from tomato_fl.sdaap.bootstrap import augment_avoid_list, gate_flagged_inverters
        inverters = gate_flagged_inverters(sdaap_avoid)
        catalogued = [s.name for s in cat.KNOWN_INDEX_SPECS] + cat.NUMERIC_ONLY_NAMES
        base = op.avoid_names if op.avoid_names is not None else op._known_context()
        op.avoid_names, added = augment_avoid_list(base, inverters, catalogued)
        print("SDAAP avoid-list (#8): %d inverters flagged, %d NEW (uncatalogued) appended: %s"
              % (len(inverters), len(added), added))
    print("LLM operator: model=%s  (bounded: %d islands x %d pop x %d gen)" % (
        llm.model, islands, pop, generations))

    disc = evolve(X, wl, y, groups, operator=op,
                  config=DiscoveryConfig(n_islands=islands, pop=pop, generations=generations, seed=seed),
                  top_k=15, ledger=ledger)

    gate = NoveltyGate(X, wl, y, groups, n_perm=1000, seed=seed)
    reports = gate.evaluate([Candidate(d.describe, d.column, spec=d.spec, bands_nm=d.bands,
                                       program=d.program) for d in disc])
    rows = []
    for d, r in zip(disc, reports):
        gmap = r.grounding.detail.get("grounding")           # #6: {band -> chromophore} (Stage 2)
        rows.append({"describe": d.describe, "fitness": round(d.fitness, 4), "category": r.category,
                     "is_novel": r.is_novel, "promoted": r.promoted, "grounded": r.grounding.passed,
                     "complexity": d.complexity,              # #5 (reported, never a sort key)
                     "grounding": gmap,                       # #6 machine-computed provenance map
                     "provenance": provenance_line(d.describe, gmap)})
    # `seed` and `data_mode` are recorded IN the artifact, not just the filename. R78 collided with
    # R76 because the two runs differed only in the physics prompt -- an axis absent from both the
    # tag and the summary, so the surviving file could not even be identified after the fact.
    summary = {"model": llm.model, "seed": seed, "data_mode": data_mode, "variant": variant,
               "llm_query_calls": llm.n_calls, "operator_stats": op.stats,
               "ledger": (os.path.abspath(ledger_path) if ledger_path else None),
               "n_discovered": len(disc),
               "n_novel": sum(x["is_novel"] for x in rows),
               "n_promoted": sum(x["promoted"] for x in rows), "rows": rows}
    out = RIO.resolve_out("discovery_llm",
                          RIO.run_tag(model=llm.model, data_mode=data_mode, seed=seed,
                                      variant=variant),
                          out_override=out_path)
    RIO.atomic_write(out, summary, default=str)

    print("\nLLM query calls: %d   operator stats (programs from LLM vs grammar fallback): %s" % (
        llm.n_calls, op.stats))
    frac = op.stats["llm_parsed"] / max(1, op.stats["llm_parsed"] + op.stats["fallback"])
    print("fraction of proposals actually authored by the LLM: %.0f%%" % (100 * frac))
    print("\ntop discovered features (by cross-site transfer fitness):")
    print("fit    category           novel promoted cplx  program")
    for x in rows:
        print("%.3f  %-18s %-5s %-8s %-4s  %s" % (x["fitness"], x["category"], x["is_novel"],
                                                  x["promoted"], x["complexity"], x["describe"][:64]))
    prom = [x for x in rows if x["promoted"]]
    if prom:                                                  # #6: physics-provenance for promoted
        print("\nphysics provenance (machine-checked {band->chromophore}) for promoted novels:")
        for x in prom:
            print("  " + x["provenance"])
    print("\nJSON ->", out)
    return summary


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]

    def _flag(name):                                          # --name VALUE -> VALUE (and consume)
        if name in args:
            i = args.index(name)
            val = args[i + 1] if i + 1 < len(args) else None
            del args[i:i + 2]
            return val
        return None

    ledger_path = _flag("--ledger")
    sdaap_avoid = _flag("--sdaap-avoid")
    _seed = _flag("--seed")                                   # seed was previously unreachable
    variant = _flag("--variant")                              # name any axis the tag would miss
    out_path = _flag("--out")
    mode = "curves" if "curves" in args else ("profile" if "data" in args else None)
    m = next((a for a in args if a not in ("data", "curves")), None)
    # reasoning models (gpt-oss) emit separate reasoning tokens, so `content` comes back empty
    # unless max_tokens is large; they are also slower -> bump both.
    reasoning = LB.is_reasoning_model(m)
    main(model=m, max_tokens=LB.REASONING_MAX_TOKENS if reasoning else 2000, timeout=LB.REASONING_TIMEOUT if reasoning else 90,
         data_mode=mode, ledger_path=ledger_path, sdaap_avoid=sdaap_avoid,
         seed=int(_seed) if _seed is not None else 0, variant=variant, out_path=out_path)
