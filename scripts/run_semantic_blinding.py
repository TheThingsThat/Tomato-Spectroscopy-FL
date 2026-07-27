"""#7 CONTEXT-DETAIL BLINDING ablation (docs/12 §7.6) — the CAAFE 'Semantic Blinding' experiment,
adapted to the transfer axis Tomato uniquely owns, and to measure the mechanism-of-value behind
Thesis B ("the LLM is representation-bound; its value is interpretation + transfer-safe selection,
not accuracy").

CAAFE's naive design is CONFOUNDED here: post-gate survivor metrics are FLOORED by
``require_grounded`` + ``fitness = transfer``, so grounding ~= 1.0 and transfer stays high in every
cell regardless of blinding. This harness fixes the measurement (per the adversarial pass):

  * PRIMARY signal = the LLM's RAW PROPOSAL distribution BEFORE selection: the grounding-rate and
    rediscovery-rate of the PARSED proposals, plus the operator top-up fraction (higher top-up under
    blinding = the prompt WAS load-bearing). ``require_grounded=False`` so the LLM's own grounding
    tendency shows through instead of being culled.
  * data_mode is PINNED None in every cell (else the discriminability profile hands over the
    discriminative bands and swamps the physics-text effect).
  * ``multiseed`` (>= 5) is MANDATORY -> uses the #2 ledger so the parsed proposals are recoverable
    per run; single-seed n=~15 proposals is uninterpretable.

Blinding ladder (label it CONTEXT-DETAIL blinding, NOT 'semantic' — ``llm_operator`` still names
the modality, and 'task_blind' still names spectra):
  full          : BST task + BST physics + full catalogue avoid-list
  physics_blind : physics text removed (physics="")
  task_blind    : disease identity removed from the task string (generic task)
  all_blind     : physics="" + generic task + avoid-list removed

This is LIVE (multi-seed LLM); pass a model to run it. With no model it runs a 0-API MOCK smoke that
validates the plumbing only (the mock emits labels, not JSON, so n_parsed=0 -> rates are null).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_semantic_blinding.py <model> [n_seeds]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.canonicalize import RediscoveryScreen
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.ledger import RunLedger, parse_describe, read_records
from tomato_fl.discovery.program import column, grounded_bands
from tomato_fl import llm_budget as LB

GENERIC_TASK = "distinguish the two sample classes"
CELLS = [
    ("full",          {"task": None,         "physics": None, "avoid": None}),
    ("physics_blind", {"task": None,         "physics": "",   "avoid": None}),
    ("task_blind",    {"task": GENERIC_TASK, "physics": None, "avoid": None}),
    ("all_blind",     {"task": GENERIC_TASK, "physics": "",   "avoid": ""}),
]


def _parsed_from_ledger(path):
    """Reconstruct every PARSED (LLM-authored) proposal describe() from a run's ledger call rows."""
    out = []
    for r in read_records(path):
        if r.get("kind") == "call":
            out.extend(r.get("parsed", []))
    return out


def _cell_op(llm, cell, ledger):
    from tomato_fl.discovery.llm_operator import LLMOperator
    kw = {"ledger": ledger, "physics": cell["physics"], "avoid_names": cell["avoid"]}
    if cell["task"] is not None:
        kw["task"] = cell["task"]
    return LLMOperator(llm, **kw)


def run_cell(name, cell, llm, X, wl, y, groups, screen, seed, islands, pop, generations, cache_dir):
    path = os.path.join(cache_dir, "blind_%s_s%d.jsonl" % (name, seed))
    if os.path.exists(path):
        # Do NOT delete: these ledgers are the ONLY record of a paid run's prompts and replies, and
        # re-gating (R85) reconstructs results from them 0-API. Roll the old one aside instead --
        # unconditional os.remove here would destroy the mock ledgers on any live re-run (P0.4).
        n = 1
        while os.path.exists("%s.bak%d" % (path, n)):
            n += 1
        os.rename(path, "%s.bak%d" % (path, n))
        print("  (rolled existing ledger aside -> %s.bak%d)" % (os.path.basename(path), n))
    ledger = RunLedger(path, meta={"cell": name, "seed": seed})
    op = _cell_op(llm, cell, ledger)
    # require_grounded=False: measure the LLM's OWN grounding tendency, do not cull it (§7.6)
    evolve(X, wl, y, groups, operator=op,
           config=DiscoveryConfig(n_islands=islands, pop=pop, generations=generations,
                                  require_grounded=False, seed=seed),
           top_k=15, ledger=ledger)
    parsed_desc = _parsed_from_ledger(path)
    progs = [p for p in (parse_describe(d) for d in parsed_desc) if p is not None]
    n_parsed = len(progs)
    if n_parsed:
        grounded = float(np.mean([grounded_bands(p, wl) for p in progs]))
        redisc = float(np.mean([screen.score(column(p, X, wl), p.canonical_spec()).is_rediscovery
                                for p in progs]))
    else:
        grounded = redisc = None
    tot = op.stats["llm_parsed"] + op.stats["fallback"]
    topup = op.stats["fallback"] / tot if tot else None
    return {"cell": name, "seed": seed, "n_parsed": n_parsed, "grounding_rate": grounded,
            "rediscovery_rate": redisc, "topup_fraction": topup, "llm_calls": op.stats["calls"]}


def _agg(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    if not vals:
        return None
    return {"mean": round(float(np.mean(vals)), 3), "sd": round(float(np.std(vals)), 3), "n": len(vals)}


def main(model=None, n_seeds=5, islands=1, pop=8, generations=2):
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    screen = RediscoveryScreen(X, wl, seed=0)

    from tomato_fl.black_box_llm import BlackBoxLLM
    mock = model is None
    reasoning = LB.is_reasoning_model(model)
    llm = BlackBoxLLM(mock=mock, model=model, temperature=0.8,
                      max_tokens=LB.REASONING_MAX_TOKENS if reasoning else 2000, timeout=LB.REASONING_TIMEOUT if reasoning else 90)

    if not mock and n_seeds < 5:
        print("WARNING: docs/12 §7.6 requires multiseed >= 5 for an interpretable blinding result; "
              "n_seeds=%d will be underpowered (n~=%d proposals/cell)." % (n_seeds, n_seeds * pop))
    cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "00_eda", "discovery_cache"))
    os.makedirs(cache_dir, exist_ok=True)
    seeds = list(range(n_seeds))
    per_run, per_cell = [], {}
    for name, cell in CELLS:
        rows = [run_cell(name, cell, llm, X, wl, y, groups, screen, s, islands, pop, generations, cache_dir)
                for s in seeds]
        per_run.extend(rows)
        per_cell[name] = {"grounding_rate": _agg(rows, "grounding_rate"),
                          "rediscovery_rate": _agg(rows, "rediscovery_rate"),
                          "topup_fraction": _agg(rows, "topup_fraction"),
                          "mean_n_parsed": round(float(np.mean([r["n_parsed"] for r in rows])), 1)}

    summary = {"model": (llm.model if not mock else "mock"), "mock": mock, "n_seeds": n_seeds,
               "note": ("MOCK smoke: the mock emits labels not JSON, so n_parsed=0 and the "
                        "grounding/rediscovery rates are null - this run only validates plumbing. "
                        "Pass a real model for the publishable multi-seed result." if mock else
                        "context-detail blinding on the PRE-SELECTION proposal distribution"),
               "cells": [c[0] for c in CELLS], "per_cell": per_cell, "per_run": per_run,
               "total_llm_calls": llm.n_calls}
    out = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "00_eda",
                                       "semantic_blinding_%s.json" % (llm.model if not mock else "mock")))
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== #7 context-detail blinding (%s, %d seeds) ===" % (summary["model"], n_seeds))
    print("PRIMARY signal = pre-selection proposal distribution (require_grounded=False, data_mode=None)")
    if mock:
        print("** MOCK smoke: n_parsed=0 (mock emits labels, not JSON) — plumbing only **")
    print("\ncell            mean_n_parsed  grounding_rate   rediscovery_rate  topup_fraction")
    for name, _ in CELLS:
        c = per_cell[name]
        def _f(a):
            return "%.3f+/-%.3f" % (a["mean"], a["sd"]) if a else "  null  "
        print("  %-13s %-14s %-16s %-17s %s" % (name, c["mean_n_parsed"], _f(c["grounding_rate"]),
                                                _f(c["rediscovery_rate"]), _f(c["topup_fraction"])))
    print("\ntotal LLM calls:", llm.n_calls, "  JSON ->", out)
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    m = next((a for a in args if not a.isdigit()), None)
    ns = next((int(a) for a in args if a.isdigit()), 5)
    main(model=m, n_seeds=ns)
