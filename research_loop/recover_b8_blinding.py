"""B8 recovery — rebuild the semantic-blinding result from the run ledgers. 0-API.

The live B8 run died partway through `task_blind` seed 2 with no traceback and never wrote its
summary. The LEDGERS survived, and that is precisely what R85's run-ledger design is for: a paid
LLM run must be re-scorable for free. This reconstructs every completed cell without a single
additional API call.

What the ablation measures (`docs/12` §7.6): the LLM's RAW PROPOSAL distribution BEFORE selection,
because post-gate survivor metrics are floored by `require_grounded` + `fitness=transfer` and would
read ~1.0 in every cell.

  grounding_rate    fraction of parsed proposals whose bands land on a real chromophore
  rediscovery_rate  fraction the novelty screen flags as already-known
  topup_fraction    grammar fallbacks / total proposals -- HIGHER under blinding means the removed
                    prompt text was load-bearing, which is the whole question

Ladder: full -> physics_blind (physics text removed) -> task_blind (disease identity removed) ->
all_blind (both, plus the avoid-list removed).

Run:  PYTHONPATH=. .venv/bin/python research_loop/recover_b8_blinding.py
Out:  00_eda/b8_blinding_recovered.json
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from tomato_fl.discovery.canonicalize import RediscoveryScreen
from tomato_fl.discovery.ledger import parse_describe
from tomato_fl.discovery.program import column, grounded_bands
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.run_io import atomic_write

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(REPO, "00_eda", "discovery_cache")
CELLS = ["full", "physics_blind", "task_blind", "all_blind"]


def read_cell(path):
    """Return (parsed_describes, n_fallback, n_calls) from one ledger."""
    parsed, fallback, calls = [], 0, 0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("kind") == "call":
            calls += 1
            parsed.extend(r.get("parsed", []) or [])
            # `fallback` is a LIST of grammar-generated programs, not a count -- the topped-up
            # proposals themselves. Its length is the number of fallbacks for that call.
            fb = r.get("fallback") or []
            fallback += len(fb) if isinstance(fb, (list, tuple)) else int(fb)
    return parsed, fallback, calls


def main():
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, float); wl = np.asarray(meta["wavelengths"], float)
    screen = RediscoveryScreen(X, wl, seed=0)

    per_run, per_cell = [], {}
    for cell in CELLS:
        rows = []
        for path in sorted(f for f in os.listdir(CACHE)
                           if re.fullmatch(r"blind_%s_s\d+\.jsonl" % re.escape(cell), f)):
            seed = int(re.search(r"_s(\d+)\.jsonl$", path).group(1))
            parsed, fallback, calls = read_cell(os.path.join(CACHE, path))
            progs = [p for p in (parse_describe(d) for d in parsed) if p is not None]
            if not progs:
                continue
            ground = float(np.mean([grounded_bands(p, wl) for p in progs]))
            redisc = float(np.mean([
                screen.score(column(p, X, wl), p.canonical_spec()).is_rediscovery for p in progs]))
            tot = len(progs) + fallback
            rows.append({"cell": cell, "seed": seed, "n_parsed": len(progs),
                         "n_fallback": fallback, "llm_calls": calls,
                         "grounding_rate": round(ground, 4),
                         "rediscovery_rate": round(redisc, 4),
                         "topup_fraction": round(fallback / tot, 4) if tot else None})
        per_run.extend(rows)
        if rows:
            def agg(k):
                v = [r[k] for r in rows if r[k] is not None]
                return {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4),
                        "n_seeds": len(v)} if v else None
            per_cell[cell] = {"grounding_rate": agg("grounding_rate"),
                              "rediscovery_rate": agg("rediscovery_rate"),
                              "topup_fraction": agg("topup_fraction"),
                              "mean_n_parsed": round(float(np.mean([r["n_parsed"] for r in rows])), 1),
                              "n_seeds_recovered": len(rows)}

    out = {"exp": "b8_semantic_blinding_recovered", "model": "gpt-oss-120b", "source": "run ledgers",
           "note": "The live run died partway through task_blind seed 2 and never wrote a summary. "
                   "Rebuilt 0-API from the ledgers (R85's design intent). Cells differ in how many "
                   "seeds completed -- n_seeds_recovered is reported per cell and MUST be read "
                   "alongside every mean. all_blind seeds, if present, are from an earlier MOCK run "
                   "and are excluded unless their proposals parse as real programs.",
           "per_cell": per_cell, "per_run": per_run}
    atomic_write(os.path.join(REPO, "00_eda", "b8_blinding_recovered.json"), out)

    print("=== B8 semantic blinding, recovered from ledgers (0-API) ===\n")
    print("  %-16s %7s %11s %13s %13s %9s" % (
        "cell", "seeds", "n_parsed", "grounding", "rediscovery", "top-up"))
    for cell in CELLS:
        c = per_cell.get(cell)
        if not c:
            print("  %-16s   -- no recoverable ledger --" % cell)
            continue
        f = lambda k: ("%.3f±%.3f" % (c[k]["mean"], c[k]["sd"])) if c[k] else "--"
        print("  %-16s %7d %11.1f %13s %13s %9s" % (
            cell, c["n_seeds_recovered"], c["mean_n_parsed"],
            f("grounding_rate"), f("rediscovery_rate"), f("topup_fraction")))
    print("\n  top-up RISING under blinding => the removed prompt text was load-bearing.")
    print("  JSON -> 00_eda/b8_blinding_recovered.json")


if __name__ == "__main__":
    main()
