"""A6 — the generality ladder: is the LLM-classifier deficit scale- and family-invariant? LIVE.

WHY. Every LLM-as-classifier number in this project comes from ONE model, gpt-oss-120b. "LLMs are
bad classifiers" from a single open-weights model is a claim about that model. NaviGator hosts no
frontier proprietary model (22 ids, all open-weights), so the honest generality argument is not
frontier coverage but INVARIANCE ACROSS FAMILY AND SCALE:

  * flat deficit across families and sizes  => representation-bound; the claim generalizes as far
    as open-weights models go.
  * deficit shrinks with scale             => capability-bound, and Thesis B needs rewriting.

Both outcomes are publishable. Report whichever occurs.

THE TRAP THIS RUN WOULD HAVE FALLEN INTO. Until `tomato_fl/llm_budget.py`, every caller sized
max_tokens by `"oss" in model.lower()`. `nemotron-3-super-120b-a12b` is a reasoning model whose id
contains no "oss", so it would have been given 2000 tokens, returned EMPTY content, scored every
row at p=0.5, and been recorded as "this model cannot classify" (R98). `parse_rate` is printed for
every cell and any cell below 0.95 is marked NOT interpretable rather than averaged in.

Scope honestly in the write-up: "open-weights LLMs up to ~120B", never "LLMs".

Run:  PYTHONPATH=. .venv/bin/python research_loop/run_a6_model_ladder.py [--seeds N]
Out:  00_eda/a6_ladder_<model>_s<seed>.json
"""
from __future__ import annotations

import sys

import numpy as np

from research_loop import feature_banks as FB
from research_loop.llm_classifier import is_reasoning_model, llm_icl_cold
from research_loop.sweep import load_task
from tomato_fl.discovery.program import column
from tomato_fl.run_io import atomic_write, resolve_out, run_tag

#: ordered smallest -> largest within what NaviGator hosts; families deliberately mixed.
LADDER = [
    ("gpt-oss-20b", "OpenAI-oss", 20),
    ("gemma-4-31b-it", "Google-Gemma", 31),
    ("llama-3.3-70b-instruct", "Meta-Llama", 70),
    ("gpt-oss-120b", "OpenAI-oss", 120),           # the incumbent, for continuity
    ("nemotron-3-super-120b-a12b", "NVIDIA-Nemotron", 120),
]


def run(seeds=(0,), n_per_fold=16):
    X, y, g, wl, _ = load_task("tomato")
    progs, bmeta = FB.load_bank("tomato_union", X, wl)
    F = np.column_stack([column(p, X, wl) for p in progs])
    print("=== A6 model ladder: tomato cold-LOTO, bank=%s(%d), seeds=%s ===" % (
        bmeta["bank"], bmeta["bank_size"], list(seeds)), flush=True)
    print("    a cell with parse_rate < 0.95 is NOT a measurement of the model -- see R98.\n",
          flush=True)

    out = []
    for model, family, size_b in LADDER:
        for s in seeds:
            try:
                r = llm_icl_cold("tomato", F, y, g, None, model=model, seed=s,
                                 n_per_fold=n_per_fold)
            except Exception as exc:
                print("  %-30s seed=%d  RUN FAILED: %s" % (model, s, str(exc)[:110]), flush=True)
                continue
            r.update(bmeta)
            r.update({"family": family, "size_b": size_b,
                      "is_reasoning": is_reasoning_model(model)})
            out.append(r)
            atomic_write(resolve_out("a6_ladder", run_tag(model=model, seed=s)), r)
            ok = r["parse_rate"] >= 0.95
            print("  %-30s seed=%d  LLM acc=%.4f | head acc=%s | delta=%+.4f | McNemar p=%-9s "
                  "| parse=%.3f %s" % (
                      model, s, r["cold_acc"], r.get("paired_head_acc"),
                      (r["cold_acc"] - (r.get("paired_head_acc") or 0)),
                      r.get("mcnemar_p"), r["parse_rate"],
                      "" if ok else "<-- NOT INTERPRETABLE"), flush=True)

    print("\n--- ladder summary (clean cells only) ---", flush=True)
    print("  %-30s %6s %8s %10s %10s %9s" % ("model", "size", "family", "LLM acc", "head acc", "delta"),
          flush=True)
    for model, family, size_b in LADDER:
        rs = [r for r in out if r["model"] == model and r["parse_rate"] >= 0.95]
        if not rs:
            print("  %-30s %6s   -- no clean cell --" % (model, size_b), flush=True)
            continue
        a = float(np.mean([r["cold_acc"] for r in rs]))
        h = float(np.mean([r["paired_head_acc"] for r in rs]))
        print("  %-30s %5dB %8s %10.4f %10.4f %+9.4f  (n=%d)" % (
            model, size_b, family[:8], a, h, a - h, len(rs)), flush=True)
    print("\n  Flat delta across families/scales => representation-bound.", flush=True)
    print("  Delta shrinking with size          => capability-bound; Thesis B needs rewriting.",
          flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    ns = int(a[a.index("--seeds") + 1]) if "--seeds" in a else 1
    run(seeds=tuple(range(ns)))
