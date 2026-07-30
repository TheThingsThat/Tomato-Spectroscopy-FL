"""A3 — in-federation LLM-as-classifier, the cell that never existed. LIVE.

WHY IT MATTERS. `llm_icl_cold` hard-coded `infed_acc/infed_auc = None`, and R47/R49's in-fed ICL
figures cite artifacts under the absent `LUMIR-repro/` clone (A4). So every REPRODUCIBLE
LLM-as-classifier number in this repo was cold-LOTO only, and Claim A's "at either protocol" rested
on nothing checkable.

READ THE TOKEN BUDGET NOTE IN `llm_classifier.py` BEFORE INTERPRETING ANY OUTPUT. gpt-oss-120b
needs ~13.5k completion tokens for a 16-question batch; the historical budget was 6000, which
truncated mid-reasoning and returned EMPTY content, sending every row to p=0.5. `parse_rate` must
be ~1.0 for a result to mean anything.

Two metrics, and they say different things here:
  * accuracy  -- a fair contest, and the model is close to the classical head.
  * AUC       -- NOT a fair contest. The model ignores "output p in [0,1]" and emits hard 0/1
                 labels, so its ranking is degenerate by construction. Report both, and never
                 quote the AUC gap as evidence of poor discrimination without this caveat.

Run:  PYTHONPATH=. .venv/bin/python research_loop/run_a3_infed_icl.py <task> [--seeds N] [--model M]
Out:  00_eda/a3_infed_icl_<task>_<model>_s<seed>.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from research_loop import feature_banks as FB
from research_loop.llm_classifier import llm_icl_infed
from research_loop.sweep import load_task
from tomato_fl.discovery.program import column
from tomato_fl.run_io import atomic_write, resolve_out, run_tag


def run(task, model="gpt-oss-120b", seeds=(0,), batch=16):
    X, y, g, wl, primary = load_task(task)
    progs, bmeta = FB.load_bank(FB.default_bank_name(task), X, wl)
    F = np.column_stack([column(p, X, wl) for p in progs])
    print("=== A3 in-fed ICL: task=%s model=%s bank=%s(%d) seeds=%s ===" % (
        task, model, bmeta["bank"], bmeta["bank_size"], list(seeds)), flush=True)

    out_rows = []
    for s in seeds:
        r = llm_icl_infed(task, F, y, g, None, model=model, seed=s, batch=batch)
        r.update(bmeta)
        out_rows.append(r)
        path = resolve_out("a3_infed_icl_%s" % task, run_tag(model=model, seed=s))
        # Never replace a CLEANER result with a dirtier one. A re-run of the same (model, seed) is
        # a legitimate overwrite by filename, but transient proxy 400s mean a repeat can come back
        # with a lower parse_rate -- and that is how a clean parse_rate=1.000 cell got replaced by
        # a 0.908 one during the gate-3 top-up, losing the better measurement until it was
        # recovered from git.
        if os.path.exists(path):
            try:
                prev = json.load(open(path))
                if (prev.get("parse_rate") or 0) > r["parse_rate"]:
                    keep = path.replace(".json", ".LOWER-PARSE-RATE.json")
                    atomic_write(keep, r)
                    print("     kept existing parse_rate=%.3f; this run (%.3f) -> %s"
                          % (prev["parse_rate"], r["parse_rate"], os.path.basename(keep)),
                          flush=True)
                    continue
            except (ValueError, OSError):
                pass
        atomic_write(path, r)
        flag = "" if r["parse_rate"] >= 0.95 else "   <-- LOW parse_rate: result is NOT interpretable"
        print("  seed=%d  acc=%.4f auc=%.4f  majority=%.4f  |  head acc=%s auc=%s  |  "
              "parse_rate=%.3f calls=%d api_err=%d%s" % (
                  s, r["infed_acc"], r["infed_auc"], r["majority_baseline"],
                  r.get("paired_head_acc"), r.get("paired_head_auc"),
                  r["parse_rate"], r["llm_calls"], r["n_api_errors"], flag), flush=True)
        print("     -> %s" % path, flush=True)

    if len(out_rows) > 1:
        for k in ("infed_acc", "infed_auc", "paired_head_acc", "paired_head_auc", "parse_rate"):
            v = [r[k] for r in out_rows if r.get(k) is not None]
            if v:
                print("  %-18s mean %.4f  sd %.4f" % (k, np.mean(v), np.std(v)), flush=True)
    return out_rows


if __name__ == "__main__":
    a = sys.argv[1:]
    task = next((x for x in a if x in ("tomato", "milk")), "tomato")
    model = a[a.index("--model") + 1] if "--model" in a else "gpt-oss-120b"
    ns = int(a[a.index("--seeds") + 1]) if "--seeds" in a else 1
    run(task, model=model, seeds=tuple(range(ns)))
