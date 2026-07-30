"""A5 — reconcile the 0.719-vs-0.578 contradiction, at a corrected token budget. LIVE.

THE CONTRADICTION. exp_006's tomato LLM-ICL row exists twice with opposite verdicts:

    earlier pilot   bank ~90    acc 0.719 / auc 0.769   RANK 1 of 9 heads
    paper run       bank 476    acc 0.578 / auc 0.587   RANK 9 of 9

Same experiment id, same protocol, opposite conclusion, and nothing in the repo reconciles them.
Two things have since been established that change how this must be run:

  * P0.3 -- the banks are different objects and the gated-90 one is UNRECOVERABLE (exp_005 records
    n_llm_features: 90 but persisted only 40 strings, and the ledger holds no `evaluated` records).
    So the pilot cannot be reproduced exactly; the closest honest stand-in is `tomato_persisted`
    (the 40 strings that WERE committed), compared against `tomato_union` (476).
  * R98 -- BOTH numbers were produced at max_tokens=6000 against a measured need of ~13,551, so
    both are candidate truncation artifacts and their difference may be nothing but how much text
    survived. Re-running at a correct budget is the only way to find out.

MECHANISM UNDER TEST. `llm_icl_cold` selects the top-10 features by TRAIN AUC from whatever bank it
is handed. A 476-column union has far more opportunity to top-rank a spuriously high-train-AUC
column that does not transfer, and those 10 columns are the model's ENTIRE input -- so bank size
should move the ICL head far more than it moves a regularized classical head. This run measures
that directly, with a paired classical head on identical rows (A2) so the comparison is like-for-like.

Run:  PYTHONPATH=. .venv/bin/python research_loop/run_a5_bank_reconcile.py [--seeds N] [--model M]
Out:  00_eda/a5_bank_reconcile_<model>_s<seed>.json
"""
from __future__ import annotations

import sys

import numpy as np

from research_loop import feature_banks as FB
from research_loop.llm_classifier import llm_icl_cold
from research_loop.sweep import load_task
from tomato_fl.discovery.program import column
from tomato_fl.run_io import atomic_write, resolve_out, run_tag

BANKS = ["tomato_persisted", "tomato_union"]


def run(model="gpt-oss-120b", seeds=(0,), n_per_fold=16):
    X, y, g, wl, _ = load_task("tomato")
    print("=== A5 bank reconciliation: model=%s seeds=%s ===" % (model, list(seeds)), flush=True)
    print("    the pilot's gated-90 bank is UNRECOVERABLE (P0.3); tomato_persisted (40 committed "
          "strings) is the closest honest stand-in.\n", flush=True)

    out_rows = []
    for bank in BANKS:
        progs, bmeta = FB.load_bank(bank, X, wl)
        F = np.column_stack([column(p, X, wl) for p in progs])
        for s in seeds:
            r = llm_icl_cold("tomato", F, y, g, None, model=model, seed=s, n_per_fold=n_per_fold)
            r.update(bmeta)
            out_rows.append(r)
            atomic_write(resolve_out("a5_bank_reconcile",
                                     run_tag(model=model, seed=s, variant=bank)), r)
            flag = "" if r["parse_rate"] >= 0.95 else "  <-- LOW parse_rate, NOT interpretable"
            print("  %-18s(%3d) seed=%d  LLM acc=%.4f auc=%.4f | head acc=%s auc=%s | "
                  "McNemar p=%s | parse_rate=%.3f%s" % (
                      bank, bmeta["bank_size"], s, r["cold_acc"], r["cold_auc"],
                      r.get("paired_head_acc"), r.get("paired_head_auc"), r.get("mcnemar_p"),
                      r["parse_rate"], flag), flush=True)

    print("\n--- summary ---", flush=True)
    for bank in BANKS:
        rs = [r for r in out_rows if r["bank"] == bank]
        if not rs:
            continue
        for k in ("cold_acc", "cold_auc", "paired_head_acc", "parse_rate"):
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                print("  %-18s %-16s mean %.4f  sd %.4f  (n=%d)" % (
                    bank, k, float(np.mean(v)), float(np.std(v)), len(v)), flush=True)
    return out_rows


if __name__ == "__main__":
    a = sys.argv[1:]
    model = a[a.index("--model") + 1] if "--model" in a else "gpt-oss-120b"
    ns = int(a[a.index("--seeds") + 1]) if "--seeds" in a else 1
    run(model=model, seeds=tuple(range(ns)))
