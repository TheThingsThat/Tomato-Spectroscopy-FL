"""exp_006 — keep the LLM feature generation, sweep DOWNSTREAM CLASSIFIERS on it (classical + LLM).

Reuses the SAME LLM-generated band-math bank from the wins/losses (exp_003 milk, exp_005 tomato),
reconstructed 0-API from the run ledgers/metrics, and evaluates a sweep of downstream heads on it under
the frozen cold-LOTO protocol. Classical heads are 0-API (free). The LLM-as-classifier (few-shot ICL on
the feature values) is bounded and optional (`--llm-clf`), since it costs one API call per prediction
batch; it is the md's "LLM-based classifier" arm.

Run (classical, 0-API):  PYTHONPATH=. python research_loop/exp_006_classifiers_on_llm_feats.py <milk|tomato>
Run (+ LLM classifier):  ... <task> --llm-clf gpt-oss-120b
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from research_loop.sweep import cold_loto, infed, load_task, make_classifiers
from tomato_fl.discovery.ledger import parse_describe, programs_from_ledger
from tomato_fl.discovery.program import column, is_row_independent

HERE = os.path.dirname(__file__)


def reconstruct_bank(task, X, wl):
    """The exact LLM band-math bank used in the win/loss runs, 0-API from the run artifacts."""
    if task == "milk":
        d = json.load(open(os.path.join(HERE, "experiments", "exp_003_milk_llm", "metrics.json")))
        progs = [parse_describe(s) for s in d["llm_features"]]           # full 87 (seed 1)
    else:
        progs = programs_from_ledger(os.path.join(HERE, "experiments",
                                                  "exp_005_tomato_bandmath_llm", "ledger.jsonl"))
    seen, keep = set(), []
    for p in progs:
        if p is None:
            continue
        dsc = p.describe()
        if dsc in seen:
            continue
        try:
            c = column(p, X, wl)
            if np.std(c) < 1e-12 or not is_row_independent(p, X, wl):
                continue
        except Exception:
            continue
        seen.add(dsc); keep.append(p)
    return keep


def main(task="milk", seeds=(0, 1, 2), llm_clf_model=None):
    X, y, g, wl, primary = load_task(task)
    progs = reconstruct_bank(task, X, wl)
    F = np.column_stack([column(p, X, wl) for p in progs])
    print("=== exp_006 classifiers on the LLM feature bank (%s, %d LLM features, primary=%s cold) ===" % (
        task, F.shape[1], primary))

    rows = []
    for cname in make_classifiers(0).keys():
        cold = np.array([cold_loto(F, y, g, cname, s) for s in seeds])   # (seeds,2)=[acc,auc]
        inf = np.array([infed(F, y, g, cname, s) for s in seeds])
        rows.append({"classifier": cname, "family": "classical",
                     "cold_acc": round(float(cold[:, 0].mean()), 4), "cold_auc": round(float(cold[:, 1].mean()), 4),
                     "infed_acc": round(float(inf[:, 0].mean()), 4), "infed_auc": round(float(inf[:, 1].mean()), 4)})

    llm_row = None
    if llm_clf_model:
        from research_loop.llm_classifier import llm_icl_cold  # bounded few-shot ICL head
        llm_row = llm_icl_cold(task, F, y, g, [p.describe() for p in progs], model=llm_clf_model)
        rows.append(llm_row)

    pkey = "cold_acc" if primary == "acc" else "cold_auc"
    rows.sort(key=lambda r: -(r[pkey] if r[pkey] is not None else -1))
    summary = {"exp": "exp_006", "task": task, "primary": primary, "n_llm_features": F.shape[1],
               "seeds": list(seeds), "rows": rows}
    od = os.path.join(HERE, "experiments", "exp_006_classifiers_on_llm_feats")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics_%s.json" % task), "w") as f:
        json.dump(summary, f, indent=2)

    print("classifier      family     cold_acc  cold_auc  infed_acc infed_auc")
    for r in rows:
        print("  %-13s %-9s %-9s %-9s %-9s %s" % (
            r["classifier"], r["family"],
            "%.3f" % r["cold_acc"] if r["cold_acc"] is not None else "n/a",
            "%.3f" % r["cold_auc"] if r["cold_auc"] is not None else "n/a",
            "%.3f" % r["infed_acc"] if r.get("infed_acc") is not None else "n/a",
            "%.3f" % r["infed_auc"] if r.get("infed_auc") is not None else "n/a"))
    print("JSON ->", os.path.join(od, "metrics_%s.json" % task))
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    task = next((a for a in args if a in ("milk", "tomato")), "milk")
    llm = args[args.index("--llm-clf") + 1] if "--llm-clf" in args else None
    main(task=task, llm_clf_model=llm)
