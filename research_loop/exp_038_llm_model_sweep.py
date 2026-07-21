"""exp_038 — the FULL 23-model roster on the LLM feature bank (both tasks), 0-API.

Closes the apples-to-apples gap raised in adversarial review: in the paper the classical
representations were allowed the best head from the 23-model sweep (exp_020) while the LLM banks were
locked to a linear SVM (exp_006 swept only 8 heads). This runs the IDENTICAL roster and protocol as
exp_020 on the reconstructed LLM bank, so "best head everywhere" can be compared against
"fixed head everywhere".

Bank reconstruction is 0-API (exp_006.reconstruct_bank replays the saved programs); the protocol
functions are imported verbatim from exp_020 so nothing differs but the representation.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_038_llm_model_sweep.py [task] [nseeds]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from research_loop.exp_006_classifiers_on_llm_feats import reconstruct_bank
from research_loop.exp_020_model_benchmark import cold_loto, infed
from research_loop.models import make_all_models
from research_loop.sweep import load_task
from tomato_fl.discovery.program import column

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "experiments", "exp_038_llm_model_sweep")


def run_task(task, nseeds=5):
    seeds = tuple(range(nseeds))
    X, y, g, wl, primary = load_task(task)
    progs = reconstruct_bank(task, X, wl)
    F = np.column_stack([column(p, X, wl) for p in progs])
    F = np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)

    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "bench_%s_llmbank.json" % task)
    summary = json.load(open(out)) if os.path.exists(out) else {
        "exp": "exp_038_llm_model_sweep", "task": task, "rep": "llm_bandmath", "primary": primary,
        "n_features": int(F.shape[1]), "seeds": list(seeds), "rows": []}
    done = {r["model"] for r in summary["rows"]}

    print("=== exp_038: 23-model roster on the LLM bank (task=%s, %d feats, primary=%s, %d seeds) ===" % (
        task, F.shape[1], primary, nseeds))
    for name in make_all_models(0).keys():
        if name in done:
            continue
        t0 = time.time()
        try:
            cold = np.array([cold_loto(F, y, g, name, s) for s in seeds])
            inf = np.array([infed(F, y, g, name, s) for s in seeds])
        except Exception as e:                      # keep the sweep going; record the failure
            print("  %-18s FAILED: %s" % (name, e))
            continue
        row = {"model": name,
               "cold_acc": round(float(cold[:, 0].mean()), 4), "cold_acc_std": round(float(cold[:, 0].std()), 4),
               "cold_auc": round(float(np.nanmean(cold[:, 1])), 4), "cold_auc_std": round(float(np.nanstd(cold[:, 1])), 4),
               "infed_acc": round(float(inf[:, 0].mean()), 4), "infed_acc_std": round(float(inf[:, 0].std()), 4),
               "infed_auc": round(float(np.nanmean(inf[:, 1])), 4), "infed_auc_std": round(float(np.nanstd(inf[:, 1])), 4),
               "sec": round(time.time() - t0, 1)}
        summary["rows"].append(row)
        with open(out, "w") as f:
            json.dump(summary, f, indent=2)
        pk = row["cold_auc"] if primary == "auc" else row["cold_acc"]
        print("  %-18s cold_acc=%.3f cold_auc=%.3f  [%.0fs]  primary=%.3f" % (
            name, row["cold_acc"], row["cold_auc"], row["sec"], pk))

    pk = "cold_auc" if primary == "auc" else "cold_acc"
    summary["rows"].sort(key=lambda r: -r[pk])
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print("BEST-of-roster on LLM bank (%s): %s = %.4f" % (pk, summary["rows"][0]["model"], summary["rows"][0][pk]))
    print("JSON ->", out)
    return summary


if __name__ == "__main__":
    a = [x for x in sys.argv[1:]]
    tasks = [a[0]] if a and a[0] in ("milk", "tomato") else ["milk", "tomato"]
    ns = int(a[1]) if len(a) > 1 else 5
    for t in tasks:
        run_task(t, nseeds=ns)
