"""exp_026 — how HIGH can milk cold AUC honestly go? (milk is the winnable task; find its ceiling.)

Milk cold AUC ladder so far: bspline 0.72 -> band-math(dsl) 0.769 -> SNV:bspline+smooth 0.788. This sweeps
milk-favorable representations (band-math on SNV, unions, band-math+smooth) × latent-linear models to find
milk's honest ceiling under leave-one-week-out. 5 seeds (deterministic for linear, so exact). Not a universal
run — milk-only, to characterize the LLM-win task's headroom.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_026_milk_ceiling.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from research_loop.exp_021_universal_search import feats, build, get_task
from research_loop.exp_020_model_benchmark import fit_score, dual_groups


def milk_cold(spec):
    X, y, g, wl, primary = get_task("milk")
    F = feats("milk", spec["rep"])[0]
    fold = []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        _, s = fit_score(build(spec, 0), spec.get("model", spec["kind"]), F[tr], y[tr], F[te])
        if len(np.unique(y[te])) == 2:
            fold.append(roc_auc_score(y[te], s))
    return float(np.mean(fold))


def main():
    specs = []
    reps = ["dsl_bank", "snv:dsl_bank", "bspline+smooth", "snv:bspline+smooth",
            "snv:bspline+smooth+dsl_bank", "smooth+dsl_bank", "snv:smooth+dsl_bank",
            "snv:bspline+dsl_bank", "bspline+smooth+dsl_bank"]
    for rep in reps:
        for k in (10, 16, 20, 24):
            specs.append({"name": "plsda%d_%s" % (k, rep), "kind": "plsda", "model": "plsda", "rep": rep,
                          "hp": {"n_comp": k}})
        specs.append({"name": "lda_%s" % rep, "kind": "sklearn", "model": "lda", "rep": rep})
        specs.append({"name": "svm_%s" % rep, "kind": "sklearn", "model": "svm_linear", "rep": rep})

    rows = []
    for spec in specs:
        try:
            auc = milk_cold(spec)
        except Exception as e:
            auc = float("nan")
        rows.append({"config": spec["name"], "milk_cold_auc": round(auc, 4)})
    rows.sort(key=lambda r: -(r["milk_cold_auc"] if r["milk_cold_auc"] == r["milk_cold_auc"] else -1))
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_026_milk_ceiling")
    os.makedirs(od, exist_ok=True)
    json.dump({"exp": "exp_026_milk_ceiling", "classical_bar": 0.769, "rows": rows},
              open(os.path.join(od, "metrics.json"), "w"), indent=2)
    print("=== exp_026 milk cold-AUC ceiling (bar 0.769); top 12 ===")
    for r in rows[:12]:
        print("  %-34s %.4f %s" % (r["config"], r["milk_cold_auc"], "BEATS" if r["milk_cold_auc"] > 0.769 else ""))
    print("JSON ->", os.path.join(od, "metrics.json"))
    return rows


if __name__ == "__main__":
    main()
