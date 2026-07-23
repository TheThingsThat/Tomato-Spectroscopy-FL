"""exp_027 — universal model vs best classical on the IN-FED protocol (both tasks, 5 seeds).

Cold-transfer is capped for tomato by concept shift. IN-FED (per-client stratified 70/30, no cross-client
shift) is the saturated regime. Question: does the universal recipe (SNV:bspline+smooth -> PLS-DA16) beat the
best classical on BOTH in-fed? Apples-to-apples, same splits per seed.
  classical: tomato = bspline -> svm-linear; milk = band-math(dsl) -> svm-linear (each task's in-fed best).
Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_027_infed_compare.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.exp_021_universal_search import feats, build, get_task
from research_loop.exp_020_model_benchmark import fit_score

BAR_METRIC = {"milk": "auc", "tomato": "acc"}
UNI = {"kind": "plsda", "model": "plsda", "rep": "snv:bspline+smooth", "hp": {"n_comp": 16}}
CLASSICAL = {"milk": {"kind": "sklearn", "model": "svm_linear", "rep": "dsl_bank"},
             "tomato": {"kind": "sklearn", "model": "svm_linear", "rep": "bspline"}}


def infed_metric(spec, task, seeds=range(5), tf=0.3):
    X, y, g, wl, primary = get_task(task)
    F = feats(task, spec["rep"])[0]
    metric = BAR_METRIC[task]; out = []
    for seed in seeds:
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
        tr = ~te
        pred, s = fit_score(build(spec, seed), spec.get("model", spec["kind"]), F[tr], y[tr], F[te])
        out.append(roc_auc_score(y[te], s) if metric == "auc" else accuracy_score(y[te], pred))
    return float(np.mean(out)), float(np.std(out))


def main():
    print("=== exp_027 IN-FED: universal (SNV:bspline+smooth->PLS-DA16) vs best classical, 5 seeds ===")
    res = {}
    for task in ("milk", "tomato"):
        um, us = infed_metric(UNI, task); cm, cs = infed_metric(CLASSICAL[task], task)
        res[task] = {"metric": BAR_METRIC[task], "universal": round(um, 4), "universal_std": round(us, 4),
                     "classical": round(cm, 4), "classical_std": round(cs, 4),
                     "universal_beats": bool(um > cm)}
        print("  %-7s in-fed %s: universal %.4f±%.4f  vs classical %.4f±%.4f  -> %s" % (
            task, BAR_METRIC[task], um, us, cm, cs, "UNIVERSAL BEATS" if um > cm else "classical better"))
    res["universal_beats_both_infed"] = bool(res["milk"]["universal_beats"] and res["tomato"]["universal_beats"])
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_027_infed_compare")
    os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, "metrics.json"), "w"), indent=2, default=str)
    print("  universal beats classical on BOTH in-fed:", res["universal_beats_both_infed"])
    print("JSON ->", os.path.join(od, "metrics.json"))
    return res


if __name__ == "__main__":
    main()
