"""exp_029 — clean component ablation of the universal recipe (what does each piece buy?).

Recipe = SNV? x smooth? x head{PLS-DA, LDA} on B-spline(10), both tasks, cold-LOTO (per-fold-mean primary).
Isolates the contribution of (1) SNV scatter correction, (2) the smooth-window features, (3) the latent head.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_029_ablation.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.exp_021_universal_search import feats, build, get_task
from research_loop.exp_020_model_benchmark import fit_score, dual_groups

METRIC = {"milk": "auc", "tomato": "acc"}


def cold(spec, task):
    X, y, g, wl, primary = get_task(task)
    F = feats(task, spec["rep"])[0]
    fold = []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        p, s = fit_score(build(spec, 0), spec.get("model", spec["kind"]), F[tr], y[tr], F[te])
        fold.append(roc_auc_score(y[te], s) if METRIC[task] == "auc" and len(np.unique(y[te])) == 2
                    else accuracy_score(y[te], p))
    return round(float(np.mean(fold)), 4)


def main():
    rows = []
    for snv in (False, True):
        for smooth in (False, True):
            rep = ("snv:" if snv else "") + ("bspline+smooth" if smooth else "bspline")
            for head in ("plsda", "lda"):
                spec = ({"kind": "plsda", "model": "plsda", "rep": rep, "hp": {"n_comp": 16}} if head == "plsda"
                        else {"kind": "sklearn", "model": "lda", "rep": rep})
                rows.append({"snv": snv, "smooth": smooth, "head": head,
                             "milk_auc": cold(spec, "milk"), "tomato_acc": cold(spec, "tomato")})
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_029_ablation")
    os.makedirs(od, exist_ok=True)
    json.dump({"exp": "exp_029_ablation", "rows": rows}, open(os.path.join(od, "metrics.json"), "w"), indent=2)

    print("=== exp_029 universal-recipe ablation (cold-LOTO; milk AUC / tomato acc) ===")
    print("  SNV  smooth  head    milk_AUC  tomato_ACC")
    for r in rows:
        print("  %-4s %-6s  %-6s  %.3f     %.3f" % (
            "on" if r["snv"] else "off", "on" if r["smooth"] else "off", r["head"],
            r["milk_auc"], r["tomato_acc"]))
    # deltas
    def get(snv, smooth, head, task):
        for r in rows:
            if r["snv"] == snv and r["smooth"] == smooth and r["head"] == head:
                return r["milk_auc"] if task == "milk" else r["tomato_acc"]
    print("\ncontributions (PLS-DA head):")
    print("  +SNV     : milk %+.3f / tomato %+.3f" % (
        get(True, True, "plsda", "milk") - get(False, True, "plsda", "milk"),
        get(True, True, "plsda", "tomato") - get(False, True, "plsda", "tomato")))
    print("  +smooth  : milk %+.3f / tomato %+.3f" % (
        get(True, True, "plsda", "milk") - get(True, False, "plsda", "milk"),
        get(True, True, "plsda", "tomato") - get(True, False, "plsda", "tomato")))
    print("JSON ->", os.path.join(od, "metrics.json"))
    return rows


if __name__ == "__main__":
    main()
