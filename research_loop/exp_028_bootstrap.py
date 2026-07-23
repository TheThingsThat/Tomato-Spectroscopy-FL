"""exp_028 — bootstrap 95% CIs + paired bootstrap for the universal model vs classical (cold-transfer).

Quantifies the milk WIN and tomato TIE rigorously. For each task, pool cold-LOTO test predictions/scores for
the universal recipe (SNV:bspline+smooth -> PLS-DA16) and the task's best classical (tomato: bspline->svm;
milk: band-math->svm). Bootstrap the pooled test samples (2000x, paired) -> 95% CI on each metric and on the
difference, plus P(universal > classical). Leakage-clean (models fit on train folds; bootstrap only resamples
the fixed test predictions).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_028_bootstrap.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.exp_021_universal_search import feats, build, get_task
from research_loop.exp_020_model_benchmark import fit_score, dual_groups

UNI = {"kind": "plsda", "model": "plsda", "rep": "snv:bspline+smooth", "hp": {"n_comp": 16}}
CLASSICAL = {"tomato": {"kind": "sklearn", "model": "svm_linear", "rep": "bspline"},
             "milk": {"kind": "sklearn", "model": "svm_linear", "rep": "dsl_bank"}}
METRIC = {"milk": "auc", "tomato": "acc"}


def pooled_cold(spec, task):
    X, y, g, wl, primary = get_task(task)
    F = feats(task, spec["rep"])[0]
    pred = np.full(len(y), -1); score = np.full(len(y), np.nan); mask = np.zeros(len(y), bool)
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        p, s = fit_score(build(spec, 0), spec.get("model", spec["kind"]), F[tr], y[tr], F[te])
        pred[te] = p; score[te] = s; mask[te] = True
    return pred, score, mask, y


def boot(task, reps=2000):
    metric = METRIC[task]
    up, us, m, y = pooled_cold(UNI, task)
    cp, cs, _, _ = pooled_cold(CLASSICAL[task], task)
    idx = np.where(m)[0]; yt = y[idx]
    def met(sel, pred, score):
        yy = y[sel]
        if metric == "auc":
            return roc_auc_score(yy, score[sel]) if len(np.unique(yy)) == 2 else np.nan
        return accuracy_score(yy, pred[sel])
    u0, c0 = met(idx, up, us), met(idx, cp, cs)
    rng = np.random.default_rng(0)
    du, dc, dd = [], [], []
    for _ in range(reps):
        bs = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[bs])) < 2:
            continue
        uu, cc = met(bs, up, us), met(bs, cp, cs)
        du.append(uu); dc.append(cc); dd.append(uu - cc)
    du, dc, dd = np.array(du), np.array(dc), np.array(dd)
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return {"metric": metric, "universal": round(float(u0), 4), "universal_CI": ci(du),
            "classical": round(float(c0), 4), "classical_CI": ci(dc),
            "diff_uni_minus_classical": round(float(np.mean(dd)), 4), "diff_CI": ci(dd),
            "P(universal>classical)": round(float(np.mean(dd > 0)), 4)}


def main():
    out = {"exp": "exp_028_bootstrap", "reps": 2000, "results": {}}
    print("=== exp_028 bootstrap 95% CIs (universal vs classical, cold-transfer, 2000x paired) ===")
    for task in ("milk", "tomato"):
        r = boot(task); out["results"][task] = r
        print("  %-7s %s: universal %.3f %s | classical %.3f %s | diff %+.3f %s | P(uni>clf)=%.3f" % (
            task, r["metric"], r["universal"], r["universal_CI"], r["classical"], r["classical_CI"],
            r["diff_uni_minus_classical"], r["diff_CI"], r["P(universal>classical)"]))
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_028_bootstrap")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "metrics.json"), "w"), indent=2, default=str)
    print("JSON ->", os.path.join(od, "metrics.json"))
    return out


if __name__ == "__main__":
    main()
