"""exp_023 — HONEST nested-CV validation of the beats-both ensemble (no test-tuning).

exp_022 found a score-fusion ensemble (wA·plsda[snv:bspline] + (1-wA)·plsda[snv:bspline+smooth]) that beats
classical on BOTH tasks at wA≈0.60-0.65 — BUT wA was chosen on the cold-LOTO TEST folds (leakage, the same
trap exp_014 caught). This re-selects wA by INNER leave-one-train-client-out CV (train only), refits, and
predicts the held client. n_comp fixed a priori (A=12, B=16). If honest cold still beats both bars
(milk AUC 0.769, tomato acc 0.889), the universal beats-both model is REAL; else it was test-tuning.
Also per-sample McNemar for tomato (acc) vs the classical B-spline+SVM reference. 5 seeds.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_023_nested_ensemble.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from research_loop.exp_021_universal_search import feats, build, BARS, get_task
from research_loop.exp_020_model_benchmark import fit_score, dual_groups
from tomato_fl.bspline_features import compute_bspline_matrix

A = {"kind": "plsda", "model": "plsda", "rep": "snv:bspline", "hp": {"n_comp": 12}}
B = {"kind": "plsda", "model": "plsda", "rep": "snv:bspline+smooth", "hp": {"n_comp": 16}}
WA_GRID = (0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80)


def fused_score(FA, FB, y, trm, tem, wa, seed):
    def zs(member, F):
        _, s_te = fit_score(build(member, seed), "plsda", F[trm], y[trm], F[tem])
        _, s_tr = fit_score(build(member, seed), "plsda", F[trm], y[trm], F[trm])
        mu, sd = float(np.mean(s_tr)), float(np.std(s_tr) + 1e-9)
        return (np.asarray(s_te, float) - mu) / sd
    return wa * zs(A, FA) + (1 - wa) * zs(B, FB)


def pick_wa_cold(FA, FB, y, g, train_clients, metric, seed):
    duals = [c for c in train_clients if len(np.unique(y[g == c])) == 2]
    if len(duals) < 2:
        return 0.6
    best_wa, best = 0.6, -1.0
    for wa in WA_GRID:
        sc = []
        for h in duals:
            trm = np.isin(g, [c for c in train_clients if c != h]); tem = (g == h)
            s = fused_score(FA, FB, y, trm, tem, wa, seed)
            sc.append(roc_auc_score(y[tem], s) if metric == "auc" else accuracy_score(y[tem], (s > 0).astype(int)))
        m = float(np.mean(sc))
        if m > best + 1e-9:
            best, best_wa = m, wa
    return best_wa


def nested_cold(task, nseeds=5, fixed_wa=None):
    X, y, g, wl, primary = get_task(task)
    metric = BARS[task]["metric"]
    FA = feats(task, A["rep"])[0]; FB = feats(task, B["rep"])[0]
    per_seed, chosen = [], []
    pooled_pred = None
    for seed in range(nseeds):
        pred = np.full(len(y), -1); accs, aucs = [], []
        for h in dual_groups(y, g):
            train_clients = [c for c in np.unique(g) if c != h]
            wa = fixed_wa if fixed_wa is not None else pick_wa_cold(FA, FB, y, g, train_clients, metric, seed)
            trm, tem = (g != h), (g == h)
            s = fused_score(FA, FB, y, trm, tem, wa, seed)
            pred[tem] = (s > 0).astype(int)
            accs.append(accuracy_score(y[tem], pred[tem]))
            aucs.append(roc_auc_score(y[tem], s) if len(np.unique(y[tem])) == 2 else np.nan)
            chosen.append(wa)
        per_seed.append(np.nanmean(aucs) if metric == "auc" else np.mean(accs))
        if seed == 0:
            pooled_pred = pred.copy()
    return float(np.mean(per_seed)), float(np.std(per_seed)), chosen, pooled_pred, y, g


def classical_tomato_pred(task="tomato"):
    X, y, g, wl, primary = get_task(task)
    F, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    pred = np.full(len(y), -1)
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        pred[te] = make_pipeline(StandardScaler(), SVC(kernel="linear")).fit(F[tr], y[tr]).predict(F[te])
    return pred, y, g


def main():
    out = {"exp": "exp_023_nested_ensemble", "members": {"A": A, "B": B}, "wa_grid": list(WA_GRID)}
    print("=== exp_023 HONEST nested-CV ensemble (wA inner-CV selected; bars milk 0.769 tomato 0.889) ===")
    res = {}
    for task in ("milk", "tomato"):
        mean, std, chosen, pred, y, g = nested_cold(task, nseeds=5)
        bar = BARS[task]["cold"]; gap = mean - bar
        res[task] = {"cold": round(mean, 4), "cold_std": round(std, 4), "bar": bar, "gap": round(gap, 4),
                     "beats": bool(gap > 0), "wa_hist": {str(w): chosen.count(w) for w in WA_GRID}}
        print("  %-7s nested cold %s = %.4f ± %.4f  (bar %.3f, gap %+.4f) %s" % (
            task, BARS[task]["metric"], mean, std, bar, gap, "BEATS" if gap > 0 else "misses"))
        print("          wA chosen (inner-CV):", res[task]["wa_hist"])
    # McNemar tomato vs classical
    _, _, _, epred, y, g = nested_cold("tomato", nseeds=1)
    cpred, _, _ = classical_tomato_pred()
    m = g != "Tray2"
    ce, cc = (epred[m] == y[m]), (cpred[m] == y[m])
    n10 = int((cc & ~ce).sum()); n01 = int((~cc & ce).sum())
    stat = (abs(n10 - n01) - 1) ** 2 / max(1, n10 + n01); p = float(chi2.sf(stat, 1))
    res["tomato_mcnemar_vs_classical"] = {"classical_only": n10, "ensemble_only": n01, "p": round(p, 4)}
    out["results"] = res
    out["beats_both_honest"] = bool(res["milk"]["beats"] and res["tomato"]["beats"])
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_023_nested_ensemble")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "metrics.json"), "w"), indent=2, default=str)
    print("  tomato McNemar vs classical: classical_only=%d ensemble_only=%d p=%.4f" % (n10, n01, p))
    print(">>> HONEST BEATS BOTH:", "YES" if out["beats_both_honest"] else "NO")
    print("JSON ->", os.path.join(od, "metrics.json"))
    return out


if __name__ == "__main__":
    main()
