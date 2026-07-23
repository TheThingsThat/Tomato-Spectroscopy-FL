"""exp_024 — META-STACKING of the two PLS-DA views (leakage-clean) — the last honest beats-both attempt.

exp_023 showed a FIXED fusion weight can't be honestly selected for tomato. A stacking meta-learner is more
flexible: for each held-out client, build a meta-training set from OUT-OF-FOLD predictions on the training
clients (leave-one-train-client-out), train a tiny meta-model (logistic on the 2 view scores), then apply it
to the held client's view scores. No test leakage (meta trained only on training-client OOF preds). If this
honestly beats BOTH bars (milk AUC 0.769, tomato acc 0.889), stacking is the universal beats-both model; else
the concept-shift ceiling stands. 5 seeds, both tasks; McNemar tomato vs classical.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_024_stacking.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.exp_021_universal_search import feats, build, BARS, get_task
from research_loop.exp_020_model_benchmark import fit_score, dual_groups

A = {"kind": "plsda", "model": "plsda", "rep": "snv:bspline", "hp": {"n_comp": 12}}
B = {"kind": "plsda", "model": "plsda", "rep": "snv:bspline+smooth", "hp": {"n_comp": 16}}


def view_score(member, F, y, trm, tem, seed):
    _, s_te = fit_score(build(member, seed), "plsda", F[trm], y[trm], F[tem])
    _, s_tr = fit_score(build(member, seed), "plsda", F[trm], y[trm], F[trm])
    mu, sd = float(np.mean(s_tr)), float(np.std(s_tr) + 1e-9)
    return (np.asarray(s_te, float) - mu) / sd


def stack_cold(task, nseeds=5):
    X, y, g, wl, primary = get_task(task)
    metric = BARS[task]["metric"]
    FA = feats(task, A["rep"])[0]; FB = feats(task, B["rep"])[0]
    clients = list(np.unique(g))
    per_seed, pooled_pred = [], None
    for seed in range(nseeds):
        pred = np.full(len(y), -1); accs, aucs = [], []
        for held in dual_groups(y, g):
            train_clients = [c for c in clients if c != held]
            # meta-training via leave-one-train-client-out OOF
            mX, mY = [], []
            for inner in [c for c in train_clients if len(np.unique(y[g == c])) == 2]:
                itr = np.isin(g, [c for c in train_clients if c != inner]); ite = (g == inner)
                sa = view_score(A, FA, y, itr, ite, seed); sb = view_score(B, FB, y, itr, ite, seed)
                mX.append(np.column_stack([sa, sb])); mY.append(y[ite])
            mX = np.vstack(mX); mY = np.concatenate(mY)
            meta = LogisticRegression(max_iter=2000, class_weight="balanced").fit(mX, mY)
            # held prediction: views fit on ALL train_clients
            trm, tem = (g != held), (g == held)
            sa = view_score(A, FA, y, trm, tem, seed); sb = view_score(B, FB, y, trm, tem, seed)
            hX = np.column_stack([sa, sb])
            prob = meta.predict_proba(hX)[:, 1]
            pred[tem] = (prob > 0.5).astype(int)
            accs.append(accuracy_score(y[tem], pred[tem]))
            aucs.append(roc_auc_score(y[tem], prob) if len(np.unique(y[tem])) == 2 else np.nan)
        per_seed.append(np.nanmean(aucs) if metric == "auc" else np.mean(accs))
        if seed == 0:
            pooled_pred = pred.copy()
    return float(np.mean(per_seed)), float(np.std(per_seed)), pooled_pred, y, g


def main():
    from research_loop.exp_023_nested_ensemble import classical_tomato_pred
    res = {}
    print("=== exp_024 meta-stacking (honest OOF; bars milk 0.769 tomato 0.889) ===")
    for task in ("milk", "tomato"):
        mean, std, pred, y, g = stack_cold(task, 5)
        bar = BARS[task]["cold"]; gap = mean - bar
        res[task] = {"cold": round(mean, 4), "std": round(std, 4), "bar": bar, "gap": round(gap, 4),
                     "beats": bool(gap > 0)}
        print("  %-7s stacked cold %s = %.4f ± %.4f (bar %.3f, gap %+.4f) %s" % (
            task, BARS[task]["metric"], mean, std, bar, gap, "BEATS" if gap > 0 else "misses"))
    _, _, epred, y, g = stack_cold("tomato", 1)
    cpred, _, _ = classical_tomato_pred()
    m = g != "Tray2"
    ce, cc = (epred[m] == y[m]), (cpred[m] == y[m])
    n10 = int((cc & ~ce).sum()); n01 = int((~cc & ce).sum())
    stat = (abs(n10 - n01) - 1) ** 2 / max(1, n10 + n01); p = float(chi2.sf(stat, 1))
    res["tomato_mcnemar_vs_classical"] = {"classical_only": n10, "stack_only": n01, "p": round(p, 4)}
    res["beats_both_honest"] = bool(res["milk"]["beats"] and res["tomato"]["beats"])
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_024_stacking")
    os.makedirs(od, exist_ok=True)
    json.dump({"exp": "exp_024_stacking", "members": {"A": A, "B": B}, "results": res},
              open(os.path.join(od, "metrics.json"), "w"), indent=2, default=str)
    print("  tomato McNemar vs classical: classical_only=%d stack_only=%d p=%.4f" % (n10, n01, p))
    print(">>> HONEST BEATS BOTH:", "YES" if res["beats_both_honest"] else "NO")
    print("JSON ->", os.path.join(od, "metrics.json"))
    return res


if __name__ == "__main__":
    main()
