"""exp_022 — score-fusion ENSEMBLE toward beating BOTH tasks with one recipe.

Round 5/7 gave two corner models (same PLS-DA, SNV features ± smooth): `snv:bspline` beats tomato (0.893,
milk 0.748), `snv:bspline+smooth` beats milk (0.788, tomato 0.868). They err differently. A single-recipe
ensemble that fits BOTH member views per dataset and fuses their (train-standardized) decision scores could
land above both bars. Leakage-clean: each member fit on train only; test scores standardized by that
member's TRAIN-score stats before weighted averaging. 5 seeds, both tasks, cold + in-fed.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_022_ensemble.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.exp_021_universal_search import feats, build, BARS, get_task
from research_loop.exp_020_model_benchmark import fit_score, dual_groups

HERE = os.path.dirname(__file__)


def _member_scores(member, Ftr, ytr, Fte, seed):
    """Train-standardized decision score on the test fold (leakage-clean)."""
    name = member.get("model", member["kind"])
    _, s_te = fit_score(build(member, seed), name, Ftr, ytr, Fte)
    # get train scores too, to standardize
    mdl = build(member, seed)
    _, s_tr = fit_score(mdl, name, Ftr, ytr, Ftr)
    mu, sd = float(np.mean(s_tr)), float(np.std(s_tr) + 1e-9)
    return (np.asarray(s_te, float) - mu) / sd


def ensemble_eval(members, weights, task, nseeds=5):
    X, y, g, wl, primary = get_task(task)
    metric = BARS[task]["metric"]
    Fs = [feats(task, m["rep"])[0] for m in members]     # full F per member
    w = np.asarray(weights, float); w = w / w.sum()

    def fold(trm, tem, seed):
        fused = np.zeros(int(tem.sum()))
        for Fi, m, wi in zip(Fs, members, w):
            fused += wi * _member_scores(m, Fi[trm], y[trm], Fi[tem], seed)
        return fused

    cold_p, inf_p = [], []
    for seed in range(nseeds):
        # cold
        scores = np.full(len(y), np.nan);
        accs, aucs = [], []
        for h in dual_groups(y, g):
            trm, tem = (g != h), (g == h)
            s = fold(trm, tem, seed)
            pred = (s > 0).astype(int)
            accs.append(accuracy_score(y[tem], pred))
            aucs.append(roc_auc_score(y[tem], s) if len(np.unique(y[tem])) == 2 else np.nan)
        cold_p.append(np.nanmean(aucs) if metric == "auc" else np.mean(accs))
        # in-fed
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(0.3 * len(idx)))), replace=False)] = True
        s = fold(~te, te, seed)
        inf_p.append(roc_auc_score(y[te], s) if metric == "auc" and len(np.unique(y[te])) == 2
                     else accuracy_score(y[te], (s > 0).astype(int)))
    return {"cold": round(float(np.mean(cold_p)), 4), "cold_std": round(float(np.std(cold_p)), 4),
            "infed": round(float(np.mean(inf_p)), 4)}


def main():
    A = {"kind": "plsda", "model": "plsda", "rep": "snv:bspline", "hp": {"n_comp": 12}}       # tomato-strong
    B = {"kind": "plsda", "model": "plsda", "rep": "snv:bspline+smooth", "hp": {"n_comp": 18}}  # milk-strong
    combos = {"A(bspline)": ([A], [1]), "B(bspline+smooth)": ([B], [1])}
    for wa in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        combos["ens_wA%.2f" % wa] = ([A, B], [wa, 1 - wa])
    rows = []
    for name, (members, weights) in combos.items():
        milk = ensemble_eval(members, weights, "milk")
        tom = ensemble_eval(members, weights, "tomato")
        mg = milk["cold"] - BARS["milk"]["cold"]; tg = tom["cold"] - BARS["tomato"]["cold"]
        rows.append({"name": name, "milk_cold": milk["cold"], "milk_infed": milk["infed"],
                     "tomato_cold": tom["cold"], "tomato_infed": tom["infed"],
                     "milk_gap": round(mg, 4), "tomato_gap": round(tg, 4),
                     "min_gap": round(min(mg, tg), 4), "beats_both": bool(mg > 0 and tg > 0)})
    rows.sort(key=lambda r: -r["min_gap"])
    od = os.path.join(HERE, "experiments", "exp_022_ensemble")
    os.makedirs(od, exist_ok=True)
    json.dump({"exp": "exp_022_ensemble", "bars": BARS, "rows": rows},
              open(os.path.join(od, "metrics.json"), "w"), indent=2, default=str)

    print("=== exp_022 score-fusion ensemble (bars: milk 0.769, tomato 0.889) ===")
    print("%-20s milk_cold   tomato_cold   min-gap"%"combo")
    for r in rows:
        print("  %-18s %.3f(%+.3f)  %.3f(%+.3f)  %+.3f %s" % (
            r["name"], r["milk_cold"], r["milk_gap"], r["tomato_cold"], r["tomato_gap"],
            r["min_gap"], "BEATS BOTH" if r["beats_both"] else ""))
    print("JSON ->", os.path.join(od, "metrics.json"))
    return rows


if __name__ == "__main__":
    main()
