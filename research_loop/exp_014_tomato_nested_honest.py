"""exp_014 (tomato beat-both loop) — HONEST nested-CV validation of the partial-SNV win.

exp_013 found partial-SNV (alpha~0.5) -> bspline10 -> linear SVM beats BOTH bars
(cold 0.898>0.8887, in-fed 0.922>0.9196). BUT alpha was chosen by looking at the cold-LOTO TEST folds
= test-set tuning = leakage. This re-evaluates with alpha selected ONLY from training data:

  cold-LOTO: for each held-out tray, pick alpha by leave-one-train-tray-out CV over the 3 training
             trays, refit on all 3, predict the held tray. (alpha never sees the held tray.)
  in-fed:    for each 70/30 split, pick alpha by stratified 5-fold CV on the TRAIN split, refit, test.

Only alpha is tuned; nb=10 and SVM C=1 fixed a priori. If nested cold>0.8887 AND nested in-fed>0.9196,
the beat is real (not test-tuned) and exp_015 makes the LLM the generator of the recipe. If not, the
alpha=0.5 win was an artifact and must be retracted.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_014_tomato_nested_honest.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain

SEEDS = tuple(range(10))          # more seeds for a stable in-fed estimate
BAR_COLD, BAR_INFED = 0.8887, 0.9196
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
NB, C = 10, 1.0


def psnv(X, a):
    mu = X.mean(1, keepdims=True); sd = X.std(1, keepdims=True) + 1e-9
    return (X - mu) / (sd ** a)


def feats(X, a, wl):
    F, _ = compute_bspline_matrix(psnv(X, a), wl, n_basis=NB, spectrum_norm="none")
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="linear", C=C))


def _fit_pred(Xtr, ytr, Xte, a, wl):
    return svm().fit(feats(Xtr, a, wl), ytr).predict(feats(Xte, a, wl))


def pick_alpha_cold(Xtr, ytr, gtr, wl):
    """Leave-one-train-tray-out CV over training trays -> best alpha (train-only)."""
    trays = [t for t in np.unique(gtr) if len(np.unique(ytr[gtr == t])) == 2]
    if len(trays) < 2:
        return 0.0
    best_a, best_s = 0.0, -1.0
    for a in ALPHA_GRID:
        accs = []
        for h in trays:
            itr, ite = gtr != h, gtr == h
            accs.append(accuracy_score(ytr[ite], _fit_pred(Xtr[itr], ytr[itr], Xtr[ite], a, wl)))
        s = float(np.mean(accs))
        if s > best_s + 1e-12:
            best_s, best_a = s, a
    return best_a


def pick_alpha_infed(Xtr, ytr, wl, seed):
    """Stratified 5-fold CV on the train split -> best alpha (train-only)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_a, best_s = 0.0, -1.0
    for a in ALPHA_GRID:
        accs = []
        for itr, ite in skf.split(Xtr, ytr):
            accs.append(accuracy_score(ytr[ite], _fit_pred(Xtr[itr], ytr[itr], Xtr[ite], a, wl)))
        s = float(np.mean(accs))
        if s > best_s + 1e-12:
            best_s, best_a = s, a
    return best_a


def nested_cold(X, y, g, wl, dual, fixed_alpha=None):
    pred = np.full(len(y), -1); perfold = {}; chosen = {}
    for h in dual:
        tr, te = g != h, g == h
        a = fixed_alpha if fixed_alpha is not None else pick_alpha_cold(X[tr], y[tr], g[tr], wl)
        pred[te] = _fit_pred(X[tr], y[tr], X[te], a, wl)
        perfold[h] = float(accuracy_score(y[te], pred[te])); chosen[h] = a
    return pred, perfold, chosen


def nested_infed(X, y, g, wl, seeds=SEEDS, tf=0.3, fixed_alpha=None):
    accs, chosen = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
        tr = ~te
        a = fixed_alpha if fixed_alpha is not None else pick_alpha_infed(X[tr], y[tr], wl, seed)
        accs.append(accuracy_score(y[te], _fit_pred(X[tr], y[tr], X[te], a, wl))); chosen.append(a)
    return float(np.mean(accs)), chosen


def mcnemar(pr, pa, y, mask):
    cr = (pr[mask] == y[mask]); ca = (pa[mask] == y[mask])
    n10 = int((cr & ~ca).sum()); n01 = int((~cr & ca).sum())
    stat = (abs(n10 - n01) - 1) ** 2 / max(1, n10 + n01)
    return n10, n01, float(chi2.sf(stat, 1))


def main():
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    m = g != "Tray2"

    # classical reference: fixed alpha=0 (mean-norm), same nb/C
    pred_ref, perfold_ref, _ = nested_cold(X, y, g, wl, dual, fixed_alpha=0.0)
    cold_ref = float(np.mean(list(perfold_ref.values())))
    infed_ref, _ = nested_infed(X, y, g, wl, fixed_alpha=0.0)

    # nested (honest) partial-SNV, alpha selected train-only
    pred_n, perfold_n, chosen_cold = nested_cold(X, y, g, wl, dual)
    cold_n = float(np.mean(list(perfold_n.values())))
    infed_n, chosen_infed = nested_infed(X, y, g, wl)
    n10, n01, p = mcnemar(pred_ref, pred_n, y, m)

    # also the oracle alpha=0.5 (test-tuned, for reference only — NOT the honest number)
    pred_o, perfold_o, _ = nested_cold(X, y, g, wl, dual, fixed_alpha=0.5)
    cold_o = float(np.mean(list(perfold_o.values())))
    infed_o, _ = nested_infed(X, y, g, wl, fixed_alpha=0.5)

    beats = cold_n > BAR_COLD + 1e-9 and infed_n > BAR_INFED + 1e-9
    summary = {"exp": "exp_014_tomato_nested_honest", "bars": {"cold": BAR_COLD, "infed": BAR_INFED},
               "classical_ref_alpha0": {"cold": round(cold_ref, 4), "infed": round(infed_ref, 4),
                                        "perfold": {k: round(v, 3) for k, v in perfold_ref.items()}},
               "nested_honest": {"cold": round(cold_n, 4), "infed": round(infed_n, 4),
                                 "perfold": {k: round(v, 3) for k, v in perfold_n.items()},
                                 "alpha_chosen_cold": {k: chosen_cold[k] for k in chosen_cold},
                                 "alpha_chosen_infed_counts": {str(a): int(np.sum(np.array(chosen_infed) == a))
                                                               for a in ALPHA_GRID},
                                 "mcnemar_vs_ref": {"n_ref_only": n10, "n_alt_only": n01, "p": round(p, 4)},
                                 "beats_both": bool(beats)},
               "oracle_alpha0.5_testtuned": {"cold": round(cold_o, 4), "infed": round(infed_o, 4)}}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_014_tomato_nested_honest")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== exp_014 HONEST nested-CV validation (alpha train-only; nb=10 C=1) ===")
    print("bars to beat:            cold>%.4f   in-fed>%.4f" % (BAR_COLD, BAR_INFED))
    print("classical (alpha=0):     cold=%.4f   in-fed=%.4f   perfold=%s" % (
        cold_ref, infed_ref, {k: round(v, 3) for k, v in perfold_ref.items()}))
    print("NESTED honest partial-SNV: cold=%.4f   in-fed=%.4f   perfold=%s" % (
        cold_n, infed_n, {k: round(v, 3) for k, v in perfold_n.items()}))
    print("   alpha chosen per held tray:", {k: chosen_cold[k] for k in chosen_cold})
    print("   alpha chosen in-fed counts:", summary["nested_honest"]["alpha_chosen_infed_counts"])
    print("   McNemar vs classical: n_ref_only=%d n_alt_only=%d p=%.4f" % (n10, n01, p))
    print("oracle alpha=0.5 (test-tuned ref): cold=%.4f in-fed=%.4f" % (cold_o, infed_o))
    print("\n>>> HONEST BEAT-BOTH:", "YES" if beats else "NO")
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
