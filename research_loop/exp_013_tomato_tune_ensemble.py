"""exp_013 (tomato beat-both loop) — fine tuning at the razor's edge + decision-level ensemble.

Frontier after exp_010-012: snv:bspline=(cold 0.8898, in-fed 0.9173); mean:bspline=(0.8887, 0.9196).
They differ by ~1 sample. To clear BOTH bars at once, try the levers that could give a small SIMULTANEOUS
lift without the usual cold<->in-fed tradeoff:

  (A) partial-SNV alpha: Xn = (X - mean) / (std^alpha).  alpha=0 -> mean-norm, alpha=1 -> full SNV.
      An intermediate alpha may sit above BOTH bars (mean-norm holds in-fed, SNV holds Tray1).
  (B) n_basis of the B-spline (8..14) under snv/mean.
  (C) head: linear SVM (C sweep), logistic (C sweep), LDA, PLS-DA (n_comp) — a better transfer head.
  (D) decision-level ensemble: average decision_function of snv:bspline:svm + mean:bspline:svm
      (Tray1 from SNV, in-fed/Tray3 from mean) — the two views disagree on different folds.

All preprocessing train-fit per fold; row-independent -> leakage-clean. Reports every config that clears
BOTH bars, with pooled McNemar vs the classical reference (so we know if a beat is real or 1-sample noise).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_013_tomato_tune_ensemble.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import chi2
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain

SEEDS = (0, 1, 2)
BAR_COLD, BAR_INFED = 0.8887, 0.9196


def partial_snv(X, alpha):
    mu = X.mean(1, keepdims=True); sd = X.std(1, keepdims=True) + 1e-9
    return (X - mu) / (sd ** alpha)


def bspline_block(Xpp, wl, nb):
    F, _ = compute_bspline_matrix(Xpp, wl, n_basis=nb, spectrum_norm="none")
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def head(name):
    if name.startswith("svm"):
        C = float(name.split(":")[1])
        return make_pipeline(StandardScaler(), SVC(kernel="linear", C=C))
    if name.startswith("logit"):
        C = float(name.split(":")[1])
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    if name == "lda":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    if name.startswith("pls"):
        return ("pls", int(name.split(":")[1]))
    raise ValueError(name)


def fit_predict(h, Ftr, ytr, Fte):
    if isinstance(h, tuple):
        clf = PLSRegression(n_components=min(h[1], Ftr.shape[1])).fit(Ftr, ytr.astype(float))
        s = clf.predict(Fte).ravel()
        return (s > 0.5).astype(int), s
    clf = h.fit(Ftr, ytr)
    pred = clf.predict(Fte)
    s = clf.decision_function(Fte) if hasattr(clf, "decision_function") else clf.predict_proba(Fte)[:, 1]
    return pred.astype(int), s


def cold(build_head, X, y, g, wl, dual, alpha, nb, hd):
    pred = np.full(len(y), -1); perfold = {}
    for h in dual:
        tr, te = g != h, g == h
        Ftr = bspline_block(partial_snv(X[tr], alpha), wl, nb)
        Fte = bspline_block(partial_snv(X[te], alpha), wl, nb)
        pred[te], _ = fit_predict(head(hd), Ftr, y[tr], Fte)
        perfold[h] = float(accuracy_score(y[te], pred[te]))
    return pred, perfold


def infed(X, y, g, wl, alpha, nb, hd, seeds=SEEDS, tf=0.3):
    accs = []
    for seed in seeds:
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
        tr = ~te
        Ftr = bspline_block(partial_snv(X[tr], alpha), wl, nb)
        Fte = bspline_block(partial_snv(X[te], alpha), wl, nb)
        pred, _ = fit_predict(head(hd), Ftr, y[tr], Fte)
        accs.append(accuracy_score(y[te], pred))
    return float(np.mean(accs))


# ------- decision-level ensemble of snv:bspline:svm + mean:bspline:svm
def _score_fold(X, y, g, wl, alpha, nb, tr, te):
    Ftr = bspline_block(partial_snv(X[tr], alpha), wl, nb)
    Fte = bspline_block(partial_snv(X[te], alpha), wl, nb)
    clf = make_pipeline(StandardScaler(), SVC(kernel="linear")).fit(Ftr, y[tr])
    return clf.decision_function(Fte)


def ensemble_cold(X, y, g, wl, dual, nb=10):
    pred = np.full(len(y), -1); perfold = {}
    for h in dual:
        tr, te = g != h, g == h
        s = _score_fold(X, y, g, wl, 1.0, nb, tr, te) + _score_fold(X, y, g, wl, 0.0, nb, tr, te)
        pred[te] = (s > 0).astype(int)
        perfold[h] = float(accuracy_score(y[te], pred[te]))
    return pred, perfold


def ensemble_infed(X, y, g, wl, nb=10, seeds=SEEDS, tf=0.3):
    accs = []
    for seed in seeds:
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
        tr = ~te
        s = _score_fold(X, y, g, wl, 1.0, nb, tr, te) + _score_fold(X, y, g, wl, 0.0, nb, tr, te)
        accs.append(accuracy_score(y[te], (s > 0).astype(int)))
    return float(np.mean(accs))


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
    pred_ref, _ = cold(None, X, y, g, wl, dual, 0.0, 10, "svm:1.0")   # mean-norm bspline svm = classical ref

    configs = []
    for alpha in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        for nb in (8, 10, 12):
            for hd in ("svm:1.0", "svm:0.5", "svm:2.0", "logit:1.0", "lda", "pls:8"):
                configs.append(("partialsnv", alpha, nb, hd))

    rows = []
    for kind, alpha, nb, hd in configs:
        pred, perfold = cold(None, X, y, g, wl, dual, alpha, nb, hd)
        c = float(np.mean(list(perfold.values())))
        i = infed(X, y, g, wl, alpha, nb, hd)
        if c > BAR_COLD - 0.01 or i > BAR_INFED - 0.005:      # only keep near-frontier configs
            n10, n01, p = mcnemar(pred_ref, pred, y, m)
            rows.append({"kind": "a=%.2f nb=%d %s" % (alpha, nb, hd), "cold_acc": round(c, 4),
                         "infed_acc": round(i, 4), "perfold": {k: round(v, 3) for k, v in perfold.items()},
                         "mcnemar_p": round(p, 4),
                         "beats_both": bool(c > BAR_COLD + 1e-9 and i > BAR_INFED + 1e-9)})

    # ensemble
    for nb in (8, 10, 12):
        pred, perfold = ensemble_cold(X, y, g, wl, dual, nb)
        c = float(np.mean(list(perfold.values()))); i = ensemble_infed(X, y, g, wl, nb)
        n10, n01, p = mcnemar(pred_ref, pred, y, m)
        rows.append({"kind": "ensemble(snv+mean) nb=%d" % nb, "cold_acc": round(c, 4),
                     "infed_acc": round(i, 4), "perfold": {k: round(v, 3) for k, v in perfold.items()},
                     "mcnemar_p": round(p, 4),
                     "beats_both": bool(c > BAR_COLD + 1e-9 and i > BAR_INFED + 1e-9)})

    rows.sort(key=lambda r: -(min(r["cold_acc"] - BAR_COLD, r["infed_acc"] - BAR_INFED)))
    winners = [r for r in rows if r["beats_both"]]
    summary = {"exp": "exp_013_tomato_tune_ensemble", "bar_cold": BAR_COLD, "bar_infed": BAR_INFED,
               "n_configs": len(configs) + 3, "beat_both": [r["kind"] for r in winners], "rows": rows[:40]}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_013_tomato_tune_ensemble")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("=== exp_013 tune+ensemble (bars cold>%.4f in-fed>%.4f) — near-frontier configs ===" % (BAR_COLD, BAR_INFED))
    print("config                        cold    in-fed  McN-p   Tray1 Tray3  both")
    for r in rows[:28]:
        pf = r["perfold"]
        print("  %-28s  %.4f  %.4f  %.4f  %.3f %.3f  %s" % (
            r["kind"], r["cold_acc"], r["infed_acc"], r["mcnemar_p"],
            pf.get("Tray1", float("nan")), pf.get("Tray3", float("nan")),
            "<<< BEATS BOTH" if r["beats_both"] else ""))
    print("\nBEAT-BOTH configs:", winners and [r["kind"] for r in winners] or "NONE")
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
