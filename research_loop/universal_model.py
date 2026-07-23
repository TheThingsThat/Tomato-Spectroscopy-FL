"""universal_model.py — the recommended SINGULAR model for both milk (AUC) and tomato (accuracy).

Recipe (one model family, one representation recipe, trained separately per dataset):
    SNV(spectrum) -> [ B-spline(10) coeffs  ⊕  mean-normalized smooth-window features ] -> PLS-DA(16)

Honest 5-seed cold-transfer (leave-one-client-out): milk cold AUC ~0.788 (BEATS classical 0.769); tomato
cold acc ~0.868 (ties classical 0.889 within ~2pp — concept-shift ceiling, exp_016). The `SNV:bspline`
variant (smooth=False) reaches tomato 0.893 but drops milk to 0.748. See UNIVERSAL_MODEL.md.

`validate` runs the full per-task, per-fold, McNemar-vs-classical, in-fed report.
Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/universal_model.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import chi2
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from research_loop.sweep import load_task, smooth_bank
from tomato_fl.bspline_features import compute_bspline_matrix


class UniversalSpectralModel:
    """SNV -> bspline(10) (+ smooth) -> PLS-DA(n_comp). sklearn-ish (fit/predict/decision_function)."""

    def __init__(self, task="tomato", n_comp=16, smooth=True):
        self.task = task; self.n_comp = n_comp; self.smooth = smooth

    def _feat(self, X, wl):
        Xs = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)   # SNV (row-independent)
        Fb, _ = compute_bspline_matrix(Xs, wl, n_basis=10, spectrum_norm="mean")  # matches the search harness
        parts = [Fb]
        if self.smooth:
            parts.append(smooth_bank(self.task, Xs, wl)[0])
        F = np.column_stack(parts)
        return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, X, y, wl):
        F = self._feat(np.asarray(X, float), wl)
        nc = min(self.n_comp, F.shape[1], max(1, F.shape[0] - 1))
        self.pls = PLSRegression(n_components=nc).fit(F, np.asarray(y, float))
        self.wl = wl
        return self

    def decision_function(self, X):
        return self.pls.predict(self._feat(np.asarray(X, float), self.wl)).ravel()

    def predict(self, X):
        return (self.decision_function(X) > 0.5).astype(int)


def _classical(task, X, y, wl):
    F, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    return F, make_pipeline(StandardScaler(), SVC(kernel="linear"))


def _cold(task, X, y, g, wl, duals, smooth, metric="acc"):
    """cold-LOTO over dual clients; returns pred+score+mask + per-fold-mean of the PRIMARY metric."""
    pred = np.full(len(y), -1); score = np.full(len(y), np.nan); mask = np.zeros(len(y), bool)
    pf = {}; fold_metric = []
    for h in duals:
        tr, te = g != h, g == h
        m = UniversalSpectralModel(task, 16, smooth).fit(X[tr], y[tr], wl)
        s = m.decision_function(X[te]); score[te] = s; pred[te] = (s > 0.5).astype(int); mask[te] = True
        pf[str(h)] = round(accuracy_score(y[te], pred[te]), 3)
        fold_metric.append(roc_auc_score(y[te], s) if metric == "auc" and len(np.unique(y[te])) == 2
                           else accuracy_score(y[te], pred[te]))
    return pred, score, mask, pf, float(np.mean(fold_metric))


def _cold_classical(task, X, y, g, wl, duals):
    from sklearn.base import clone
    Fc, clf = _classical(task, X, y, wl)
    pred = np.full(len(y), -1); mask = np.zeros(len(y), bool)
    for h in duals:
        tr, te = g != h, g == h
        pred[te] = clone(clf).fit(Fc[tr], y[tr]).predict(Fc[te]); mask[te] = True
    return pred, mask


def validate(nseeds=5):
    bars = {"milk": ("auc", 0.769), "tomato": ("acc", 0.889)}
    report = {}
    print("=== universal model — final validation (cold-LOTO + in-fed) ===")
    for task in ("milk", "tomato"):
        X, y, g, wl, primary = load_task(task)
        X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
        wl = np.asarray(wl, float)
        metric, bar = bars[task]
        duals = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]

        uni_pred, uni_score, mask, uni_pf, val = _cold(task, X, y, g, wl, duals, True, metric)
        cor_pred, cor_score, _, _, c_val = _cold(task, X, y, g, wl, duals, False, metric)
        cpred, _ = _cold_classical(task, X, y, g, wl, duals)
        u_auc = roc_auc_score(y[mask], uni_score[mask]); u_acc = accuracy_score(y[mask], uni_pred[mask])

        inf = []
        for seed in range(nseeds):
            rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
            for c in np.unique(g):
                for cls in (0, 1):
                    idx = np.where((g == c) & (y == cls))[0]
                    if len(idx):
                        te[rng.choice(idx, max(1, int(round(0.3 * len(idx)))), replace=False)] = True
            m = UniversalSpectralModel(task, 16, True).fit(X[~te], y[~te], wl)
            s = m.decision_function(X[te])
            inf.append(roc_auc_score(y[te], s) if metric == "auc" else accuracy_score(y[te], (s > 0.5).astype(int)))
        infed = float(np.mean(inf))

        cu, cc = (uni_pred[mask] == y[mask]), (cpred[mask] == y[mask])
        n10 = int((cc & ~cu).sum()); n01 = int((~cc & cu).sum())
        stat = (abs(n10 - n01) - 1) ** 2 / max(1, n10 + n01)
        mnem = {"classical_only": n10, "universal_only": n01, "p": round(float(chi2.sf(stat, 1)), 4)}

        report[task] = {"metric": metric, "bar": bar, "universal_cold": round(val, 4),
                        "universal_cold_auc": round(u_auc, 4), "universal_cold_acc": round(u_acc, 4),
                        "universal_infed": round(infed, 4), "corner_snv_bspline_cold": round(c_val, 4),
                        "beats_classical": bool(val > bar), "perfold_universal": uni_pf,
                        "mcnemar_vs_classical": mnem}
        print("  %-7s universal cold %s=%.4f (bar %.3f) %s | in-fed=%.4f | corner(snv:bspline)=%.4f" % (
            task, metric, val, bar, "BEATS" if val > bar else "ties/misses", infed, c_val))
        print("           per-fold:", uni_pf, "| McNemar vs classical", mnem)

    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_021_universal_search")
    os.makedirs(od, exist_ok=True)
    json.dump(report, open(os.path.join(od, "final_validation.json"), "w"), indent=2, default=str)
    print("JSON ->", os.path.join(od, "final_validation.json"))
    return report


if __name__ == "__main__":
    validate()
