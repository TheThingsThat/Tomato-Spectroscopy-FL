"""exp_025 — per-fold MSC / EMSC scatter correction (train-fit) vs row-independent SNV, for the universal model.

SNV (row-independent) is the universal winner's preprocessing. MSC/EMSC are the train-fit chemometric
alternatives (reference = TRAIN-mean spectrum; EMSC adds a polynomial baseline). Fit per fold on train only
(leakage-clean). Tests whether train-fit scatter correction beats SNV on the universal recipe
(→ bspline(10)+smooth → PLS-DA16), both tasks, cold-LOTO. If MSC/EMSC clearly beats SNV on both, update the
recommended preprocessing; else SNV stands.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_025_perfold_msc.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.sweep import load_task, smooth_bank
from tomato_fl.bspline_features import compute_bspline_matrix

BARS = {"milk": ("auc", 0.769), "tomato": ("acc", 0.889)}


def snv(Xtr, Xte):
    f = lambda X: (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    return f(Xtr), f(Xte)


def msc(Xtr, Xte):
    ref = Xtr.mean(0)
    def corr(X):
        out = np.empty_like(X)
        for i in range(X.shape[0]):
            b, a = np.polyfit(ref, X[i], 1)
            out[i] = (X[i] - a) / (b if abs(b) > 1e-9 else 1e-9)
        return out
    return corr(Xtr), corr(Xte)


def emsc(Xtr, Xte, wl):
    ref = Xtr.mean(0)
    w = (wl - wl.mean()) / (wl.std() + 1e-9)
    M = np.column_stack([np.ones_like(ref), ref, w, w ** 2])       # baseline + ref
    P = np.linalg.pinv(M)
    def corr(X):
        out = np.empty_like(X)
        for i in range(X.shape[0]):
            c = P @ X[i]
            b = c[1] if abs(c[1]) > 1e-9 else 1e-9
            out[i] = (X[i] - c[0] - c[2] * w - c[3] * w ** 2) / b
        return out
    return corr(Xtr), corr(Xte)


def feat(Xpp, wl, task):
    Fb, _ = compute_bspline_matrix(Xpp, wl, n_basis=10, spectrum_norm="mean")
    Fs, _ = smooth_bank(task, Xpp, wl)
    return np.nan_to_num(np.column_stack([Fb, Fs]), nan=0.0, posinf=0.0, neginf=0.0)


def cold(task, prep):
    X, y, g, wl, primary = load_task(task)
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g); wl = np.asarray(wl, float)
    metric = BARS[task][0]
    duals = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    fold = []
    for h in duals:
        tr, te = g != h, g == h
        if prep == "snv":
            Xtr, Xte = snv(X[tr], X[te])
        elif prep == "msc":
            Xtr, Xte = msc(X[tr], X[te])
        else:
            Xtr, Xte = emsc(X[tr], X[te], wl)
        Ftr, Fte = feat(Xtr, wl, task), feat(Xte, wl, task)
        nc = min(16, Ftr.shape[1], max(1, Ftr.shape[0] - 1))
        pls = PLSRegression(n_components=nc).fit(Ftr, y[tr].astype(float))
        s = pls.predict(Fte).ravel()
        fold.append(roc_auc_score(y[te], s) if metric == "auc" and len(np.unique(y[te])) == 2
                    else accuracy_score(y[te], (s > 0.5).astype(int)))
    return float(np.mean(fold))


def main():
    out = {"exp": "exp_025_perfold_msc", "bars": BARS, "results": {}}
    print("=== exp_025 per-fold scatter correction (-> bspline+smooth -> PLS-DA16), cold-LOTO ===")
    for task in ("milk", "tomato"):
        row = {}
        for prep in ("snv", "msc", "emsc"):
            row[prep] = round(cold(task, prep), 4)
        out["results"][task] = row
        bar = BARS[task][1]
        print("  %-7s (bar %.3f): %s" % (task, bar, {k: "%.4f%s" % (v, " BEATS" if v > bar else "") for k, v in row.items()}))
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_025_perfold_msc")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "metrics.json"), "w"), indent=2)
    print("JSON ->", os.path.join(od, "metrics.json"))
    return out


if __name__ == "__main__":
    main()
