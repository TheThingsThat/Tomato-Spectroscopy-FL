"""exp_007 (tomato-only loop) — 0-API: the SMOOTH representational ceiling.

Tomato's transfer signal is smooth SHAPE (bspline+svm = 0.889). LLM band-math fails; uniform window-means
reach ~0.845. Question: can a RICHER smooth representation the LLM could generate — multi-scale window-
means + 1st/2nd derivatives (Savitzky-Golay-like), mean-normalized, row-independent — approach 0.889?
If yes there's a real LLM path; if it caps ~0.85, B-spline's least-squares fit is genuinely special.

Decisive because it's 0-API and bounds every downstream LLM-smooth idea. Reports cold-LOTO acc for linear
heads + per-sample McNemar of the best smooth bank vs bspline+svm (real power, n=432).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_007_tomato_smooth_ceiling.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import chi2
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain


def smooth_bank(X, wl, halfwidths=(20,), n_win=24, derivs=0, norm=True):
    """Mean-normalized (shape) multi-scale window-means (+ optional 1st/2nd derivatives). Row-indep."""
    Xn = X / (X.mean(axis=1, keepdims=True) + 1e-9) if norm else X
    lo, hi = float(wl.min()), float(wl.max())
    centers = np.linspace(lo + 55, hi - 55, n_win)
    cols = []
    for h in halfwidths:
        M = np.column_stack([(Xn[:, (wl >= c - h) & (wl <= c + h)].mean(axis=1)
                              if ((wl >= c - h) & (wl <= c + h)).any()
                              else Xn[:, int(np.argmin(np.abs(wl - c)))]) for c in centers])
        cols.append(M)
        if derivs >= 1:
            cols.append(np.gradient(M, axis=1))
        if derivs >= 2:
            cols.append(np.gradient(np.gradient(M, axis=1), axis=1))
    return np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)


def heads():
    return {"svm_linear": make_pipeline(StandardScaler(), SVC(kernel="linear")),
            "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "plsda": None}  # plsda handled specially


def cold_predict(F, y, g, dual, head):
    pred = np.full(len(y), -1)
    for h in dual:
        tr, te = g != h, g == h
        if head == "plsda":
            clf = PLSRegression(n_components=min(10, F.shape[1])).fit(F[tr], y[tr].astype(float))
            pred[te] = (clf.predict(F[te]).ravel() > 0.5).astype(int)
        else:
            pred[te] = heads()[head].fit(F[tr], y[tr]).predict(F[te])
    return pred


def main():
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    m = g != "Tray2"

    banks = {
        "bspline10": compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")[0],
        "bspline16": compute_bspline_matrix(X, wl, n_basis=16, spectrum_norm="mean")[0],
        "bspline24": compute_bspline_matrix(X, wl, n_basis=24, spectrum_norm="mean")[0],
        "sm_win24": smooth_bank(X, wl, (20,), 24, 0),
        "sm_win24+slope": smooth_bank(X, wl, (20,), 24, 1),
        "sm_deriv2": smooth_bank(X, wl, (25,), 24, 2),
        "sm_multiscale": smooth_bank(X, wl, (15, 30, 50), 20, 1),
        "sm_rich": smooth_bank(X, wl, (15, 30, 50), 24, 2),
    }
    ref_pred = cold_predict(banks["bspline10"], y, g, dual, "svm_linear")
    ref_acc = accuracy_score(y[m], ref_pred[m])

    rows = []
    best = None
    for name, F in banks.items():
        for hd in ("svm_linear", "plsda", "logistic"):
            pred = cold_predict(F, y, g, dual, hd)
            acc = float(accuracy_score(y[m], pred[m]))
            rows.append({"bank": name, "nfeat": F.shape[1], "head": hd, "cold_acc": round(acc, 4)})
            if not name.startswith("bspline") and (best is None or acc > best["acc"]):
                best = {"bank": name, "head": hd, "acc": acc, "pred": pred}
    rows.sort(key=lambda r: -r["cold_acc"])

    # McNemar: best smooth bank vs bspline10+svm (0.889)
    cb, cs = (ref_pred[m] == y[m]), (best["pred"][m] == y[m])
    n10 = int((cb & ~cs).sum()); n01 = int((~cb & cs).sum())
    stat = (abs(n10 - n01) - 1) ** 2 / max(1, n10 + n01); p = float(chi2.sf(stat, 1))
    verdict = ("indistinguishable" if p > 0.05 else
               ("bspline better" if n10 > n01 else "smooth better"))

    summary = {"exp": "exp_007_tomato_smooth_ceiling", "ref": "bspline10+svm_linear",
               "ref_cold_acc": round(ref_acc, 4), "best_smooth": {k: best[k] for k in ("bank", "head", "acc")},
               "mcnemar_best_vs_bspline": {"n_bspline_only": n10, "n_smooth_only": n01,
                                           "chi2": round(stat, 3), "p": round(p, 5), "verdict": verdict},
               "rows": rows}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_007_tomato_smooth_ceiling")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("=== exp_007 tomato smooth ceiling (cold-LOTO acc, 0-API) ===")
    print("reference bspline10+svm = %.3f" % ref_acc)
    print("bank              nfeat head        cold_acc")
    for r in rows[:14]:
        print("  %-16s %-5d %-11s %.3f" % (r["bank"], r["nfeat"], r["head"], r["cold_acc"]))
    print("BEST smooth: %s+%s = %.3f  | McNemar vs bspline: p=%.4f -> %s" % (
        best["bank"], best["head"], best["acc"], p, verdict))
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
