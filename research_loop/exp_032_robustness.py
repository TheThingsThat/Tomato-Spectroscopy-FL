"""exp_032 — robustness of the universal recipe to its hyper-parameters (smooth-window count × n_comp).

Before finalizing SNV:bspline+smooth(→PLS-DA16), confirm the result is stable across the smooth-window count
(n_win) and PLS components (n_comp). Reports both tasks' cold-LOTO over the grid + the spread. A flat surface
= a robust recommendation, not a lucky cell.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_032_robustness.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.sweep import load_task
from research_loop.exp_020_model_benchmark import dual_groups
from tomato_fl.bspline_features import compute_bspline_matrix

METRIC = {"milk": "auc", "tomato": "acc"}


def gsmooth(Xsnv, wl, n_win):
    lo, hi = float(wl.min()) + 40, float(wl.max()) - 40
    centers = np.linspace(lo, hi, n_win); sig = float(centers[1] - centers[0])
    return np.column_stack([Xsnv @ (np.exp(-0.5 * ((wl - c) / sig) ** 2) /
                                    (np.exp(-0.5 * ((wl - c) / sig) ** 2).sum() + 1e-12)) for c in centers])


def cold(task, n_win, n_comp):
    X, y, g, wl, primary = load_task(task)
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g); wl = np.asarray(wl, float)
    Xs = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    Fb, _ = compute_bspline_matrix(Xs, wl, n_basis=10, spectrum_norm="mean")
    F = np.nan_to_num(np.column_stack([Fb, gsmooth(Xs, wl, n_win)]), nan=0.0, posinf=0.0, neginf=0.0)
    fold = []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        nc = min(n_comp, F.shape[1], max(1, tr.sum() - 1))
        s = PLSRegression(n_components=nc).fit(F[tr], y[tr].astype(float)).predict(F[te]).ravel()
        fold.append(roc_auc_score(y[te], s) if METRIC[task] == "auc" and len(np.unique(y[te])) == 2
                    else accuracy_score(y[te], (s > 0.5).astype(int)))
    return round(float(np.mean(fold)), 4)


def main():
    n_wins = [12, 16, 20, 24]; n_comps = [12, 16, 20]
    out = {"exp": "exp_032_robustness", "grid": {"n_win": n_wins, "n_comp": n_comps}, "results": {}}
    print("=== exp_032 robustness (SNV:bspline+smooth -> PLS-DA), cold-LOTO ===")
    for task in ("milk", "tomato"):
        vals = {}
        for nw in n_wins:
            for nc in n_comps:
                vals["nwin%d_ncomp%d" % (nw, nc)] = cold(task, nw, nc)
        arr = np.array(list(vals.values()))
        out["results"][task] = {"metric": METRIC[task], "grid_values": vals,
                                "mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4),
                                "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}
        print("  %-7s %s: mean %.3f  spread [%.3f, %.3f]  std %.4f  (12 configs)" % (
            task, METRIC[task], arr.mean(), arr.min(), arr.max(), arr.std()))
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_032_robustness")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "metrics.json"), "w"), indent=2)
    print("JSON ->", os.path.join(od, "metrics.json"))
    return out


if __name__ == "__main__":
    main()
