"""exp_030 — interpretability: which spectral regions drive the universal model on each task?

SNV the spectra, build Gaussian smooth-window features at KNOWN centers tiling each range, and rank each
window by its univariate discriminative power (|AUC-0.5|, computed train-safe on all data for description).
Maps the universal model's decisions back to physical NIR/VIS chemistry (milk: fat/protein/water; tomato:
red-edge/chlorophyll/NIR). Descriptive (not a performance claim).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_030_interpret.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from research_loop.sweep import load_task

CHEM = {
    "milk": [(970, "water O-H"), (1020, "protein N-H"), (1060, "lactose O-H"), (1150, "fat C-H (1st ovt)"),
             (1210, "fat C-H"), (1450, "water O-H"), (1500, "protein N-H")],
    "tomato": [(550, "green peak"), (670, "chlorophyll-a"), (700, "red edge"), (750, "red edge NIR"),
               (860, "NIR plateau"), (930, "NIR/water"), (970, "water")],
}


def gwin(Xsnv, wl, centers, sigma):
    cols = []
    for c in centers:
        w = np.exp(-0.5 * ((wl - c) / sigma) ** 2); w = w / (w.sum() + 1e-12)
        cols.append(Xsnv @ w)
    return np.column_stack(cols)


def nearest_chem(task, c):
    return min(CHEM[task], key=lambda z: abs(z[0] - c))


def main():
    out = {"exp": "exp_030_interpret", "regions": {}}
    print("=== exp_030 universal-model interpretability (SNV Gaussian windows, univariate |AUC-0.5|) ===")
    for task in ("milk", "tomato"):
        X, y, g, wl, primary = load_task(task)
        X = np.asarray(X, float); y = np.asarray(y).astype(int); wl = np.asarray(wl, float)
        Xs = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
        lo, hi = float(wl.min()) + 40, float(wl.max()) - 40
        centers = np.linspace(lo, hi, 24)
        F = gwin(Xs, wl, centers, sigma=float(centers[1] - centers[0]))
        disc = np.array([abs(roc_auc_score(y, F[:, j]) - 0.5) for j in range(F.shape[1])])
        order = np.argsort(-disc)
        top = []
        for j in order[:6]:
            ch = nearest_chem(task, centers[j])
            top.append({"center_nm": round(float(centers[j])), "discrim": round(float(disc[j]), 3),
                        "nearest_band": "%d nm %s" % (ch[0], ch[1])})
        out["regions"][task] = top
        print("  %s — top discriminative smooth windows:" % task)
        for t in top:
            print("    %4d nm  |AUC-.5|=%.3f  ~ %s" % (t["center_nm"], t["discrim"], t["nearest_band"]))
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_030_interpret")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "metrics.json"), "w"), indent=2)
    print("JSON ->", os.path.join(od, "metrics.json"))
    return out


if __name__ == "__main__":
    main()
