"""exp_010 (tomato beat-both loop) — DIAGNOSE the cold-LOTO failure, then battery of NEW feature
families aimed at BEATING classical B-spline+SVM on BOTH cold-LOTO (0.8887) and in-fed (0.9196).

Everything in the sweep so far caps cold at 0.889 (bspline+svm) — the wall. in-fed IS beatable
(bspline+smooth 0.927-0.929) but those tank cold. So the game is: raise cold above 0.889 without
dropping in-fed below 0.920.

Hypothesis: cold-LOTO loss concentrates on the Tray1 fold (red-edge/chlorophyll polarity inversion,
R60). A linear head on features that FLIP sign on Tray1 mispredicts that fold. INVERSION-ROBUST
features — pairwise products / squares (sign-invariant on the flipping subspace), |derivatives|,
continuum-removed depths — could rescue the Tray1 fold and lift the cold mean past 0.889, while
staying smooth enough to hold in-fed. All families are row-independent (train-safe).

Step 1 = diagnosis (per-fold acc for the reference). Step 2 = 0-API battery with pooled McNemar vs
the classical reference. If a family beats BOTH, exp_011 builds the LLM-critical generator for it.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_010_tomato_inversion_robust.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain

SEEDS = (0, 1, 2)


# ----------------------------------------------------------------- feature families (all row-indep)
def f_bspline(X, wl):
    F, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    return F


def _gauss(X, wl, centers, sigma):
    Xn = X / (X.mean(axis=1, keepdims=True) + 1e-9)
    cols = []
    for c in centers:
        w = np.exp(-0.5 * ((wl - c) / sigma) ** 2)
        w = w / (w.sum() + 1e-12)
        cols.append(Xn @ w)
    return np.column_stack(cols)


def f_gauss(X, wl, n=16, sigma=28.0):
    centers = np.linspace(wl.min() + 40, wl.max() - 40, n)
    return _gauss(X, wl, centers, sigma)


def _with_products(F, mode="all"):
    """Append sign-invariant product terms. 'sq' = squares only; 'all' = squares + pairwise products."""
    n, k = F.shape
    cols = [F]
    for i in range(k):
        cols.append((F[:, i] ** 2)[:, None])
        if mode == "all":
            for j in range(i + 1, k):
                cols.append((F[:, i] * F[:, j])[:, None])
    return np.column_stack(cols)


def f_gauss_sq(X, wl):
    return _with_products(f_gauss(X, wl, 16), "sq")


def f_gauss_prod(X, wl):
    return _with_products(f_gauss(X, wl, 12), "all")   # 12 -> 12+12+66 = 90 feats


def f_bspline_sq(X, wl):
    return _with_products(f_bspline(X, wl), "sq")


def f_bspline_prod(X, wl):
    return _with_products(f_bspline(X, wl), "all")     # 10 -> 10+10+45 = 65


def f_absderiv(X, wl, n=18, sigma=26.0):
    """Magnitude of the smoothed 1st derivative (sign-robust red-edge slope) + smooth means."""
    centers = np.linspace(wl.min() + 40, wl.max() - 40, n)
    G = _gauss(X, wl, centers, sigma)              # smooth means (n samples, n windows)
    dG = np.abs(np.gradient(G, axis=1))            # |slope| across windows — sign-invariant
    return np.column_stack([G, dG])


def f_contrem(X, wl, n=16):
    """Continuum-removed band depths: 1 - r_c / linear-continuum(r_lo,r_hi). Robust absorption shape."""
    Xn = X / (X.mean(axis=1, keepdims=True) + 1e-9)
    centers = np.linspace(wl.min() + 45, wl.max() - 45, n)
    cols = []
    for c in centers:
        ic = int(np.argmin(np.abs(wl - c)))
        il = int(np.argmin(np.abs(wl - (c - 40))))
        ih = int(np.argmin(np.abs(wl - (c + 40))))
        cont = Xn[:, il] + 0.5 * (Xn[:, ih] - Xn[:, il])
        cols.append(1.0 - Xn[:, ic] / (cont + 1e-9))
    return np.column_stack(cols)


def f_bspline_absderiv(X, wl):
    return np.column_stack([f_bspline(X, wl), f_absderiv(X, wl)])


def f_bspline_contrem(X, wl):
    return np.column_stack([f_bspline(X, wl), f_contrem(X, wl)])


def f_bspline_gaussprod(X, wl):
    return np.column_stack([f_bspline(X, wl), _with_products(f_gauss(X, wl, 8), "all")])


FAMILIES = {
    "bspline (REF)": f_bspline,
    "gauss16": f_gauss,
    "gauss_sq": f_gauss_sq,
    "gauss_prod": f_gauss_prod,
    "bspline_sq": f_bspline_sq,
    "bspline_prod": f_bspline_prod,
    "absderiv": f_absderiv,
    "contrem": f_contrem,
    "bspline+absderiv": f_bspline_absderiv,
    "bspline+contrem": f_bspline_contrem,
    "bspline+gaussprod": f_bspline_gaussprod,
}


# ----------------------------------------------------------------- protocol
def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="linear"))


def cold_pred_and_perfold(F, y, g, dual):
    """Pooled predictions over the dual trays (Tray2 excluded) + per-fold acc."""
    pred = np.full(len(y), -1)
    perfold = {}
    for h in dual:
        tr, te = g != h, g == h
        pred[te] = svm().fit(F[tr], y[tr]).predict(F[te])
        perfold[h] = float(accuracy_score(y[te], pred[te]))
    return pred, perfold


def cold_acc_perfoldmean(perfold):
    return float(np.mean(list(perfold.values())))


def infed_acc(F, y, g, seeds=SEEDS, tf=0.3):
    accs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
        tr = ~te
        accs.append(accuracy_score(y[te], svm().fit(F[tr], y[tr]).predict(F[te])))
    return float(np.mean(accs))


def mcnemar(pred_ref, pred_alt, y, mask):
    cr = (pred_ref[mask] == y[mask]); ca = (pred_alt[mask] == y[mask])
    n10 = int((cr & ~ca).sum()); n01 = int((~cr & ca).sum())
    stat = (abs(n10 - n01) - 1) ** 2 / max(1, n10 + n01)
    p = float(chi2.sf(stat, 1))
    return n10, n01, p


def main():
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    m = g != "Tray2"

    Fref = f_bspline(X, wl)
    pred_ref, perfold_ref = cold_pred_and_perfold(Fref, y, g, dual)
    cold_ref = cold_acc_perfoldmean(perfold_ref)
    infed_ref = infed_acc(Fref, y, g)

    print("=== exp_010 diagnosis: classical B-spline+SVM reference ===")
    print("cold-LOTO per-fold:", {k: round(v, 3) for k, v in perfold_ref.items()})
    print("cold-LOTO mean = %.4f   in-fed = %.4f\n" % (cold_ref, infed_ref))

    rows = []
    for name, fn in FAMILIES.items():
        F = np.nan_to_num(fn(X, wl), nan=0.0, posinf=0.0, neginf=0.0)
        pred, perfold = cold_pred_and_perfold(F, y, g, dual)
        cold = cold_acc_perfoldmean(perfold)
        inf = infed_acc(F, y, g)
        n10, n01, p = mcnemar(pred_ref, pred, y, m)
        beats_cold = cold > cold_ref + 1e-9
        beats_infed = inf > infed_ref + 1e-9
        rows.append({"family": name, "nfeat": int(F.shape[1]),
                     "cold_acc": round(cold, 4), "infed_acc": round(inf, 4),
                     "perfold": {k: round(v, 3) for k, v in perfold.items()},
                     "mcnemar_vs_ref": {"n_ref_only": n10, "n_alt_only": n01, "p": round(p, 4)},
                     "beats_cold": bool(beats_cold), "beats_infed": bool(beats_infed),
                     "beats_both": bool(beats_cold and beats_infed)})

    rows.sort(key=lambda r: -r["cold_acc"])
    winners = [r for r in rows if r["beats_both"]]
    summary = {"exp": "exp_010_tomato_inversion_robust", "ref": "bspline10+svm_linear",
               "cold_ref": round(cold_ref, 4), "infed_ref": round(infed_ref, 4),
               "perfold_ref": {k: round(v, 3) for k, v in perfold_ref.items()},
               "rows": rows, "beat_both_families": [r["family"] for r in winners]}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_010_tomato_inversion_robust")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("family              nfeat  cold_acc  infed_acc  McNemar-p  beats(cold,infed)")
    for r in rows:
        print("  %-18s %5d   %.4f    %.4f     %.4f     (%s,%s)%s" % (
            r["family"], r["nfeat"], r["cold_acc"], r["infed_acc"], r["mcnemar_vs_ref"]["p"],
            "Y" if r["beats_cold"] else "n", "Y" if r["beats_infed"] else "n",
            "  <<< BEATS BOTH" if r["beats_both"] else ""))
    print("\nBEAT-BOTH families:", winners and [r["family"] for r in winners] or "NONE")
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
