"""exp_016 (tomato beat-both loop) — is the cold-LOTO ceiling CONCEPT shift? + stable-feature selection.

Everything covariate-level (bases, preprocessing, alignment, ensembles) ties or loses on cold-LOTO.
R60 says Tray1 shows CONCEPT inversion: the sign of P(y | red-edge/chlorophyll features) flips vs the
other trays. If so the ceiling is IRREDUCIBLE by feature engineering — a feature whose class-meaning
inverts on the held tray is unfixable without target labels.

Two things:
  (1) DIAGNOSIS: per-tray point-biserial correlation of each bspline feature with the label. If some
      features flip sign on Tray1 (and Tray3) vs Tray4/5, that is direct evidence of concept shift.
  (2) LAST HONEST LEVER: select only TRANSFER-STABLE features — those whose class-correlation sign is
      consistent across the TRAINING trays (selection never sees the held tray) — then SVM. If disease
      signal lives disproportionately in stable features, this could lift Tray1 without hurting others
      and beat cold. Evaluated honestly (cold-LOTO + 10-seed in-fed + McNemar).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_016_tomato_concept_shift.py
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

SEEDS = tuple(range(10))


def bspline(X, wl, nb=10):
    F, names = compute_bspline_matrix(X, wl, n_basis=nb, spectrum_norm="mean")
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0), names


def corr_sign(F, y):
    """Point-biserial correlation of each column with y (sign = class direction)."""
    out = np.zeros(F.shape[1])
    for j in range(F.shape[1]):
        c = np.corrcoef(F[:, j], y)[0, 1]
        out[j] = 0.0 if np.isnan(c) else c
    return out


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="linear"))


def cold(F, y, g, dual, stable_thresh=None):
    """If stable_thresh is None: use all features. Else keep features whose class-corr sign is
    consistent across TRAIN trays with |mean corr| > thresh (selection uses train only)."""
    pred = np.full(len(y), -1); perfold = {}; nkeep = {}
    for h in dual:
        tr, te = g != h, g == h
        cols = np.arange(F.shape[1])
        if stable_thresh is not None:
            train_trays = [t for t in np.unique(g[tr]) if len(np.unique(y[tr][g[tr] == t])) == 2]
            signs = np.array([np.sign(corr_sign(F[g == t], y[g == t])) for t in train_trays])  # (trays, feats)
            mag = np.abs(np.mean([corr_sign(F[g == t], y[g == t]) for t in train_trays], axis=0))
            stable = (np.abs(signs.sum(0)) == len(train_trays)) & (mag > stable_thresh)
            cols = np.where(stable)[0]
            if len(cols) < 2:
                cols = np.arange(F.shape[1])
        pred[te] = svm().fit(F[tr][:, cols], y[tr]).predict(F[te][:, cols])
        perfold[h] = float(accuracy_score(y[te], pred[te])); nkeep[h] = int(len(cols))
    return pred, perfold, nkeep


def infed(F, y, g, stable_thresh=None, seeds=SEEDS, tf=0.3):
    accs = []
    for seed in seeds:
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
        tr = ~te
        cols = np.arange(F.shape[1])
        if stable_thresh is not None:
            trays = [t for t in np.unique(g[tr]) if len(np.unique(y[tr][g[tr] == t])) == 2]
            per = [corr_sign(F[tr][g[tr] == t], y[tr][g[tr] == t]) for t in trays]
            signs = np.sign(per); mag = np.abs(np.mean(per, axis=0))
            stable = (np.abs(signs.sum(0)) == len(trays)) & (mag > stable_thresh)
            cols = np.where(stable)[0]
            if len(cols) < 2:
                cols = np.arange(F.shape[1])
        accs.append(accuracy_score(y[te], svm().fit(F[tr][:, cols], y[tr]).predict(F[te][:, cols])))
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
    F, names = bspline(X, wl)

    # (1) per-tray correlation sign table
    print("=== exp_016 concept-shift diagnosis: per-tray class-correlation of bspline features ===")
    print("feat    " + "  ".join("%6s" % t for t in dual))
    per_tray = {t: corr_sign(F[g == t], y[g == t]) for t in dual}
    flips = []
    for j in range(F.shape[1]):
        vals = [per_tray[t][j] for t in dual]
        signs = [np.sign(v) for v in vals]
        flipped = len(set(signs)) > 1 and all(abs(v) > 0.1 for v in vals)
        if flipped:
            flips.append(j)
        print("f%-2d    " % j + "  ".join("%+6.2f" % v for v in vals) + ("   <-- SIGN FLIPS" if flipped else ""))
    print("features with a class-meaning sign flip across trays:", flips)

    # (2) reference + stable-selection
    pred_ref, pf_ref, _ = cold(F, y, g, dual)
    cold_ref = float(np.mean(list(pf_ref.values()))); infed_ref = infed(F, y, g)

    results = {}
    for thr in (0.0, 0.05, 0.1, 0.2):
        pred, pf, nk = cold(F, y, g, dual, stable_thresh=thr)
        cval = float(np.mean(list(pf.values()))); ival = infed(F, y, g, stable_thresh=thr)
        n10, n01, p = mcnemar(pred_ref, pred, y, m)
        results["stable>%.2f" % thr] = {"cold": round(cval, 4), "infed": round(ival, 4),
                                        "perfold": {k: round(v, 3) for k, v in pf.items()},
                                        "nkeep": nk, "mcnemar_p": round(p, 4),
                                        "beats_both": bool(cval > cold_ref + 1e-9 and ival > infed_ref + 1e-9)}

    summary = {"exp": "exp_016_tomato_concept_shift", "seeds": len(SEEDS),
               "sign_flip_features": flips, "n_flip": len(flips),
               "classical_bspline": {"cold": round(cold_ref, 4), "infed": round(infed_ref, 4),
                                     "perfold": {k: round(v, 3) for k, v in pf_ref.items()}},
               "stable_selection": results,
               "beats_both_any": any(v["beats_both"] for v in results.values())}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_016_tomato_concept_shift")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\nclassical bspline: cold=%.4f in-fed=%.4f perfold=%s" % (
        cold_ref, infed_ref, {k: round(v, 3) for k, v in pf_ref.items()}))
    print("stable-feature selection (honest, train-only sign-consistency):")
    for k, v in results.items():
        print("  %-11s cold=%.4f in-fed=%.4f  McN-p=%.4f  keep=%s  %s" % (
            k, v["cold"], v["infed"], v["mcnemar_p"], list(v["nkeep"].values()),
            "<<< BEATS BOTH" if v["beats_both"] else ""))
    print("\n>>> BEAT-BOTH via stable selection:", "YES" if summary["beats_both_any"] else "NO")
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
