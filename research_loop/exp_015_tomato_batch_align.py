"""exp_015 (tomato beat-both loop) — label-free per-tray ALIGNMENT to break the Peter/Paul ceiling.

exp_014 showed uniform scatter correction can't beat cold-LOTO: whatever it does for shifted trays
(Tray1/3) it undoes on clean trays (Tray4/5), net ~0 (McNemar p=1.0). The only way past that is an
adaptive correction that moves ONLY trays that are actually offset. Label-free per-tray feature
centering does exactly that: subtract each tray's own feature-mean offset (relative to the training
distribution). A clean tray's offset ~ 0 (untouched); a shifted tray gets pulled into alignment.

  in-fed  : the tray is present in TRAIN -> offset from that tray's TRAIN rows (fully inductive, clean).
  cold-LOTO: the held tray is unseen -> offset from the held tray's UNLABELED features (transductive,
             label-free). Flagged explicitly; this is standard unsupervised domain adaptation, a
             different (but legitimate) setting from pure per-sample induction.

Feature = bspline10(mean-norm spectrum); center = subtract per-tray mean of those features, add back
global train mean. Row-block independent, label-free -> leakage-clean. Classical bars recomputed at 10
seeds for a fair, stable comparison. This alignment is an LLM-emittable transfer recipe ("remove the
per-batch offset before classifying"). If it honestly beats BOTH, exp_016 makes the LLM the generator.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_015_tomato_batch_align.py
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


def bspline(X, wl):
    F, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="linear"))


def _align(Ftr, gtr, Fte, gte):
    """Subtract each tray's own feature-mean, add back the global TRAIN mean.
    Train trays: offset from their own train rows. Test trays: offset from their own (unlabeled) rows."""
    gmean = Ftr.mean(0)
    Ftr2 = Ftr.copy()
    for t in np.unique(gtr):
        mask = gtr == t
        Ftr2[mask] = Ftr[mask] - Ftr[mask].mean(0) + gmean
    Fte2 = Fte.copy()
    for t in np.unique(gte):
        mask = gte == t
        Fte2[mask] = Fte[mask] - Fte[mask].mean(0) + gmean     # transductive for unseen tray
    return Ftr2, Fte2


def cold(X, y, g, wl, dual, align):
    F = bspline(X, wl)
    pred = np.full(len(y), -1); perfold = {}
    for h in dual:
        tr, te = g != h, g == h
        Ftr, Fte = (F[tr], F[te])
        if align:
            Ftr, Fte = _align(F[tr], g[tr], F[te], g[te])
        pred[te] = svm().fit(Ftr, y[tr]).predict(Fte)
        perfold[h] = float(accuracy_score(y[te], pred[te]))
    return pred, perfold


def infed(X, y, g, wl, align, seeds=SEEDS, tf=0.3):
    F = bspline(X, wl); accs = []
    for seed in seeds:
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
        tr = ~te
        Ftr, Fte = (F[tr], F[te])
        if align:
            # inductive: test-tray offset from that tray's TRAIN rows (tray present in train)
            gmean = F[tr].mean(0); Ftr2 = F[tr].copy(); Fte2 = F[te].copy()
            for t in np.unique(g):
                mtr = (g[tr] == t)
                if mtr.any():
                    off = F[tr][mtr].mean(0) - gmean
                    Ftr2[mtr] = F[tr][mtr] - off
                    mte = (g[te] == t)
                    if mte.any():
                        Fte2[mte] = F[te][mte] - off
            Ftr, Fte = Ftr2, Fte2
        accs.append(accuracy_score(y[te], svm().fit(Ftr, y[tr]).predict(Fte)))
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

    pred_ref, pf_ref = cold(X, y, g, wl, dual, align=False)
    cold_ref = float(np.mean(list(pf_ref.values()))); infed_ref = infed(X, y, g, wl, align=False)
    pred_al, pf_al = cold(X, y, g, wl, dual, align=True)
    cold_al = float(np.mean(list(pf_al.values()))); infed_al = infed(X, y, g, wl, align=True)
    n10, n01, p = mcnemar(pred_ref, pred_al, y, m)

    beats = cold_al > cold_ref + 1e-9 and infed_al > infed_ref + 1e-9
    summary = {"exp": "exp_015_tomato_batch_align", "seeds": len(SEEDS),
               "classical_bspline": {"cold": round(cold_ref, 4), "infed": round(infed_ref, 4),
                                     "perfold": {k: round(v, 3) for k, v in pf_ref.items()}},
               "pertray_aligned": {"cold": round(cold_al, 4), "infed": round(infed_al, 4),
                                   "perfold": {k: round(v, 3) for k, v in pf_al.items()},
                                   "mcnemar_vs_ref": {"n_ref_only": n10, "n_alt_only": n01, "p": round(p, 4)}},
               "beats_both_honest": bool(beats),
               "note": "cold alignment is transductive (label-free target features); in-fed alignment is inductive"}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_015_tomato_batch_align")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== exp_015 label-free per-tray alignment (10-seed in-fed) ===")
    print("classical bspline:  cold=%.4f  in-fed=%.4f  perfold=%s" % (
        cold_ref, infed_ref, {k: round(v, 3) for k, v in pf_ref.items()}))
    print("per-tray aligned:   cold=%.4f  in-fed=%.4f  perfold=%s" % (
        cold_al, infed_al, {k: round(v, 3) for k, v in pf_al.items()}))
    print("   (cold alignment = TRANSDUCTIVE label-free; in-fed = inductive)")
    print("   McNemar cold vs classical: n_ref_only=%d n_alt_only=%d p=%.4f" % (n10, n01, p))
    print("\n>>> HONEST BEAT-BOTH:", "YES" if beats else "NO",
          "(cold %+.4f, in-fed %+.4f)" % (cold_al - cold_ref, infed_al - infed_ref))
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
