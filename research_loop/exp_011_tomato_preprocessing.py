"""exp_011 (tomato beat-both loop) — CHEMOMETRIC PREPROCESSING to fix cold-transfer.

exp_010 diagnosis: cold-LOTO loss concentrates on Tray1 (0.817) and Tray3 (0.838); Tray4/Tray5 are
near-ceiling (0.96/0.94). That is an inter-tray DOMAIN SHIFT (scatter/baseline/polarity), not a
feature-basis problem — every new basis I tried lost. The standard spectroscopy fix for cross-sample
transfer is preprocessing: SNV, MSC, Savitzky-Golay derivatives, detrend. These are row-independent
(SNV/SG/detrend) or train-fitted (MSC reference = train mean) → leakage-clean, and they are exactly
the feature-DEFINITION a chemometrics-expert LLM proposes ("SG 1st-derivative reflectance", "SNV").

If (preprocess -> bspline10 -> linear SVM) lifts Tray1/Tray3 and pushes cold mean > 0.8887 while
keeping in-fed > 0.9196, that is the beat-both target; exp_012 then makes the LLM the generator.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_011_tomato_preprocessing.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import chi2
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain

SEEDS = (0, 1, 2)


# ----------------------------------------------------------------- preprocessing (train-safe)
def pp_meannorm(Xtr, Xte):
    a = Xtr / (Xtr.mean(1, keepdims=True) + 1e-9)
    b = Xte / (Xte.mean(1, keepdims=True) + 1e-9)
    return a, b


def pp_snv(Xtr, Xte):
    def snv(X):
        mu = X.mean(1, keepdims=True); sd = X.std(1, keepdims=True) + 1e-9
        return (X - mu) / sd
    return snv(Xtr), snv(Xte)


def pp_msc(Xtr, Xte):
    ref = Xtr.mean(0)                                   # train-mean reference (fit on train only)
    def msc(X):
        out = np.empty_like(X)
        for i in range(X.shape[0]):
            b, a = np.polyfit(ref, X[i], 1)             # X_i ≈ a + b*ref
            out[i] = (X[i] - a) / (b if abs(b) > 1e-9 else 1e-9)
        return out
    return msc(Xtr), msc(Xte)


def _sg(X, deriv, win=15, poly=3):
    win = min(win, X.shape[1] - (1 - X.shape[1] % 2))   # keep odd, < n
    if win % 2 == 0:
        win += 1
    return savgol_filter(X, window_length=win, polyorder=poly, deriv=deriv, axis=1)


def pp_sg1(Xtr, Xte):
    return _sg(Xtr, 1), _sg(Xte, 1)


def pp_sg2(Xtr, Xte):
    return _sg(Xtr, 2), _sg(Xte, 2)


def pp_snv_sg1(Xtr, Xte):
    a, b = pp_snv(Xtr, Xte)
    return _sg(a, 1), _sg(b, 1)


def pp_detrend(Xtr, Xte):
    idx = np.arange(Xtr.shape[1], dtype=float)
    V = np.vstack([np.ones_like(idx), idx, idx ** 2]).T   # quadratic baseline
    P = V @ np.linalg.pinv(V)
    def dt(X):
        return X - X @ P.T
    a, b = dt(Xtr), dt(Xte)
    return a / (np.abs(a).mean(1, keepdims=True) + 1e-9), b / (np.abs(b).mean(1, keepdims=True) + 1e-9)


PREPROCS = {
    "meannorm (REF-pp)": pp_meannorm,
    "snv": pp_snv,
    "msc": pp_msc,
    "sg1": pp_sg1,
    "sg2": pp_sg2,
    "snv+sg1": pp_snv_sg1,
    "detrend": pp_detrend,
}


# ----------------------------------------------------------------- head + features
def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="linear"))


def bspline_of(X, wl):
    # NOTE: pass spectrum_norm="none" so preprocessing (above) is the only normalization
    F, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="none")
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def cold_eval(X, y, g, wl, dual, pp):
    """Preprocess INSIDE each fold (train-fit), then bspline -> svm. Return pooled pred + per-fold acc."""
    pred = np.full(len(y), -1)
    perfold = {}
    for h in dual:
        tr, te = g != h, g == h
        Xtr_pp, Xte_pp = pp(X[tr], X[te])
        Ftr, Fte = bspline_of(Xtr_pp, wl), bspline_of(Xte_pp, wl)
        pred[te] = svm().fit(Ftr, y[tr]).predict(Fte)
        perfold[h] = float(accuracy_score(y[te], pred[te]))
    return pred, perfold


def infed_eval(X, y, g, wl, pp, seeds=SEEDS, tf=0.3):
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
        Xtr_pp, Xte_pp = pp(X[tr], X[te])
        Ftr, Fte = bspline_of(Xtr_pp, wl), bspline_of(Xte_pp, wl)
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

    pred_ref, perfold_ref = cold_eval(X, y, g, wl, dual, pp_meannorm)
    cold_ref = float(np.mean(list(perfold_ref.values())))
    infed_ref = infed_eval(X, y, g, wl, pp_meannorm)
    print("=== exp_011 preprocessing battery (bspline10 -> linear SVM) ===")
    print("REF meannorm  cold per-fold:", {k: round(v, 3) for k, v in perfold_ref.items()})
    print("REF cold=%.4f  in-fed=%.4f  (bar to beat: 0.8887 / 0.9196)\n" % (cold_ref, infed_ref))

    rows = []
    for name, pp in PREPROCS.items():
        pred, perfold = cold_eval(X, y, g, wl, dual, pp)
        cold = float(np.mean(list(perfold.values())))
        inf = infed_eval(X, y, g, wl, pp)
        n10, n01, p = mcnemar(pred_ref, pred, y, m)
        rows.append({"preproc": name, "cold_acc": round(cold, 4), "infed_acc": round(inf, 4),
                     "perfold": {k: round(v, 3) for k, v in perfold.items()},
                     "mcnemar_vs_ref": {"n_ref_only": n10, "n_alt_only": n01, "p": round(p, 4)},
                     "beats_cold": bool(cold > 0.8887 + 1e-9), "beats_infed": bool(inf > 0.9196 + 1e-9),
                     "beats_both": bool(cold > 0.8887 + 1e-9 and inf > 0.9196 + 1e-9)})
    rows.sort(key=lambda r: -r["cold_acc"])

    summary = {"exp": "exp_011_tomato_preprocessing", "bar_cold": 0.8887, "bar_infed": 0.9196,
               "cold_ref_meannorm": round(cold_ref, 4), "infed_ref_meannorm": round(infed_ref, 4),
               "rows": rows, "beat_both": [r["preproc"] for r in rows if r["beats_both"]]}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_011_tomato_preprocessing")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("preproc            cold_acc  infed_acc  McN-p   Tray1  Tray3  beats(c,i)")
    for r in rows:
        pf = r["perfold"]
        print("  %-16s  %.4f    %.4f    %.4f  %.3f  %.3f  (%s,%s)%s" % (
            r["preproc"], r["cold_acc"], r["infed_acc"], r["mcnemar_vs_ref"]["p"],
            pf.get("Tray1", float("nan")), pf.get("Tray3", float("nan")),
            "Y" if r["beats_cold"] else "n", "Y" if r["beats_infed"] else "n",
            "  <<< BEATS BOTH" if r["beats_both"] else ""))
    print("\nBEAT-BOTH:", summary["beat_both"] or "NONE")
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
