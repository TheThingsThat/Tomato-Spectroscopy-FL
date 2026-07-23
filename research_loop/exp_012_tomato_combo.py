"""exp_012 (tomato beat-both loop) — COMBINE the two levers that each beat ONE metric.

From exp_011: SNV / MSC scatter-correction raises cold to 0.890-0.892 (fixes Tray1 0.817->0.850) but
drops in-fed to 0.913-0.917. From exp_010: continuum-removed depths raise in-fed to 0.948 but drop
cold. The two metrics want opposite things. This tests whether a SINGLE feature set that concatenates
both views — scatter-corrected B-spline (cold/Tray1) + continuum-removed depths (in-fed) — clears BOTH
bars (cold > 0.8887 AND in-fed > 0.9196) at once. Also tests multi-view preprocessing concatenation
(the classifier picks the transfer-robust directions per fold).

All preprocessing is train-fit inside each fold (SNV/contrem row-independent; MSC ref = train mean) →
leakage-clean. These feature DEFINITIONS (SNV reflectance, continuum-removed band depths) are standard
chemometrics an expert LLM emits → the beat-both target here becomes the LLM-critical spec in exp_013.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_012_tomato_combo.py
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
BAR_COLD, BAR_INFED = 0.8887, 0.9196


# --------------------------------------------------------- preprocessing (each fit on TRAIN, applied to both)
def snv(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)


def meannorm(X):
    return X / (X.mean(1, keepdims=True) + 1e-9)


def msc_fit(Xtr):
    return Xtr.mean(0)


def msc_apply(X, ref):
    out = np.empty_like(X)
    for i in range(X.shape[0]):
        b, a = np.polyfit(ref, X[i], 1)
        out[i] = (X[i] - a) / (b if abs(b) > 1e-9 else 1e-9)
    return out


# --------------------------------------------------------- feature blocks (row-independent given preprocessed X)
def bspline_block(Xpp, wl):
    F, _ = compute_bspline_matrix(Xpp, wl, n_basis=10, spectrum_norm="none")
    return F


def contrem_block(Xpp, wl, n=16):
    centers = np.linspace(wl.min() + 45, wl.max() - 45, n)
    cols = []
    for c in centers:
        ic = int(np.argmin(np.abs(wl - c))); il = int(np.argmin(np.abs(wl - (c - 40))))
        ih = int(np.argmin(np.abs(wl - (c + 40))))
        cont = Xpp[:, il] + 0.5 * (Xpp[:, ih] - Xpp[:, il])
        cols.append(1.0 - Xpp[:, ic] / (cont + 1e-9))
    return np.column_stack(cols)


# --------------------------------------------------------- views: (Xtr,Xte,wl) -> (Ftr,Fte), train-fit pp
def view_builder(spec):
    """spec = list of (preprocess_name, block_name). Concatenate blocks; MSC ref fit on train."""
    def build(Xtr, Xte, wl):
        ref = msc_fit(Xtr)
        def pp(X, name):
            if name == "snv": return snv(X)
            if name == "mean": return meannorm(X)
            if name == "msc": return msc_apply(X, ref)
            raise ValueError(name)
        def blk(Xpp, name):
            return bspline_block(Xpp, wl) if name == "bspline" else contrem_block(Xpp, wl)
        Ftr = np.column_stack([blk(pp(Xtr, p), b) for p, b in spec])
        Fte = np.column_stack([blk(pp(Xte, p), b) for p, b in spec])
        clean = lambda F: np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
        return clean(Ftr), clean(Fte)
    return build


VIEWS = {
    "mean:bspline (REF)":       view_builder([("mean", "bspline")]),
    "snv:bspline":              view_builder([("snv", "bspline")]),
    "snv:bspline+mean:contrem": view_builder([("snv", "bspline"), ("mean", "contrem")]),
    "snv:bspline+snv:contrem":  view_builder([("snv", "bspline"), ("snv", "contrem")]),
    "msc:bspline+mean:contrem": view_builder([("msc", "bspline"), ("mean", "contrem")]),
    "snv+mean:bspline":         view_builder([("snv", "bspline"), ("mean", "bspline")]),
    "snv+mean:bspline+mean:contrem": view_builder([("snv", "bspline"), ("mean", "bspline"), ("mean", "contrem")]),
    "mean:bspline+mean:contrem": view_builder([("mean", "bspline"), ("mean", "contrem")]),
}


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="linear"))


def cold_eval(build, X, y, g, wl, dual):
    pred = np.full(len(y), -1); perfold = {}
    for h in dual:
        tr, te = g != h, g == h
        Ftr, Fte = build(X[tr], X[te], wl)
        pred[te] = svm().fit(Ftr, y[tr]).predict(Fte)
        perfold[h] = float(accuracy_score(y[te], pred[te]))
    return pred, perfold


def infed_eval(build, X, y, g, wl, seeds=SEEDS, tf=0.3):
    accs = []
    for seed in seeds:
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
        tr = ~te
        Ftr, Fte = build(X[tr], X[te], wl)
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

    pred_ref, _ = cold_eval(VIEWS["mean:bspline (REF)"], X, y, g, wl, dual)

    print("=== exp_012 combo battery (bars: cold>%.4f  in-fed>%.4f) ===" % (BAR_COLD, BAR_INFED))
    rows = []
    for name, build in VIEWS.items():
        pred, perfold = cold_eval(build, X, y, g, wl, dual)
        cold = float(np.mean(list(perfold.values())))
        inf = infed_eval(build, X, y, g, wl)
        n10, n01, p = mcnemar(pred_ref, pred, y, m)
        rows.append({"view": name, "cold_acc": round(cold, 4), "infed_acc": round(inf, 4),
                     "perfold": {k: round(v, 3) for k, v in perfold.items()},
                     "mcnemar_vs_ref": {"n_ref_only": n10, "n_alt_only": n01, "p": round(p, 4)},
                     "beats_cold": bool(cold > BAR_COLD + 1e-9), "beats_infed": bool(inf > BAR_INFED + 1e-9),
                     "beats_both": bool(cold > BAR_COLD + 1e-9 and inf > BAR_INFED + 1e-9)})
    rows.sort(key=lambda r: -(r["cold_acc"] + r["infed_acc"]))

    summary = {"exp": "exp_012_tomato_combo", "bar_cold": BAR_COLD, "bar_infed": BAR_INFED,
               "rows": rows, "beat_both": [r["view"] for r in rows if r["beats_both"]]}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_012_tomato_combo")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("view                             cold    in-fed  McN-p   Tray1 Tray3  beats(c,i)")
    for r in rows:
        pf = r["perfold"]
        print("  %-30s  %.4f  %.4f  %.4f  %.3f %.3f  (%s,%s)%s" % (
            r["view"], r["cold_acc"], r["infed_acc"], r["mcnemar_vs_ref"]["p"],
            pf.get("Tray1", float("nan")), pf.get("Tray3", float("nan")),
            "Y" if r["beats_cold"] else "n", "Y" if r["beats_infed"] else "n",
            "  <<< BEATS BOTH" if r["beats_both"] else ""))
    print("\nBEAT-BOTH:", summary["beat_both"] or "NONE")
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
