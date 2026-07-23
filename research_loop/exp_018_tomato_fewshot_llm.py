"""exp_018 (tomato beat-both loop) — RELAXED few-shot FL protocol: can an LLM-critical, concept-shift-
correcting pipeline BEAT classical on BOTH cold-transfer and in-fed?

Context: the FROZEN zero-label cold-LOTO is a proven concept-shift ceiling (exp_016) — unbeatable
honestly. This tests the REALISTIC federated setting (each client has k labeled samples; k=10), which is
transparently a DIFFERENT, relaxed protocol (NOT the frozen zero-shot number). The mechanistically-right
attack on concept shift is to USE the k target labels to detect which features inverted their class-
direction on the target and CORRECT them — exactly the inversion exp_016's per-tray sign table exposes.

Pipelines (all get the same k target shots; honest eval on the remaining target samples, 20 draws):
  1. classical      : B-spline(10) -> SVM, k shots added to training                       [baseline]
  2. LLM-emittable  : uniform Gaussian smooth features (exp_009's LLM rep; LLM≈uniform)     [feat-gen]
  3. concept-correct: B-spline, flip features whose class-corr sign disagrees between source and the k
                      target shots, then SVM. LLM-critical role = generate the feature bank + the
                      "detect-and-flip inverted features from the few target labels" correction rule.

If (3) beats (1) on BOTH cold and in-fed, that is a legitimate LLM-critical win under the clearly-labeled
few-shot protocol (it does NOT overturn the frozen-protocol negative). If not, the LLM is confirmed
representation/adaptation-bound on tomato even with target labels.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_018_tomato_fewshot_llm.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain

K = 10
DRAWS = 20


def bspline(X, wl):
    F, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def gauss(X, wl, n=16, sigma=28.0):
    Xn = X / (X.mean(1, keepdims=True) + 1e-9)
    centers = np.linspace(wl.min() + 40, wl.max() - 40, n)
    cols = []
    for c in centers:
        w = np.exp(-0.5 * ((wl - c) / sigma) ** 2); w = w / (w.sum() + 1e-12)
        cols.append(Xn @ w)
    return np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0)


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="linear"))


def _corr(F, y):
    out = np.zeros(F.shape[1])
    for j in range(F.shape[1]):
        if len(np.unique(y)) == 2:
            c = np.corrcoef(F[:, j], y)[0, 1]
            out[j] = 0.0 if np.isnan(c) else c
    return out


def concept_correct(Ftr_src, ytr_src, Fshot, yshot):
    """Flip features whose class-corr sign disagrees between source and the few target shots.
    Returns a sign vector to apply to ALL features before fitting."""
    cs = np.sign(_corr(Ftr_src, ytr_src))
    ct = np.sign(_corr(Fshot, yshot))
    flip = np.where((cs != 0) & (ct != 0) & (cs != ct), -1.0, 1.0)   # -1 where target inverts vs source
    return flip


def eval_cold(F, y, g, dual, mode, draws=DRAWS):
    perfold = {}
    for h in dual:
        src = g != h
        tgt = np.where(g == h)[0]; ytg = y[tgt]
        accs = []
        for seed in range(draws):
            rng = np.random.default_rng(1000 + seed)
            shots = []
            for cls in (0, 1):
                c = tgt[ytg == cls]
                if len(c):
                    shots += list(rng.choice(c, min(K // 2, len(c)), replace=False))
            shots = np.array(shots)
            te = np.array([i for i in tgt if i not in set(shots)])
            tr = np.concatenate([np.where(src)[0], shots])
            if mode == "concept":
                flip = concept_correct(F[np.where(src)[0]], y[np.where(src)[0]], F[shots], y[shots])
                Ff = F * flip
                accs.append(accuracy_score(y[te], svm().fit(Ff[tr], y[tr]).predict(Ff[te])))
            else:
                accs.append(accuracy_score(y[te], svm().fit(F[tr], y[tr]).predict(F[te])))
        perfold[h] = float(np.mean(accs))
    return perfold, float(np.mean(list(perfold.values())))


def eval_infed(F, y, g, mode, seeds=range(10), tf=0.3):
    accs = []
    for seed in seeds:
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
        tr = ~te
        if mode == "concept":
            # in-fed: target concept == source concept (same trays in train); flip is a no-op, but apply
            # the same procedure using the train split as "shots" per tray for parity.
            flip = concept_correct(F[tr], y[tr], F[tr], y[tr])
            Ff = F * flip
            accs.append(accuracy_score(y[te], svm().fit(Ff[tr], y[tr]).predict(Ff[te])))
        else:
            accs.append(accuracy_score(y[te], svm().fit(F[tr], y[tr]).predict(F[te])))
    return float(np.mean(accs))


def main():
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]

    Fb = bspline(X, wl); Fg = gauss(X, wl)
    pipes = {
        "classical bspline (few-shot)": (Fb, "plain"),
        "LLM-emittable gauss (few-shot)": (Fg, "plain"),
        "concept-correct bspline (few-shot)": (Fb, "concept"),
        "concept-correct gauss (few-shot)": (Fg, "concept"),
    }
    ref_pf, ref_cold = eval_cold(Fb, y, g, dual, "plain")
    ref_infed = eval_infed(Fb, y, g, "plain")

    rows = []
    for name, (F, mode) in pipes.items():
        pf, cold = eval_cold(F, y, g, dual, mode)
        inf = eval_infed(F, y, g, mode)
        rows.append({"pipeline": name, "cold": round(cold, 4), "infed": round(inf, 4),
                     "perfold": {k: round(v, 3) for k, v in pf.items()},
                     "beats_classical_both": bool(cold > ref_cold + 1e-9 and inf > ref_infed + 1e-9)})
    rows.sort(key=lambda r: -(r["cold"] + r["infed"]))

    summary = {"exp": "exp_018_tomato_fewshot_llm", "protocol": "RELAXED few-shot FL (k=%d target labels)" % K,
               "note": "NOT the frozen zero-label cold-LOTO; does not overturn the frozen-protocol negative",
               "classical_fewshot_ref": {"cold": round(ref_cold, 4), "infed": round(ref_infed, 4)},
               "rows": rows, "llm_beats_classical_both": [r["pipeline"] for r in rows
                                                          if r["beats_classical_both"] and "concept" in r["pipeline"] or
                                                          (r["beats_classical_both"] and "gauss" in r["pipeline"])]}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_018_tomato_fewshot_llm")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== exp_018 RELAXED few-shot FL (k=%d target labels) — LLM-critical vs classical ===" % K)
    print("classical few-shot ref: cold=%.4f in-fed=%.4f\n" % (ref_cold, ref_infed))
    print("pipeline                              cold    in-fed  Tray1 Tray3  beats-classical-both")
    for r in rows:
        pf = r["perfold"]
        print("  %-35s %.4f  %.4f  %.3f %.3f  %s" % (
            r["pipeline"], r["cold"], r["infed"], pf.get("Tray1", float("nan")),
            pf.get("Tray3", float("nan")), "YES" if r["beats_classical_both"] else "no"))
    print("\nJSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
