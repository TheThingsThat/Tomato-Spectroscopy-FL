"""exp_004 — Tomato hard-push: LLM-CRITICAL smooth-shape feature generation.

Tomato's transfer signal is smooth spectral SHAPE (B-spline 0.889), not band-math (which caps at 0.75
and is anti-additive). But exp_001 showed a SMOOTH bank (mean-normalized window-means) reaches 0.845 —
statistically indistinguishable from the classical 0.889 over the 4 cold folds (exp_004-prep). So the
honest LLM-critical route: have the LLM GENERATE the smooth representation — propose disease-motivated
(center, halfwidth) smooth windows over 380-1021 nm; we compute mean-normalized window-means (row-
independent) → PLS-DA / logistic, cold-LOTO. Compare to the classical best with a paired test.

The LLM is the feature generator (it chooses the smooth regions). Data-independent generation (physics-
guided) → generated ONCE, trivially train-safe. Bounded calls + ledger.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_004_tomato_smooth_llm.py [model] [seed]
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.ledger import RunLedger

PROMPT = (
    "You are a plant-disease VIS/NIR spectroscopy expert. Tomato-seedling leaf reflectance is measured "
    "over 380-1021 nm (300 bands). Bacterial Spot (Xanthomonas perforans) alters the SMOOTH SHAPE of the "
    "reflectance curve: chlorophyll red well ~670-690, red edge ~700-750, NIR plateau ~780-920, water "
    "~970 nm, carotenoid/greenness ~510-570. The transfer-robust signal is smooth curve SHAPE, not narrow "
    "band ratios.\n\nTASK: propose %d SMOOTH window-mean features that best capture disease-vs-healthy "
    "SHAPE differences and transfer across growing sites. Each feature is a (center_nm, halfwidth_nm) "
    "window whose mean (of the mean-normalized spectrum) is the feature; tile the informative regions at "
    "multiple scales (halfwidths ~15-60 nm). Use only centers within 400-1010 nm.\n\n"
    "RESPOND with EXACTLY one JSON object, no prose:\n"
    '{"windows": [{"center": <nm>, "halfwidth": <nm>}, ...]}')


def parse_windows(text, n_expect):
    try:
        s = text[text.index("{"):text.rindex("}") + 1]
        obj = json.loads(s)
        out = []
        for w in obj.get("windows", []):
            c, h = float(w["center"]), float(w["halfwidth"])
            if 400 <= c <= 1010 and 5 <= h <= 120:
                out.append((c, h))
        return out
    except Exception:
        # tolerant regex fallback: pairs like center: 700 ... halfwidth: 25
        out = []
        for m in re.finditer(r'"center"\s*:\s*(\d+(?:\.\d+)?)\D+?"halfwidth"\s*:\s*(\d+(?:\.\d+)?)', text):
            c, h = float(m.group(1)), float(m.group(2))
            if 400 <= c <= 1010 and 5 <= h <= 120:
                out.append((c, h))
        return out


def window_means(X, wl, windows, norm=True):
    Xn = X / (X.mean(axis=1, keepdims=True) + 1e-9) if norm else X
    cols = []
    for c, h in windows:
        m = (wl >= c - h) & (wl <= c + h)
        cols.append(Xn[:, m].mean(axis=1) if m.any() else Xn[:, int(np.argmin(np.abs(wl - c)))])
    F = np.column_stack(cols) if cols else np.zeros((X.shape[0], 0))
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def cold_acc_perfold(F, y, g, dual, head="plsda"):
    accs = []
    for h in dual:
        tr, te = g != h, g == h
        if head == "plsda":
            clf = PLSRegression(n_components=min(8, max(1, F.shape[1]))).fit(F[tr], y[tr].astype(float))
            pred = (clf.predict(F[te]).ravel() > 0.5).astype(int)
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(F[tr], y[tr])
            pred = clf.predict(F[te])
        accs.append(accuracy_score(y[te], pred))
    return np.array(accs)


def main(model="gpt-oss-120b", seed=0, n_calls=3, n_per=24):
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    Fb, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    ref = cold_acc_perfold(Fb, y, g, dual, head="plsda")  # classical smooth reference (PLS-DA)

    from sklearn.svm import SVC as _SVC
    ref_svm = []
    for h in dual:
        tr, te = g != h, g == h
        clf = make_pipeline(StandardScaler(), _SVC(kernel="linear")).fit(Fb[tr], y[tr])
        ref_svm.append(accuracy_score(y[te], clf.predict(Fb[te])))
    ref_svm = np.array(ref_svm)  # classical BEST = bspline+svm_linear (0.889)

    if not model or model == "mock":
        raise SystemExit("exp_004 requires a real LLM (it generates the smooth windows).")
    from tomato_fl.black_box_llm import BlackBoxLLM
    llm = BlackBoxLLM(mock=False, model=model, temperature=0.8, max_tokens=6000, timeout=150)
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_004_tomato_smooth_llm")
    os.makedirs(od, exist_ok=True)
    ledger = RunLedger(os.path.join(od, "ledger.jsonl"), meta={"model": llm.model, "seed": seed})

    windows = []
    for _ in range(n_calls):
        try:
            txt = llm.complete(PROMPT % n_per)
        except Exception:
            txt = ""
        w = parse_windows(txt, n_per)
        ledger._append({"kind": "call", "reply": txt, "n_windows": len(w), "windows": w})
        windows += w
    windows = list({(round(c), round(h)) for c, h in windows})  # dedup
    Fllm = window_means(X, wl, windows)

    llm_pls = cold_acc_perfold(Fllm, y, g, dual, head="plsda") if Fllm.shape[1] else np.array([])
    llm_log = cold_acc_perfold(Fllm, y, g, dual, head="logistic") if Fllm.shape[1] else np.array([])

    def paired(a):
        if a.size == 0:
            return None, None
        p = stats.ttest_rel(ref_svm, a).pvalue if np.std(ref_svm - a) > 0 else 1.0
        return round(float(p), 4), bool(p > 0.05)

    p_pls, ind_pls = paired(llm_pls)
    p_log, ind_log = paired(llm_log)
    summary = {"exp": "exp_004_tomato_smooth_llm", "model": llm.model, "seed": seed, "llm_calls": llm.n_calls,
               "n_windows": len(windows), "windows": windows,
               "classical_best_bspline_svm": round(float(ref_svm.mean()), 4),
               "classical_bspline_plsda": round(float(ref.mean()), 4),
               "llm_smooth_plsda_mean": (round(float(llm_pls.mean()), 4) if llm_pls.size else None),
               "llm_smooth_logistic_mean": (round(float(llm_log.mean()), 4) if llm_log.size else None),
               "paired_t_p_vs_best": {"plsda": p_pls, "logistic": p_log},
               "indistinguishable_from_best": {"plsda": ind_pls, "logistic": ind_log},
               "per_fold": {"trays": [str(d) for d in dual], "bspline_svm": [round(float(x), 3) for x in ref_svm],
                            "llm_smooth_plsda": [round(float(x), 3) for x in llm_pls]}}
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== exp_004 LLM-critical TOMATO smooth features (cold-LOTO acc) model=%s ===" % llm.model)
    print("LLM windows: %d   gpt-oss calls: %d" % (len(windows), llm.n_calls))
    print("  classical best  bspline+svm_linear : %.3f" % ref_svm.mean())
    print("  LLM smooth + PLS-DA               : %s  (paired-t p=%s vs best -> %s)" % (
        (round(float(llm_pls.mean()), 3) if llm_pls.size else "n/a"), p_pls,
        "INDISTINGUISHABLE" if ind_pls else "distinct"))
    print("  LLM smooth + logistic             : %s  (p=%s -> %s)" % (
        (round(float(llm_log.mean()), 3) if llm_log.size else "n/a"), p_log,
        "INDISTINGUISHABLE" if ind_log else "distinct"))
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    m = next((a for a in args if not a.isdigit()), "gpt-oss-120b")
    s = next((int(a) for a in args if a.isdigit()), 0)
    main(model=m, seed=s)
