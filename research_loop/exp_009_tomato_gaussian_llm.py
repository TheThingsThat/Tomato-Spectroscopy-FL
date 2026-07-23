"""exp_009 (tomato-only loop) — LLM-CRITICAL Gaussian-window smooth features (the promising path).

exp_007/the Gaussian probe found that SMOOTH GAUSSIAN-WINDOW PROJECTIONS (16-24 windows, mean-normalized)
reach cold-LOTO 0.859 and are STATISTICALLY INDISTINGUISHABLE from the classical best bspline+svm 0.884
(McNemar p=0.06-0.11), where boxcar window-means (0.843) were significantly worse (p=0.006). A Gaussian
window (Gaussian-weighted average of the spectrum around a center) is a legitimate LLM-generatable feature.

So: the LLM proposes (center_nm, sigma_nm) Gaussian smoothing windows tiling 380-1021 nm; we compute the
mean-normalized Gaussian-window projections (row-independent, data-independent → train-safe) → linear SVM,
cold-LOTO. If it lands ~0.85-0.86 and is McNemar-indistinguishable from bspline, tomato is CLEARED by a
genuinely LLM-critical pipeline. Multi-seed.

Run: PYTHONPATH=. python research_loop/exp_009_tomato_gaussian_llm.py [model] [n_seeds]
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.ledger import RunLedger

PROMPT = (
    "You are a plant-disease VIS/NIR spectroscopy expert. Tomato-seedling leaf reflectance is measured over "
    "380-1021 nm. Bacterial Spot changes the overall SMOOTH SHAPE of the reflectance curve (red edge ~700-750 "
    "shifts, NIR plateau ~780-920 changes, chlorophyll well ~670-690, water ~970). The transfer-robust signal "
    "is the smooth curve shape captured by a bank of overlapping smoothing windows.\n\n"
    "TASK: propose %d Gaussian smoothing windows that together TILE 400-1010 nm and summarize the curve shape "
    "for disease-vs-healthy discrimination. Each window is (center_nm, sigma_nm); sigma ~15-45 nm; space centers "
    "~30-45 nm apart to cover the whole range with overlap (denser near the red edge and NIR plateau).\n\n"
    'RESPOND with EXACTLY one JSON object, no prose:\n{"windows": [{"center": <nm>, "sigma": <nm>}, ...]}')


def parse_windows(text):
    out = []
    try:
        obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
        for w in obj.get("windows", []):
            c, s = float(w["center"]), float(w["sigma"])
            if 380 <= c <= 1021 and 5 <= s <= 100:
                out.append((c, s))
        return out
    except Exception:
        for mm in re.finditer(r'"center"\s*:\s*(\d+(?:\.\d+)?)\D+?"sigma"\s*:\s*(\d+(?:\.\d+)?)', text):
            c, s = float(mm.group(1)), float(mm.group(2))
            if 380 <= c <= 1021 and 5 <= s <= 100:
                out.append((c, s))
        return out


def gauss_features(X, wl, windows):
    Xn = X / (X.mean(axis=1, keepdims=True) + 1e-9)
    cols = []
    for c, s in windows:
        w = np.exp(-0.5 * ((wl - c) / s) ** 2)
        w = w / (w.sum() + 1e-12)
        cols.append(Xn @ w)
    F = np.column_stack(cols) if cols else np.zeros((X.shape[0], 0))
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def cold_pred(F, y, g, dual):
    p = np.full(len(y), -1)
    for h in dual:
        tr, te = g != h, g == h
        p[te] = make_pipeline(StandardScaler(), SVC(kernel="linear")).fit(F[tr], y[tr]).predict(F[te])
    return p


def main(model="gpt-oss-120b", n_seeds=2, n_per=24, n_calls=2):
    if not model or model == "mock":
        raise SystemExit("exp_009 requires a real LLM (it proposes the Gaussian windows).")
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    m = g != "Tray2"
    Fb, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    pb = cold_pred(Fb, y, g, dual)
    ref_acc = float(accuracy_score(y[m], pb[m]))

    from tomato_fl.black_box_llm import BlackBoxLLM
    llm = BlackBoxLLM(mock=False, model=model, temperature=0.7, max_tokens=6000, timeout=150)
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_009_tomato_gaussian_llm")
    os.makedirs(od, exist_ok=True)
    ledger = RunLedger(os.path.join(od, "ledger.jsonl"), meta={"model": llm.model})

    seed_res = []
    for seed in range(n_seeds):
        windows = []
        for _ in range(n_calls):
            try:
                txt = llm.complete(PROMPT % n_per)
            except Exception:
                txt = ""
            w = parse_windows(txt)
            ledger._append({"kind": "call", "seed": seed, "n_windows": len(w), "windows": w, "reply": txt[:400]})
            windows += w
        windows = list({(round(c), round(s)) for c, s in windows})
        F = gauss_features(X, wl, windows)
        pc = cold_pred(F, y, g, dual) if F.shape[1] else np.full(len(y), -1)
        acc = float(accuracy_score(y[m], pc[m])) if F.shape[1] else float("nan")
        cb, cc = (pb[m] == y[m]), (pc[m] == y[m])
        n10 = int((cb & ~cc).sum()); n01 = int((~cb & cc).sum())
        stat = (abs(n10 - n01) - 1) ** 2 / max(1, n10 + n01); p = float(chi2.sf(stat, 1))
        seed_res.append({"seed": seed, "n_windows": len(windows), "cold_acc": round(acc, 4),
                         "mcnemar_p_vs_bspline": round(p, 4), "n_bspline_only": n10, "n_llm_only": n01,
                         "indistinguishable": bool(p > 0.05)})

    accs = [r["cold_acc"] for r in seed_res]
    best = max(seed_res, key=lambda r: r["cold_acc"])
    summary = {"exp": "exp_009_tomato_gaussian_llm", "model": llm.model, "n_seeds": n_seeds,
               "classical_best_bspline_svm": round(ref_acc, 4), "llm_calls": llm.n_calls,
               "cold_acc_mean": round(float(np.mean(accs)), 4), "cold_acc_best": best["cold_acc"],
               "all_indistinguishable": all(r["indistinguishable"] for r in seed_res),
               "seed_results": seed_res}
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== exp_009 LLM-critical Gaussian-window smooth features on TOMATO (cold-LOTO acc) ===")
    print("classical best bspline+svm = %.3f   gpt-oss calls = %d" % (ref_acc, llm.n_calls))
    for r in seed_res:
        print("  seed %d: %d windows, cold_acc=%.3f, McNemar p=%.3f -> %s" % (
            r["seed"], r["n_windows"], r["cold_acc"], r["mcnemar_p_vs_bspline"],
            "INDISTINGUISHABLE" if r["indistinguishable"] else "bspline better"))
    print("mean=%.3f best=%.3f  all-indistinguishable=%s" % (
        np.mean(accs), best["cold_acc"], summary["all_indistinguishable"]))
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    mdl = next((a for a in args if not a.isdigit()), "gpt-oss-120b")
    ns = next((int(a) for a in args if a.isdigit()), 2)
    main(model=mdl, n_seeds=ns)
