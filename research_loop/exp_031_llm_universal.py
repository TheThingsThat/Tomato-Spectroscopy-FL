"""exp_031 — LLM-CRITICAL universal model: the LLM generates the smooth-window features.

Ties the universal-model result back to the project's LLM-in-the-loop theme. The universal recipe's `smooth`
block (classical mean-normalized window-means) is replaced by an LLM-GENERATED Gaussian-window bank (exp_009
style): the LLM proposes (center, sigma) smoothing windows tiling each task's range; we compute mean-norm
Gaussian projections on the SNV'd spectrum and concatenate with SNV:bspline -> PLS-DA. Both tasks, cold-LOTO.
If it matches the classical-smooth universal model (milk ~0.79, tomato ~0.87), the universal model is
LLM-critical (LLM = smooth-feature generator). Bounded: 2 LLM calls/task.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_031_llm_universal.py [model]
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.sweep import load_task
from research_loop.exp_020_model_benchmark import dual_groups
from tomato_fl.bspline_features import compute_bspline_matrix

METRIC = {"milk": "auc", "tomato": "acc"}
RANGES = {"milk": (960, 1690), "tomato": (380, 1021)}
PHYS = {"milk": "fat C-H ~1150/1210, protein N-H ~1500/1020, lactose ~1060, water ~970/1450 nm",
        "tomato": "red edge ~700-750, chlorophyll ~670-690, NIR plateau ~780-920, water ~970 nm"}


def prompt(task, n):
    lo, hi = RANGES[task]
    return ("You are a %s NIR/VIS spectroscopy expert. Bands of interest: %s. Propose %d Gaussian smoothing "
            "windows that TILE %d-%d nm to summarize the smooth curve shape for disease discrimination. Each "
            "is (center_nm, sigma_nm), sigma ~20-45 nm, centers spaced to cover the range with overlap.\n"
            'RESPOND with EXACTLY one JSON object, no prose: {"windows":[{"center":<nm>,"sigma":<nm>},...]}'
            % (task, PHYS[task], n, lo, hi))


def parse_windows(text, lo, hi):
    out = []
    try:
        obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
        for w in obj.get("windows", []):
            c, s = float(w["center"]), float(w["sigma"])
            if lo - 20 <= c <= hi + 20 and 5 <= s <= 120:
                out.append((c, s))
        if out:
            return out
    except Exception:
        pass
    for mm in re.finditer(r'"center"\s*:\s*(\d+(?:\.\d+)?)\D+?"sigma"\s*:\s*(\d+(?:\.\d+)?)', text):
        c, s = float(mm.group(1)), float(mm.group(2))
        if lo - 20 <= c <= hi + 20 and 5 <= s <= 120:
            out.append((c, s))
    return out


def gauss(Xsnv, wl, windows):
    cols = []
    for c, s in windows:
        w = np.exp(-0.5 * ((wl - c) / s) ** 2); w = w / (w.sum() + 1e-12)
        cols.append(Xsnv @ w)
    return np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=0.0, neginf=0.0) if cols \
        else np.zeros((Xsnv.shape[0], 0))


def evaluate(task, windows):
    X, y, g, wl, primary = load_task(task)
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g); wl = np.asarray(wl, float)
    Xs = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)   # SNV
    Fb, _ = compute_bspline_matrix(Xs, wl, n_basis=10, spectrum_norm="mean")
    Fg = gauss(Xs, wl, windows)
    F = np.nan_to_num(np.column_stack([Fb, Fg]), nan=0.0, posinf=0.0, neginf=0.0)
    fold = []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        nc = min(16, F.shape[1], max(1, tr.sum() - 1))
        s = PLSRegression(n_components=nc).fit(F[tr], y[tr].astype(float)).predict(F[te]).ravel()
        fold.append(roc_auc_score(y[te], s) if METRIC[task] == "auc" and len(np.unique(y[te])) == 2
                    else accuracy_score(y[te], (s > 0.5).astype(int)))
    return round(float(np.mean(fold)), 4)


def main(model="gpt-oss-120b"):
    from tomato_fl.black_box_llm import BlackBoxLLM
    llm = BlackBoxLLM(mock=False, model=model, temperature=0.6, max_tokens=6000, timeout=150)
    ref = {"milk": 0.788, "tomato": 0.868}   # classical-smooth universal
    out = {"exp": "exp_031_llm_universal", "model": llm.model, "classical_smooth_universal": ref, "results": {}}
    print("=== exp_031 LLM-critical universal (SNV:bspline + LLM-Gaussian-smooth -> PLS-DA) ===")
    for task in ("milk", "tomato"):
        lo, hi = RANGES[task]
        windows = []
        for _ in range(2):
            try:
                windows += parse_windows(llm.complete(prompt(task, 20)), lo, hi)
            except Exception:
                pass
        windows = list({(round(c), round(s)) for c, s in windows})
        val = evaluate(task, windows) if windows else float("nan")
        out["results"][task] = {"n_windows": len(windows), "cold": val, "metric": METRIC[task],
                                "classical_smooth": ref[task], "matches": bool(abs(val - ref[task]) <= 0.015)}
        print("  %-7s LLM %d windows -> cold %s=%.4f  (classical-smooth universal %.3f)  %s" % (
            task, len(windows), METRIC[task], val, ref[task],
            "MATCHES" if abs(val - ref[task]) <= 0.015 else "differs"))
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_031_llm_universal")
    os.makedirs(od, exist_ok=True)
    out["llm_calls"] = llm.n_calls
    json.dump(out, open(os.path.join(od, "metrics.json"), "w"), indent=2, default=str)
    print("gpt-oss calls:", llm.n_calls, "| JSON ->", os.path.join(od, "metrics.json"))
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gpt-oss-120b")
