"""exp_017 (tomato beat-both loop) — does FEW-SHOT target adaptation break the concept-shift ceiling?

exp_016 proved cold-LOTO is capped by concept inversion (P(y|x) flips on Tray1/Tray3) — irreducible with
ZERO target labels. The realistic federated setting is not zero-label: each client has a FEW labeled
samples. This measures the honest empirical question: if we add k labeled samples from the held-out target
tray to training (evaluating on the REMAINING target samples), does cold-transfer break past 0.889?

If a few shots (k=3..20) lift the weak trays sharply, that (a) CONFIRMS concept shift is the barrier
(a few target labels reveal the flipped direction) and (b) is the one honest route to beating classical —
transparently a RELAXED protocol (few-shot FL), NOT the frozen zero-label cold-LOTO. We report classical
B-spline+SVM vs k; a later step tests whether an LLM-critical feature set beats classical in this regime.

Honest eval: the k shots are drawn from the target tray, model trained on {all source} + {k target shots},
scored on the target tray's remaining samples; averaged over many random shot draws (multiple seeds).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_017_tomato_fewshot.py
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

N_DRAWS = 20


def bspline(X, wl):
    F, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="linear"))


def fewshot_fold(F, y, g, target, k, draws=N_DRAWS):
    """Train on {all non-target} + {k labeled target shots}; score on remaining target samples."""
    src = g != target
    tgt_idx = np.where(g == target)[0]
    ytgt = y[tgt_idx]
    accs = []
    for seed in range(draws):
        rng = np.random.default_rng(1000 + seed)
        if k == 0:
            tr_idx = np.where(src)[0]
            te_idx = tgt_idx
        else:
            # stratified k shots from the target tray
            shots = []
            for cls in (0, 1):
                c = tgt_idx[ytgt == cls]
                if len(c):
                    shots += list(rng.choice(c, min(k // 2, len(c)), replace=False))
            shots = np.array(shots)
            te_idx = np.array([i for i in tgt_idx if i not in set(shots)])
            tr_idx = np.concatenate([np.where(src)[0], shots])
        clf = svm().fit(F[tr_idx], y[tr_idx])
        accs.append(accuracy_score(y[te_idx], clf.predict(F[te_idx])))
        if k == 0:
            break
    return float(np.mean(accs))


def main():
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    F = bspline(X, wl)

    ks = [0, 3, 5, 10, 20]
    table = {}
    for k in ks:
        perfold = {t: round(fewshot_fold(F, y, g, t, k), 3) for t in dual}
        table[k] = {"perfold": perfold, "mean": round(float(np.mean(list(perfold.values()))), 4)}

    summary = {"exp": "exp_017_tomato_fewshot", "classifier": "bspline10+svm_linear",
               "frozen_zeroshot_cold": table[0]["mean"], "by_k": table,
               "note": "k>0 is a RELAXED few-shot FL protocol, not the frozen zero-label cold-LOTO"}
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_017_tomato_fewshot")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("=== exp_017 few-shot target adaptation (classical B-spline+SVM) ===")
    print("k(shots)  Tray1  Tray3  Tray4  Tray5   mean-cold")
    for k in ks:
        pf = table[k]["perfold"]
        print("  %-6d  %.3f  %.3f  %.3f  %.3f    %.4f%s" % (
            k, pf.get("Tray1", float("nan")), pf.get("Tray3", float("nan")),
            pf.get("Tray4", float("nan")), pf.get("Tray5", float("nan")), table[k]["mean"],
            "   <- frozen zero-shot (concept-shift ceiling)" if k == 0 else ""))
    print("\ninterpretation: a sharp jump from k=0 to small k CONFIRMS concept shift is the barrier,")
    print("and few-shot FL is the honest route past 0.889 (relaxed protocol).")
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    main()
