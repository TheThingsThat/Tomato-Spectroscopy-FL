"""exp_005 — Test the MILK-winning approach (LLM band-math bank -> linear SVM) on TOMATO.

Symmetry check: exp_003's exact pipeline — the LLM generates a band-math bank (ratios/curvatures/
continuum-depths) which a linear SVM classifies — WON on milk (0.781 vs bspline 0.719, 8/8 weeks,
p=0.004). Here we run the identical approach on tomato (default LLM BST band-math prompt), cold-LOTO.
Prior: it should LOSE — tomato's transfer signal is smooth SHAPE, and band-math caps ~0.75 (exp_001).
We measure it with the same rigor: per-fold paired-t AND per-sample McNemar vs the classical best
(bspline + linear SVM = 0.889).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_005_tomato_bandmath_llm.py [model] [seed]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import chi2, ttest_rel
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from tomato_fl import pairwise_features as pw
from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.ledger import RunLedger
from tomato_fl.discovery.llm_operator import LLMOperator
from tomato_fl.discovery.program import column

from research_loop.exp_003_milk_llm import llm_generate_bank  # same bank-generation as the milk win


def linsvc():
    return make_pipeline(StandardScaler(), LinearSVC(max_iter=5000, dual="auto"))


def main(model="gpt-oss-120b", seed=0, n_calls=6, n_per=16):
    if not model or model == "mock":
        raise SystemExit("exp_005 requires a real LLM (it generates the band-math bank).")
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    Fb, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    specs, _ = pw.enumerate_pairwise(wl, step=40.0)
    Fenum = np.nan_to_num(pw.materialize(specs, X, wl)[0], nan=0.0, posinf=0.0, neginf=0.0)

    from tomato_fl.black_box_llm import BlackBoxLLM
    llm = BlackBoxLLM(mock=False, model=model, temperature=0.8, max_tokens=6000, timeout=150)
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_005_tomato_bandmath_llm")
    os.makedirs(od, exist_ok=True)
    ledger = RunLedger(os.path.join(od, "ledger.jsonl"), meta={"model": llm.model, "seed": seed})
    op = LLMOperator(llm, ledger=ledger)          # DEFAULT tomato BST band-math prompt (avoid = 30 indices)

    progs = llm_generate_bank(op, X, wl, n_calls=n_calls, n_per=n_per)   # same as exp_003
    Fllm = (np.column_stack([column(p, X, wl) for p in progs]) if progs
            else np.zeros((X.shape[0], 0)))

    # per-fold cold-LOTO: accuracy + pooled per-sample predictions
    pb = np.full(len(y), -1); pl = np.full(len(y), -1)
    accs = {"llm_bank_svm": [], "bspline_svm": [], "enum_bank_svm": []}
    for h in dual:
        tr, te = g != h, g == h
        # LLM band-math + LinearSVC (the approach under test)
        if Fllm.shape[1]:
            cl = linsvc().fit(Fllm[tr], y[tr]); pl[te] = cl.predict(Fllm[te])
            accs["llm_bank_svm"].append(accuracy_score(y[te], pl[te]))
        # classical best: bspline + SVC(linear) = 0.889
        cb = make_pipeline(StandardScaler(), SVC(kernel="linear")).fit(Fb[tr], y[tr])
        pb[te] = cb.predict(Fb[te]); accs["bspline_svm"].append(accuracy_score(y[te], pb[te]))
        # classical band-math reference
        ce = linsvc().fit(Fenum[tr], y[tr]); accs["enum_bank_svm"].append(accuracy_score(y[te], ce.predict(Fenum[te])))
    mean = {k: round(float(np.mean(v)), 4) for k, v in accs.items()}

    # significance vs classical best (bspline+svm)
    al, ab = np.array(accs["llm_bank_svm"]), np.array(accs["bspline_svm"])
    pfold = round(float(ttest_rel(ab, al).pvalue), 4) if al.size == ab.size and np.std(ab - al) > 0 else None
    m = g != "Tray2"
    cb_ok, cl_ok = (pb[m] == y[m]), (pl[m] == y[m])
    n10 = int((cb_ok & ~cl_ok).sum()); n01 = int((~cb_ok & cl_ok).sum())
    stat = (abs(n10 - n01) - 1) ** 2 / max(1, n10 + n01); pmc = float(chi2.sf(stat, 1))

    summary = {"exp": "exp_005_tomato_bandmath_llm", "model": llm.model, "seed": seed,
               "approach": "LLM band-math bank -> LinearSVC (identical to exp_003 milk win)",
               "llm_calls": llm.n_calls, "n_llm_features": Fllm.shape[1],
               "llm_features": [p.describe() for p in progs][:40],
               "cold_acc_mean": mean, "classical_best_bspline_svm": mean["bspline_svm"],
               "per_fold_paired_t_p_vs_best": pfold,
               "mcnemar_vs_best": {"bspline_only_correct": n10, "llm_only_correct": n01,
                                   "chi2": round(stat, 3), "p": round(pmc, 5),
                                   "verdict": ("classical genuinely better" if (pmc < 0.05 and n10 > n01)
                                               else ("llm genuinely better" if (pmc < 0.05 and n01 > n10)
                                                     else "indistinguishable"))},
               "pooled_cold_acc": {"bspline_svm": round(float(cb_ok.mean()), 4),
                                   "llm_bank_svm": round(float(cl_ok.mean()), 4)}}
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== exp_005 MILK-WINNING APPROACH on TOMATO (LLM band-math -> LinearSVC, cold-LOTO acc) ===")
    print("LLM band-math features: %d   gpt-oss calls: %d" % (Fllm.shape[1], llm.n_calls))
    print("  llm_bank_svm   : %.3f   <- approach under test" % mean["llm_bank_svm"])
    print("  bspline_svm    : %.3f   (classical best)" % mean["bspline_svm"])
    print("  enum_bank_svm  : %.3f   (classical band-math)" % mean["enum_bank_svm"])
    print("  per-fold paired-t p (vs best) = %s ; per-sample McNemar p = %.4f -> %s" % (
        pfold, pmc, summary["mcnemar_vs_best"]["verdict"]))
    print("  pooled cold acc: bspline %.3f  vs  llm %.3f" % (cb_ok.mean(), cl_ok.mean()))
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    m = next((a for a in args if not a.isdigit()), "gpt-oss-120b")
    s = next((int(a) for a in args if a.isdigit()), 0)
    main(model=m, seed=s)
