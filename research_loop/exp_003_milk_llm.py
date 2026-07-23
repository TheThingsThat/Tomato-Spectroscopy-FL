"""exp_003 — LLM-CRITICAL milk mastitis pipeline (the achievable win).

Milk's signal is subtle composition/scattering RATIOS (band-math), not smooth shape — exp_001 showed a
band-math bank + linear SVM hits cold AUC ~0.769 vs B-spline ~0.707. The LLM *emits* band-math, so:
the LLM generates a band-math bank ONCE (data-independent, physics-guided → trivially train-safe), we
compute those features and classify each held week (leave-one-week-out) with a linear SVM. Target:
statistically indistinguishable from / beating the classical B-spline baseline (0.707).

NOTE (bug found exp_003): the grammar's MockOperator / grammar-fallback band pool is TOMATO-only
(380-1021 nm); on milk only 970 nm is in-range+grounded so `_leaf`'s `while b==a` loop infinite-loops.
So we prompt the LLM DIRECTLY (no grammar-fallback topup) and require a real model here.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_003_milk_llm.py [model] [seed]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from tomato_fl import milk_features as mf
from tomato_fl import pairwise_features as pw
from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import MilkNIRDomain
from tomato_fl.discovery.ledger import RunLedger
from tomato_fl.discovery.llm_operator import LLMOperator, parse_programs
from tomato_fl.discovery.program import column, is_row_independent

CSV = r"C:/Users/ziyou.tian/Desktop/Milk Near Infared Data/data_table.csv"
TASK = "distinguish milk with MASTITIS (elevated somatic cell count, SCC>200) from healthy milk"
MODALITY = "milk NIR transmittance spectra (960-1690 nm)"
PHYSICS = ("NIR window absorptions: fat C-H ~1150/1210 nm; protein N-H ~1500 & 1020 nm; lactose O-H "
           "~1060 nm; water O-H ~970/1450 nm; free/bound water ~1412/1472 nm; scatter/baseline ~1300 nm. "
           "Somatic cells have NO direct NIR band, so mastitis shows only as subtle composition/scatter "
           "shifts (elevated chloride & protein, altered fat-globule scattering, lowered lactose).")


def svm_auc(Ftr, ytr, Fte, yte):
    if Ftr.shape[1] == 0 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None
    clf = make_pipeline(StandardScaler(), LinearSVC(max_iter=5000, dual="auto")).fit(Ftr, ytr)
    return float(roc_auc_score(yte, clf.decision_function(Fte)))


def enum_bank(X, wl):
    specs, _ = pw.enumerate_pairwise(wl, step=40.0)
    M, _n = pw.materialize(specs, X, wl)
    return np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)


def llm_generate_bank(op, X, wl, n_calls=6, n_per=16):
    """Prompt the LLM operator DIRECTLY n_calls times for band-math programs (NO grammar-fallback topup,
    which infinite-loops on milk). Data-independent (prompt+physics only) → generated ONCE, trivially
    train-safe. Dedup + keep row-independent, non-degenerate columns."""
    wl = np.asarray(wl, float)
    raw = []
    for _ in range(n_calls):
        prompt = op._prompt(n_per, [], {})
        try:
            text = op.llm.complete(prompt)
        except Exception:
            text = ""
        parsed = parse_programs(text, wl)
        if op.ledger is not None:
            op.ledger.log_call(prompt=prompt, reply=text, parsed=parsed, fallback=[],
                               model=getattr(op.llm, "model", None))
        raw += parsed
    seen, keep = set(), []
    for p in raw:
        d = p.describe()
        if d in seen:
            continue
        try:
            c = column(p, X, wl)
            if np.std(c) < 1e-12 or not is_row_independent(p, X, wl):
                continue
        except Exception:
            continue
        seen.add(d); keep.append(p)
    return keep


def main(model="gpt-oss-120b", seed=0, n_calls=6, n_per=16):
    if not model or model == "mock":
        raise SystemExit("exp_003 requires a real LLM (the grammar's mock band pool is tomato-only and "
                         "infinite-loops on milk). Pass e.g. gpt-oss-120b.")
    dom = MilkNIRDomain(CSV, group="SET", target="SCC", scc_thresh=200.0, feature_mode="named")
    X, y, groups, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], float)
    Fb, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    Fdsl = enum_bank(X, wl)

    from tomato_fl.black_box_llm import BlackBoxLLM
    llm = BlackBoxLLM(mock=False, model=model, temperature=0.8, max_tokens=6000, timeout=150)
    od = os.path.join(os.path.dirname(__file__), "experiments", "exp_003_milk_llm")
    os.makedirs(od, exist_ok=True)
    ledger = RunLedger(os.path.join(od, "ledger.jsonl"), meta={"model": llm.model, "seed": seed})
    op = LLMOperator(llm, task=TASK, modality=MODALITY, physics=PHYSICS,
                     avoid_names=", ".join(mf.FEATURE_NAMES), ledger=ledger)

    progs = llm_generate_bank(op, X, wl, n_calls=n_calls, n_per=n_per)   # ~n_calls LLM calls, ONCE
    Fllm = (np.column_stack([column(p, X, wl) for p in progs]) if progs
            else np.zeros((X.shape[0], 0)))

    weeks = sorted(np.unique(groups).tolist())
    cold = {"llm_bank_svm": [], "bspline_svm": [], "enum_bank_svm": []}
    for held in weeks:
        tr, te = groups != held, groups == held
        for name, F in (("llm_bank_svm", Fllm), ("bspline_svm", Fb), ("enum_bank_svm", Fdsl)):
            a = svm_auc(F[tr], y[tr], F[te], y[te])
            if a is not None:
                cold[name].append(a)
    res = {k: round(float(np.mean(v)), 4) for k, v in cold.items()}
    res_std = {k: round(float(np.std(v)), 4) for k, v in cold.items()}

    summary = {"exp": "exp_003_milk_llm", "model": llm.model, "seed": seed,
               "protocol": "leave-one-week-out cold AUC, LinearSVC head; LLM band-math bank generated ONCE",
               "n_calls": n_calls, "n_per": n_per, "n_llm_features": Fllm.shape[1],
               "llm_features": [p.describe() for p in progs], "llm_calls": llm.n_calls,
               "cold_auc_mean": res, "cold_auc_std": res_std,
               "classical_baseline_bspline": 0.707, "classical_ceiling_enum_bank": 0.769}
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== exp_003 LLM-critical MILK (leave-one-week-out cold AUC, LinearSVC) model=%s ===" % llm.model)
    print("LLM band-math features: %d   gpt-oss calls: %d" % (Fllm.shape[1], llm.n_calls))
    print("  llm_bank_svm   : %.3f ± %.3f   <- LLM-CRITICAL" % (res.get("llm_bank_svm", float("nan")), res_std.get("llm_bank_svm", 0)))
    print("  bspline_svm    : %.3f ± %.3f   (classical baseline 0.707)" % (res.get("bspline_svm", float("nan")), res_std.get("bspline_svm", 0)))
    print("  enum_bank_svm  : %.3f ± %.3f   (classical band-math ceiling 0.769)" % (res.get("enum_bank_svm", float("nan")), res_std.get("enum_bank_svm", 0)))
    print("JSON ->", os.path.join(od, "metrics.json"))
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    m = next((a for a in args if not a.isdigit()), "gpt-oss-120b")
    s = next((int(a) for a in args if a.isdigit()), 0)
    main(model=m, seed=s)
