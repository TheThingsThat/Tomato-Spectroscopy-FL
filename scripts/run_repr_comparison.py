"""Logistic regression on three feature REPRESENTATIONS, classifier held fixed:
  (1) RAW spectra (~300 bands), (2) B-SPLINE coefficients (10), (3) NOVEL-only features from the
  LLM discovery pipeline. Only the representation changes; the head is a standardised
  LogisticRegression (L2) throughout, so the comparison isolates the representation.

Protocols: in-fed (per-client 70/30) and leakage-clean cold-LOTO (leave-one-tray-out). The
NOVEL arm's features are DISCOVERED on the training rows only (per fold for cold-LOTO; on the
in-fed train pool), so the held-out rows never influence which features exist.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_repr_comparison.py [model]
     (model defaults to gpt-oss-120b for the novel arm; pass "mock" for the 0-API grammar op)
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tomato_fl import features as featmod
from tomato_fl.bspline_features import compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.gate import Candidate, NoveltyGate
from tomato_fl.discovery.program import column
from tomato_fl import run_io as RIO
from tomato_fl import llm_budget as LB


def _dual(y, groups):
    return [g for g in np.unique(groups) if len(np.unique(y[groups == g])) == 2]


def logistic_acc(Ftr, ytr, Fte, yte):
    """Standardised L2 logistic regression, fit on train, accuracy on test (the fixed head)."""
    if Ftr.shape[1] == 0:
        return float(np.mean(yte == int(round(ytr.mean()))))
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Ftr), ytr)
    return float(clf.score(sc.transform(Fte), yte))


def discover_programs(Xtr, wl, ytr, gtr, operator, cfg, n_perm=400, seed=0, data_mode=None):
    """Return (novel_only_programs, all_programs, n_rediscovery). Same LLM discovery; the gate
    filter separates the two. data_mode in {None, 'profile', 'curves'} injects a data block
    computed on THESE training rows only (leakage-clean per fold)."""
    if data_mode and operator is not None:
        from tomato_fl.discovery import llm_operator as lo
        operator.data_context = (lo.class_mean_curves(Xtr, wl, ytr) if data_mode == "curves"
                                 else lo.spectral_summary(Xtr, wl, ytr, gtr))   # TRAIN-ONLY
    disc = evolve(Xtr, wl, ytr, gtr, operator=operator, config=cfg, top_k=15)
    if not disc:
        return [], [], 0
    gate = NoveltyGate(Xtr, wl, ytr, gtr, n_perm=n_perm, seed=seed)
    reps = gate.evaluate([Candidate(d.describe, d.column, spec=d.spec, bands_nm=d.bands,
                                    program=d.program) for d in disc])
    all_progs = [d.program for d in disc]
    novel = [d.program for d, r in zip(disc, reps) if r.is_novel and r.grounding.passed]
    n_redisc = sum(1 for r in reps if not r.is_novel)
    return novel, all_progs, n_redisc


def _cols(progs, X, wl):
    return (np.column_stack([column(p, X, wl) for p in progs]) if progs
            else np.zeros((X.shape[0], 0)))


def representations(X, wl, novel_progs, all_progs):
    bspl, _n = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    return {"raw": np.asarray(X, dtype=float), "bspline": bspl,
            "novel_only": _cols(novel_progs, X, wl),        # gate ENABLED
            "llm_all": _cols(all_progs, X, wl)}             # gate DISABLED


def infed_masks(y, groups, seed=0, test_frac=0.3):
    rng = np.random.default_rng(seed)
    test = np.zeros(len(y), dtype=bool)
    for g in np.unique(groups):
        for c in (0, 1):
            idx = np.where((groups == g) & (y == c))[0]
            if len(idx) == 0:
                continue
            k = max(1, int(round(test_frac * len(idx))))
            test[rng.choice(idx, size=min(k, len(idx)), replace=False)] = True
    return ~test, test


def main(model="gpt-oss-120b", seed=0, data_mode=None, out_path=None):
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    dual = _dual(y, groups)

    operator, llm = None, None
    cfg = DiscoveryConfig(generations=6, seed=seed)
    if model and model != "mock":
        from tomato_fl.black_box_llm import BlackBoxLLM
        from tomato_fl.discovery.llm_operator import LLMOperator
        reasoning = LB.is_reasoning_model(model)
        llm = BlackBoxLLM(mock=False, model=model, temperature=0.8,
                          max_tokens=LB.REASONING_MAX_TOKENS if reasoning else 2000, timeout=LB.REASONING_TIMEOUT if reasoning else 90)
        operator = LLMOperator(llm)
        cfg = DiscoveryConfig(n_islands=2, pop=6, generations=2, seed=seed)   # bounded budget

    arms = ("raw", "bspline", "novel_only", "llm_all")

    # ---- in-fed (per-client 70/30); features discovered on the train pool ----
    tr, te = infed_masks(y, groups, seed=seed)
    nv_if, all_if, _nr = discover_programs(X[tr], wl, y[tr], groups[tr], operator, cfg,
                                           seed=seed, data_mode=data_mode)
    R = representations(X, wl, nv_if, all_if)
    infed = {a: round(logistic_acc(R[a][tr], y[tr], R[a][te], y[te]), 3) for a in arms}
    dim_map = {"raw": X.shape[1], "bspline": 10,
               "novel_only": R["novel_only"].shape[1], "llm_all": R["llm_all"].shape[1]}

    # ---- cold-LOTO (leakage-clean; features discovered per fold on the other trays) ----
    cold = {a: {} for a in arms}
    redisc = []
    for held in dual:
        m_tr, m_te = groups != held, groups == held
        nv, allp, nred = discover_programs(X[m_tr], wl, y[m_tr], groups[m_tr], operator, cfg,
                                           seed=seed, data_mode=data_mode)
        Rf = representations(X, wl, nv, allp)
        for a in arms:
            cold[a][held] = round(logistic_acc(Rf[a][m_tr], y[m_tr], Rf[a][m_te], y[m_te]), 3)
        redisc.append({"held": str(held), "n_novel_only": len(nv), "n_llm_all": len(allp),
                       "n_rediscovery_removed_by_gate": nred})
    cold_mean = {a: round(float(np.mean([cold[a][t] for t in dual])), 3) for a in arms}

    summary = {"seed": seed, "model": (llm.model if llm else "mock"), "data_mode": data_mode,
               "head": "StandardScaler + LogisticRegression (L2)",
               "infed": infed, "cold_per_tray": cold, "cold_mean": cold_mean, "dims": dim_map,
               "gate_effect_per_fold": redisc, "fedavg_raw_cold_baseline": 0.738,
               "llm_query_calls": (llm.n_calls if llm else 0),
               "operator_stats": (operator.stats if operator else None)}
    # seed is now in the tag: R79/R80/R82/R83 were all seed-0 and a multiseed re-run (B5) would
    # otherwise overwrite itself. "nogate" is the historical label for the ungrounded variant.
    out = RIO.resolve_out("repr_comparison",
                          RIO.run_tag(data_mode=data_mode, seed=seed,
                                      variant=None if data_mode else "nogate"),
                          out_override=out_path)
    RIO.atomic_write(out, summary, default=str)

    print("=== Logistic regression on representations, head FIXED, seed=%d ===" % seed)
    print("novel-arm operator: %s%s   data_mode=%s" % (
        (llm.model if llm else "deterministic mock"),
        ("  (%d LLM calls, %s)" % (llm.n_calls, operator.stats)) if llm else "", data_mode))
    print("novel_only = gate ENABLED (novel+grounded);  llm_all = gate DISABLED (all top-15)\n")
    print("representation        in-fed   cold-LOTO mean   (Tray1 / Tray3 / Tray4 / Tray5)")
    for a in arms:
        pt = " / ".join("%.3f" % cold[a][t] for t in dual)
        print("  %-18s  %-7s  %-14s   %s" % ("%s(%d)" % (a, dim_map[a]), infed[a], cold_mean[a], pt))
    print("\ngate removed on avg %.1f of the top-15 LLM features per cold fold as rediscoveries "
          "(llm_all keeps them; novel_only drops them)" %
          float(np.mean([d["n_rediscovery_removed_by_gate"] for d in redisc])))
    print("JSON ->", out)
    return summary


def _take_flag(args, name):
    """Pop `--name VALUE` out of `args` and return VALUE (or None).

    Flags MUST be consumed before positionals are parsed. P0.4 appended flag scans AFTER the
    existing positional parse, which made `--out PATH` land in `int(sys.argv[2])` (crash) and made
    a flag VALUE become the model id in run_repr_comparison. Consume first, then parse positionals.
    """
    if name in args:
        i = args.index(name)
        val = args[i + 1] if i + 1 < len(args) else None
        del args[i:i + 2]
        return val
    return None

if __name__ == "__main__":
    _args = sys.argv[1:]
    _seed = _take_flag(_args, "--seed")             # consume flags BEFORE the model positional,
    _out = _take_flag(_args, "--out")               # else a flag VALUE becomes the model id
    _mode = "curves" if "curves" in _args else ("profile" if "data" in _args else None)
    _m = next((a for a in _args if a not in ("data", "curves")), "gpt-oss-120b")
    main(model=_m, data_mode=_mode, seed=int(_seed) if _seed is not None else 0, out_path=_out)
