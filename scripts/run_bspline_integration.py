"""Integrate B-splines into the LLM feature discovery (B-splines are the champion representation,
cold-LOTO 0.862). Two integrations, both leakage-clean, head held fixed (standardised L2 logistic):

  * novel_smooth  -- the LLM discovers + computes its features on the B-spline-SMOOTHED spectrum
                     (each spectrum reconstructed from its B-spline fit = a denoised curve), so its
                     curvature / continuum-depth features are computed on the smooth curve rather
                     than noisy raw bands. Grounding = (a) the discriminability profile.
  * bspline+novel -- HYBRID: the 10 B-spline coefficients (the strong representation) CONCATENATED
                     with the LLM's smoothed novel features -> does the LLM add anything to B-splines?

Compared against raw (300 bands) and bspline (10 coeffs). Per-fold discovery on the training trays
only. Smoothing is row-independent (each spectrum reconstructed alone) -> no leakage.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_bspline_integration.py [model]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tomato_fl.bspline_features import bspline_design, compute_bspline_matrix
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.gate import Candidate, NoveltyGate
from tomato_fl.discovery.llm_operator import spectral_summary
from tomato_fl.discovery.program import column
from tomato_fl import run_io as RIO
from tomato_fl import llm_budget as LB


def bspline_smooth(X, wl, n_basis=16, degree=3):
    """Reconstruct each spectrum from its B-spline fit -> a denoised smooth curve on the same
    grid. Row-independent (each spectrum fitted + reconstructed alone) -> leakage-free."""
    C, _ = compute_bspline_matrix(X, wl, n_basis=n_basis, degree=degree, spectrum_norm="none")
    B, _ = bspline_design(np.asarray(wl, dtype=float), n_basis=n_basis, degree=degree)
    return C @ B.T


def _dual(y, groups):
    return [g for g in np.unique(groups) if len(np.unique(y[groups == g])) == 2]


def logistic_acc(Ftr, ytr, Fte, yte):
    if Ftr.shape[1] == 0:
        return float(np.mean(yte == int(round(ytr.mean()))))
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Ftr), ytr)
    return float(clf.score(sc.transform(Fte), yte))


def _cols(progs, Xf, wl):
    return (np.column_stack([column(p, Xf, wl) for p in progs]) if progs
            else np.zeros((Xf.shape[0], 0)))


def discover_novel_on(Xdisc, wl, ytr, gtr, operator, cfg, seed=0, n_perm=400):
    """Discover on Xdisc (the SMOOTHED training spectra), profile-grounded (option a, train-only)."""
    if operator is not None:
        operator.data_context = spectral_summary(Xdisc, wl, ytr, gtr)     # (a) profile, TRAIN-ONLY
    disc = evolve(Xdisc, wl, ytr, gtr, operator=operator, config=cfg, top_k=15)
    if not disc:
        return []
    gate = NoveltyGate(Xdisc, wl, ytr, gtr, n_perm=n_perm, seed=seed)
    reps = gate.evaluate([Candidate(d.describe, d.column, spec=d.spec, bands_nm=d.bands,
                                    program=d.program) for d in disc])
    return [d.program for d, r in zip(disc, reps) if r.is_novel and r.grounding.passed]


def main(model="gpt-oss-120b", seed=0, n_basis_smooth=16, out_path=None):
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    dual = _dual(y, groups)

    Xs = bspline_smooth(X, wl, n_basis=n_basis_smooth)              # denoised spectra (row-indep)
    Fb, _bn = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")   # champion rep

    operator, llm = None, None
    cfg = DiscoveryConfig(generations=6, seed=seed)
    if model and model != "mock":
        from tomato_fl.black_box_llm import BlackBoxLLM
        from tomato_fl.discovery.llm_operator import LLMOperator
        reasoning = LB.is_reasoning_model(model)
        llm = BlackBoxLLM(mock=False, model=model, temperature=0.8,
                          max_tokens=LB.REASONING_MAX_TOKENS if reasoning else 2000, timeout=LB.REASONING_TIMEOUT if reasoning else 90)
        operator = LLMOperator(llm)
        cfg = DiscoveryConfig(n_islands=2, pop=6, generations=2, seed=seed)

    arms = ("raw", "bspline", "novel_smooth", "bspline+novel")
    cold = {a: {} for a in arms}
    n_novel = []
    for held in dual:
        m_tr, m_te = groups != held, groups == held
        novel = discover_novel_on(Xs[m_tr], wl, y[m_tr], groups[m_tr], operator, cfg, seed=seed)
        nov = _cols(novel, Xs, wl)                                  # features on SMOOTHED spectra
        n_novel.append(nov.shape[1])
        F = {"raw": X, "bspline": Fb, "novel_smooth": nov, "bspline+novel": np.hstack([Fb, nov])}
        for a in arms:
            cold[a][held] = round(logistic_acc(F[a][m_tr], y[m_tr], F[a][m_te], y[m_te]), 3)
    cold_mean = {a: round(float(np.mean([cold[a][t] for t in dual])), 3) for a in arms}

    summary = {"seed": seed, "model": (llm.model if llm else "mock"), "grounding": "profile (a)",
               "n_basis_smooth": n_basis_smooth, "head": "StandardScaler + LogisticRegression (L2)",
               "cold_per_tray": cold, "cold_mean": cold_mean, "avg_n_novel": float(np.mean(n_novel)),
               "llm_query_calls": (llm.n_calls if llm else 0)}
    # R84 wrote all 3 seeds to this one path; only the last survived, which is exactly how the
    # seed-0 "win" (0.880 > 0.862) came to look robust. Model+seed are in the tag now.
    out = RIO.resolve_out("bspline_integration",
                          RIO.run_tag(model=(llm.model if llm else "mock"), seed=seed),
                          out_override=out_path)
    RIO.atomic_write(out, summary, default=str)

    print("=== B-spline integration into LLM discovery (cold-LOTO, head fixed), seed=%d ===" % seed)
    print("novel arm: features on B-spline-SMOOTHED spectra (n_basis=%d), (a)-profile grounded; op=%s%s"
          % (n_basis_smooth, (llm.model if llm else "mock"),
             ("  (%d LLM calls)" % llm.n_calls) if llm else ""))
    print("\nrepresentation        cold-LOTO mean   (Tray1 / Tray3 / Tray4 / Tray5)")
    for a in arms:
        pt = " / ".join("%.3f" % cold[a][t] for t in dual)
        print("  %-18s  %-14s   %s" % (a, cold_mean[a], pt))
    print("\nJSON ->", out)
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
    args = sys.argv[1:]
    out = _take_flag(args, "--out")                 # consume flags BEFORE positionals
    m = next((a for a in args if not a.isdigit()), "gpt-oss-120b")
    s_ = next((int(a) for a in args if a.isdigit()), 0)
    main(model=m, seed=s_, out_path=out)
