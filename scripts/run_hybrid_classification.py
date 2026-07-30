"""Full end-to-end classification of the hybrid pipeline on the tomato disease task.

Answers the question the components alone do not: when the LITERATURE/known features and the
evolutionarily-DISCOVERED novel features are combined, selected, and fed to a downstream
classifier, what is the actual classification accuracy — in-fed and cold-LOTO — versus the
known-features-only and novel-only arms, and versus the project's FedAvg-logistic cold baseline
(MEAN 0.738)?

LEAKAGE-CLEAN cold-LOTO: for each held tray, novel-feature DISCOVERY runs on the OTHER trays
only (the held tray never influences which programs exist). Known indices are row-independent.
Both feature blocks are then computed on all rows (row-independent), standardised on the
training trays, and an L1-logistic (selection + classifier) is fit on train, scored on the held
tray. Three arms: known (30 named indices) / novel-only / hybrid (known ∪ novel).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_hybrid_classification.py
"""

from __future__ import annotations

import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tomato_fl import features as featmod
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.gate import Candidate, NoveltyGate
from tomato_fl.discovery.program import column
from tomato_fl import run_io as RIO
from tomato_fl import llm_budget as LB


def _dual(y, groups):
    return [g for g in np.unique(groups) if len(np.unique(y[groups == g])) == 2]


def _fit_score(Ftr, ytr, Fte, yte, C=0.5):
    """L1-logistic (built-in feature selection) fit on train, accuracy on the held tray."""
    if Ftr.shape[1] == 0:
        maj = int(round(ytr.mean()))
        return float(np.mean(yte == maj))
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000)
    clf.fit(sc.transform(Ftr), ytr)
    return float(clf.score(sc.transform(Fte), yte))


def novel_columns_from_train(X, wl, y, groups, held, *, cfg=None, operator=None,
                             n_perm=400, seed=0):
    """Discover novel (gate-passing) features on the trays != held; return their columns on ALL
    rows (row-independent) and their descriptions. `operator=None` -> deterministic mock;
    pass an LLMOperator for a live LLM search."""
    tr = groups != held
    disc = evolve(X[tr], wl, y[tr], groups[tr], operator=operator,
                  config=cfg or DiscoveryConfig(generations=6, seed=seed), top_k=15)
    if not disc:
        return np.zeros((X.shape[0], 0)), []
    gate = NoveltyGate(X[tr], wl, y[tr], groups[tr], n_perm=n_perm, seed=seed)
    reports = gate.evaluate([Candidate(d.describe, d.column, spec=d.spec, bands_nm=d.bands,
                                       program=d.program) for d in disc])
    progs = [d.program for d, r in zip(disc, reports) if r.is_novel and r.grounding.passed]
    if not progs:
        return np.zeros((X.shape[0], 0)), []
    M = np.column_stack([column(p, X, wl) for p in progs])
    return M, [d.describe for d, r in zip(disc, reports) if r.is_novel and r.grounding.passed]


def main(seed: int = 0, model: str = None, out_path: str = None):
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    Fk, _kn = featmod.compute_feature_matrix(X, wl)                 # 30 known indices (row-indep)
    dual = _dual(y, groups)

    # per-fold novel discovery: deterministic mock (model=None) or a LIVE LLM operator
    operator, llm, cfg = None, None, DiscoveryConfig(generations=6, seed=seed)
    if model:
        from tomato_fl.black_box_llm import BlackBoxLLM
        from tomato_fl.discovery.llm_operator import LLMOperator
        reasoning = LB.is_reasoning_model(model)
        llm = BlackBoxLLM(mock=False, model=model, temperature=0.8,
                          max_tokens=LB.REASONING_MAX_TOKENS if reasoning else 2000, timeout=LB.REASONING_TIMEOUT if reasoning else 90)
        operator = LLMOperator(llm)
        cfg = DiscoveryConfig(n_islands=2, pop=6, generations=2, seed=seed)   # bounded LLM budget
        print("LLM operator: model=%s (per-fold discovery, bounded 2x6x2)" % llm.model)

    per_tray = {}
    for held in dual:
        tr, te = groups != held, groups == held
        Mn, nnames = novel_columns_from_train(X, wl, y, groups, held, cfg=cfg, operator=operator, seed=seed)
        arms = {"known": Fk, "novel_only": Mn, "hybrid": np.hstack([Fk, Mn])}
        per_tray[held] = {a: round(_fit_score(F[tr], y[tr], F[te], y[te]), 3)
                          for a, F in arms.items()}
        per_tray[held]["n_novel"] = Mn.shape[1]

    means = {a: round(float(np.mean([per_tray[t][a] for t in dual])), 3)
             for a in ("known", "novel_only", "hybrid")}
    summary = {"seed": seed, "model": (llm.model if llm else "mock"),
               "protocol": "cold-LOTO, pooled-train L1-logistic (a ceiling vs FedAvg)",
               "fedavg_logistic_cold_baseline": 0.738, "per_tray": per_tray, "cold_mean": means,
               "llm_query_calls": (llm.n_calls if llm else 0),
               "operator_stats": (operator.stats if operator else None)}
    # R74 ran 3 seeds into ONE filename, so only the last survived. Seed is in the tag now.
    out = RIO.resolve_out("hybrid_classification",
                          RIO.run_tag(model=(llm.model if llm else "mock"), seed=seed),
                          out_override=out_path)
    RIO.atomic_write(out, summary, default=str)

    print("=== Hybrid pipeline classification - cold-LOTO (pooled-train L1-logistic), seed=%d ===" % seed)
    print("discovery operator: %s%s" % (
        (llm.model if llm else "deterministic mock"),
        ("  (%d live LLM calls, stats %s)" % (llm.n_calls, operator.stats)) if llm else ""))
    print("baseline: FedAvg full-spectrum logistic cold MEAN = 0.738")
    print("\ntray     known  novel_only  hybrid   n_novel")
    for held in dual:
        p = per_tray[held]
        print("  %-6s %-6s %-11s %-8s %s" % (held, p["known"], p["novel_only"], p["hybrid"], p["n_novel"]))
    print("  %-6s %-6s %-11s %-8s" % ("MEAN", means["known"], means["novel_only"], means["hybrid"]))
    print("\nInterpretation: hybrid vs known-only cold-mean delta = %+.3f "
          "(if ~0, novel features add no cold-transfer accuracy: the METHOD-not-accuracy thesis)."
          % (means["hybrid"] - means["known"]))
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
    import sys
    args = sys.argv[1:]
    out = _take_flag(args, "--out")                 # consume flags BEFORE positionals
    model = args[0] if args and not args[0].isdigit() else None
    seed = next((int(a) for a in args if a.isdigit()), 0)
    main(seed=seed, model=model, out_path=out)
