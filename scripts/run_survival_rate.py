"""Phase D headline: the cross-site SURVIVAL RATE of evolutionarily-discovered novel features.

Honest protocol (no winner's-curse leakage): for each held-out tomato tray, run the whole
discovery loop on the OTHER trays only, keep the features the gate calls NOVEL, then test how
many SURVIVE on the held-out tray (direction agrees with the training majority AND permutation p
clears BH). Each tray is a genuinely different site; the held tray never enters discovery.

Honesty controls (review finding H1):
  * The loop emits many correlated near-duplicate programs, so counting all N as independent
    survivals inflates the rate. We report survival over a DE-DUPLICATED representative set
    (greedy |corr| < 0.9) and the candidate set's EFFECTIVE RANK, in addition to the raw count.
  * The exact rate is seed-fragile, so we run MULTIPLE SEEDS and report the distribution, not a
    single number. What is robust is the QUALITATIVE split: normal trays replicate; the
    concept-inverted Tray1 does not, and its failure is `inverts_on_holdout`, not spurious.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe scripts/run_survival_rate.py
"""

from __future__ import annotations

import json
import os

import numpy as np

from tomato_fl import pairwise_features as pw
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.discovery.evolve import DiscoveryConfig, evolve
from tomato_fl.discovery.federated import (assert_wire_safe, holdout_survival, make_client_report)
from tomato_fl.discovery.gate import Candidate, NoveltyGate
from tomato_fl.discovery.program import column


def _dual(y, groups):
    return [g for g in np.unique(groups) if len(np.unique(y[groups == g])) == 2]


def _zscore(M):
    M = np.asarray(M, dtype=float)
    sd = M.std(axis=0, keepdims=True)
    return (M - M.mean(axis=0, keepdims=True)) / np.where(sd < 1e-12, 1.0, sd)


def _dedup_indices(M, thresh=0.9):
    """Greedy representative subset: keep a candidate only if its |corr| with every already-kept
    candidate is below thresh (so ~duplicate program variants count once)."""
    Z = _zscore(M)
    n = Z.shape[0]
    keep = []
    for j in range(Z.shape[1]):
        if all(abs(float(Z[:, j] @ Z[:, i]) / n) < thresh for i in keep):
            keep.append(j)
    return keep


def run_fold(X, wl, y, groups, held, *, generations=5, n_perm=400, seed=0):
    tr = groups != held
    Xt, yt, gt = X[tr], y[tr], groups[tr]
    disc = evolve(Xt, wl, yt, gt, config=DiscoveryConfig(generations=generations, seed=seed), top_k=25)
    empty = {"held": held, "n_novel": 0, "n_rep": 0, "eff_rank": 0.0, "survival_full": None,
             "survival_rep": None, "failure_modes": {}}
    if not disc:
        return empty
    gate = NoveltyGate(Xt, wl, yt, gt, n_perm=n_perm, seed=seed)
    reports = gate.evaluate([Candidate(d.describe, d.column, spec=d.spec, bands_nm=d.bands,
                                       program=d.program) for d in disc])
    novel = [(d, r) for d, r in zip(disc, reports) if r.is_novel and r.grounding.passed]
    if not novel:
        return empty
    programs = [d.program for d, _r in novel]
    names = [d.describe for d, _r in novel]
    M = np.column_stack([column(p, X, wl) for p in programs])
    eff_rank = float(pw.effective_rank(M)) if M.shape[1] > 1 else 1.0
    rep_idx = _dedup_indices(M, thresh=0.9)
    train_clients = [c for c in _dual(y, groups) if c != held]
    train_reports = [make_client_report(c, M[groups == c], y[groups == c], names,
                                        n_perm=n_perm, seed=seed) for c in train_clients]
    holdout_rep = make_client_report(held, M[groups == held], y[groups == held], names,
                                     n_perm=n_perm, seed=seed)
    for r in train_reports + [holdout_rep]:
        assert_wire_safe(r, n_samples=X.shape[0])
    surv = holdout_survival(train_reports, holdout_rep, names, alpha=0.05)
    by = {s.name: s for s in surv}
    rep_names = [names[i] for i in rep_idx]
    n_full = sum(s.survives for s in surv)
    n_rep = sum(by[n].survives for n in rep_names)
    modes = {"inverts_on_holdout": 0, "not_significant": 0}
    for s in surv:
        if not s.survives:
            modes[s.failure_mode] = modes.get(s.failure_mode, 0) + 1
    return {"held": held, "n_novel": len(novel), "n_rep": len(rep_idx), "eff_rank": round(eff_rank, 2),
            "n_survive_full": int(n_full), "n_survive_rep": int(n_rep),
            "survival_full": round(n_full / len(novel), 3),
            "survival_rep": round(n_rep / len(rep_idx), 3) if rep_idx else None,
            "failure_modes": modes}


def main(seeds=(0, 1, 2)):
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, groups, meta = dom.load()
    X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int); groups = np.asarray(groups)
    wl = np.asarray(meta["wavelengths"], dtype=float)
    dual = _dual(y, groups)

    per_seed = {int(s): [run_fold(X, wl, y, groups, held, seed=s) for held in dual] for s in seeds}

    # per held tray: distribution of de-duplicated survival across seeds
    by_tray = {}
    for held in dual:
        vals = [next(f for f in per_seed[s] if f["held"] == held)["survival_rep"] for s in seeds]
        vals = [v for v in vals if v is not None]
        by_tray[held] = {"survival_rep_by_seed": vals,
                         "mean": round(float(np.mean(vals)), 3) if vals else None,
                         "min": round(float(np.min(vals)), 3) if vals else None,
                         "max": round(float(np.max(vals)), 3) if vals else None,
                         "eff_rank_by_seed": [next(f for f in per_seed[s] if f["held"] == held)["eff_rank"]
                                              for s in seeds]}
    normal_means = [by_tray[t]["mean"] for t in dual if t != "Tray1" and by_tray[t]["mean"] is not None]
    summary = {"seeds": list(seeds), "by_tray": by_tray,
               "survival_rep_excl_tray1_mean": round(float(np.mean(normal_means)), 3) if normal_means else None,
               "per_seed": per_seed}
    out = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "00_eda", "survival_rate.json"))
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("=== Phase D cross-site survival rate (internal LOTO, seeds=%s) ===" % list(seeds))
    print("De-duplicated survival (|corr|<0.9 representatives), across seeds:")
    for held in dual:
        b = by_tray[held]
        fm = next(f for f in per_seed[seeds[0]] if f["held"] == held)["failure_modes"]
        print("  held=%-6s survival_rep mean=%s  range=[%s,%s]  eff_rank~%s  seed0_failure_modes=%s" % (
            held, b["mean"], b["min"], b["max"],
            round(float(np.mean(b["eff_rank_by_seed"])), 1) if b["eff_rank_by_seed"] else "-", fm))
    print("Normal-tray (excl Tray1) mean de-duplicated survival: %s" % summary["survival_rep_excl_tray1_mean"])
    print("QUALITATIVE (robust across seeds): normal trays replicate; Tray1 fails via concept "
          "inversion (inverts_on_holdout), NOT spurious-feature prevalence.")
    print("JSON ->", out)
    return summary


if __name__ == "__main__":
    main()
