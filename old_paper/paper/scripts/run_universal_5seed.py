"""run_universal_5seed.py — 5-seed re-run of the universal recipe for the paper.

Produces mean +/- std over 5 seeds for every universal-model number cited in the paper (condensed
paragraph), so the >=5-seed rule holds for all reported values:
  (1) universal cold-transfer  : milk cold AUC, tomato cold acc  (per-fold-mean primary)
  (2) SNV x smooth ablation    : cold, both tasks, PLS-DA head
  (3) universal in-federation  : milk AUC, tomato acc  (stratified 70/30 per client)

Cold-transfer with full training folds + deterministic latent-linear solvers is seed-invariant
(std ~ 0); in-fed varies with the 70/30 subsample. We report mean +/- std either way.

Reuses the exact harness functions used across experiments/ (no new modeling code):
  research_loop.exp_021_universal_search : feats, build, get_task
  research_loop.exp_020_model_benchmark  : fit_score, dual_groups

Run: PYTHONPATH="Tomato Data FL" .venv-nvflare/Scripts/python.exe paper/scripts/run_universal_5seed.py
Output: research_loop/experiments/paper/universal_5seed.json
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.exp_021_universal_search import feats, build, get_task
from research_loop.exp_020_model_benchmark import fit_score, dual_groups

METRIC = {"milk": "auc", "tomato": "acc"}
SEEDS = range(5)
UNIVERSAL = {"kind": "plsda", "model": "plsda", "rep": "snv:bspline+smooth", "hp": {"n_comp": 16}}


def _spec(snv: bool, smooth: bool):
    rep = ("snv:" if snv else "") + ("bspline+smooth" if smooth else "bspline")
    return {"kind": "plsda", "model": "plsda", "rep": rep, "hp": {"n_comp": 16}}


def cold_perfold_mean(spec, task, seed):
    """Per-fold-mean primary metric over the dual-class leave-one-client-out folds."""
    X, y, g, wl, primary = get_task(task)
    F = feats(task, spec["rep"])[0]
    fold = []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        p, s = fit_score(build(spec, seed), spec.get("model", spec["kind"]), F[tr], y[tr], F[te])
        fold.append(roc_auc_score(y[te], s) if METRIC[task] == "auc" and len(np.unique(y[te])) == 2
                    else accuracy_score(y[te], p))
    return float(np.mean(fold))


def infed(spec, task, seed, tf=0.3):
    """Stratified per-client 70/30; primary metric on the pooled 30% test."""
    X, y, g, wl, primary = get_task(task)
    y = np.asarray(y).astype(int); g = np.asarray(g)
    F = feats(task, spec["rep"])[0]
    rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
    p, s = fit_score(build(spec, seed), spec.get("model", spec["kind"]), F[~te], y[~te], F[te])
    return roc_auc_score(y[te], s) if METRIC[task] == "auc" else accuracy_score(y[te], p)


def ms(vals):
    a = np.asarray(vals, float)
    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std()), 4),
            "seeds": len(a), "values": [round(float(v), 4) for v in a]}


def main():
    out = {"exp": "paper/universal_5seed", "recipe": "SNV -> bspline(10)+smooth -> PLS-DA(16)",
           "seeds": list(SEEDS), "cold": {}, "infed": {}, "ablation_cold": {}}
    print("=== universal recipe, 5 seeds (cold per-fold-mean + in-fed + ablation) ===")
    for task in ("milk", "tomato"):
        out["cold"][task] = ms([cold_perfold_mean(UNIVERSAL, task, s) for s in SEEDS])
        out["infed"][task] = ms([infed(UNIVERSAL, task, s) for s in SEEDS])
        print("  %-7s cold %s = %.4f +/- %.4f | in-fed = %.4f +/- %.4f" % (
            task, METRIC[task], out["cold"][task]["mean"], out["cold"][task]["std"],
            out["infed"][task]["mean"], out["infed"][task]["std"]))
    print("  ablation (SNV x smooth), cold, PLS-DA:")
    for snv in (False, True):
        for smooth in (False, True):
            key = "snv=%s,smooth=%s" % (snv, smooth)
            rec = {}
            for task in ("milk", "tomato"):
                rec[task] = ms([cold_perfold_mean(_spec(snv, smooth), task, s) for s in SEEDS])
            out["ablation_cold"][key] = rec
            print("    %-20s milk %.4f+/-%.4f  tomato %.4f+/-%.4f" % (
                key, rec["milk"]["mean"], rec["milk"]["std"], rec["tomato"]["mean"], rec["tomato"]["std"]))
    od = os.path.join(os.path.dirname(__file__), "..", "..", "research_loop", "experiments", "paper")
    od = os.path.abspath(od); os.makedirs(od, exist_ok=True)
    p = os.path.join(od, "universal_5seed.json")
    json.dump(out, open(p, "w"), indent=2)
    print("JSON ->", p)
    return out


if __name__ == "__main__":
    main()
