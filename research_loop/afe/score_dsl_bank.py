"""Score the ORIGINAL DSL band-math LLM generator under the harness's exact protocol.

The five afe strategies emit free-form Python feature code. The user's shipped generator emits the
JSON DSL (ratio/norm_diff/continuum/curvature/combine) and is DATA-INDEPENDENT (generated once from
the physics prompt, no labels). So it is scored exactly like the B-spline reference: reconstruct the
bank 0-API from the stored ledgers, and for each held-out tray fit the 10 EVAL_HEADS on the dev rows
and predict the held-out tray, mean over folds. This lands the original generator as extra rows in the
same nested-LOTO / 10-head / single-seed comparison, directly against the literature methods.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.score_dsl_bank
"""
from __future__ import annotations

import json
import os

import numpy as np

from research_loop.afe.common import EVAL_HEADS, MARGIN, load_tomato, score_on_heldout
from research_loop.afe.ledger import Ledger
from research_loop.exp_006_classifiers_on_llm_feats import reconstruct_bank
from tomato_fl.discovery.ledger import parse_describe
from tomato_fl.discovery.program import column

EXP = os.path.join(os.path.dirname(__file__), "..", "experiments")
OUT = os.path.abspath(os.path.join(EXP, "afe_strategy_comparison"))


def bank_matrix(progs, X, wl):
    cols = [column(p, X, wl) for p in progs if p is not None]
    M = np.column_stack(cols) if cols else np.zeros((X.shape[0], 0))
    return np.nan_to_num(np.asarray(M, float), nan=0.0, posinf=0.0, neginf=0.0)


def score_fixed_bank(progs, X, y, g, wl, trays):
    """Nested LOTO across trays, 10 heads. A data-independent bank needs no per-fold regeneration."""
    per_fold = {}
    for held in trays:
        m, mt = ~np.isin(g, [held]), g == held
        Fdev, Fte = bank_matrix(progs, X[m], wl), bank_matrix(progs, X[mt], wl)
        # keep columns non-degenerate on dev, same set on both sides (as the harness scorer does)
        keep = [j for j in range(Fdev.shape[1]) if np.std(Fdev[:, j]) > 1e-12]
        per_fold[str(held)] = score_on_heldout(Fdev[:, keep], Fte[:, keep], y[m], y[mt], EVAL_HEADS)
    return per_fold


def from_describe(path, arm):
    d = json.load(open(path))["arms"][arm]["programs"]
    return [parse_describe(s) for s in d]


def main():
    X, y, g, wl, trays = load_tomato()
    ab = os.path.join(EXP, "exp_042_prompt_ablation", "metrics.json")

    banks = {
        "dsl_physics_full": reconstruct_bank("tomato", X, wl),          # the shipped paper bank
        "dsl_physics_1run": from_describe(ab, "physics_matched"),        # one fresh 6x16 shipped-prompt run
        "dsl_no_physics": from_describe(ab, "no_physics"),               # prompt without the physics block
    }

    led = Ledger(os.path.join(OUT, "afe_runs.sqlite"))
    bspline = _ref_mean(led, "bspline")
    ko = _ref_mean(led, "knowledge_only")

    print("Original DSL band-math generator vs the five literature strategies")
    print("(tomato, nested LOTO, 10 heads, single seed; identical protocol)\n")
    print("%-24s %8s %7s  %10s  %s" % ("bank", "cold_acc", "fold_sd", "dvs_bspl", "per-tray"))
    rows = {}
    for name, progs in banks.items():
        n = sum(1 for p in progs if p is not None)
        pf = score_fixed_bank(progs, X, y, g, wl, trays)
        means = [pf[str(t)]["mean"] for t in trays]
        mean, sd = float(np.nanmean(means)), float(np.nanstd(means))
        rows[name] = (mean, sd, n, pf)
        led.result("%s (n=%d)" % (name, n), "ALL", "nested", mean,
                   {"mean": mean, **{("tray_%s" % t): pf[str(t)]["mean"] for t in trays}}, n, 0, 0.0)
        print("%-24s %8.4f %7.4f  %+10.4f  %s" % (
            "%s (n=%d)" % (name, n), mean, sd, mean - bspline,
            "  ".join("%s=%.3f" % (t, pf[str(t)]["mean"]) for t in trays)))

    print("\nreferences under the same protocol:")
    print("  B-spline (classical)          %.4f" % bspline)
    print("  knowledge-only (code, 1-pass) %.4f" % ko)
    for s in ("caafe", "octree", "llm_fe", "drsr"):
        print("  %-29s %.4f" % (s, _ref_mean(led, s)))

    best = max(rows.items(), key=lambda kv: kv[1][0])
    print("\nBest original band-math bank: %s = %.4f (%s vs B-spline %.4f)"
          % (best[0], best[1][0],
             "improves" if best[1][0] - bspline > MARGIN else
             "worse" if best[1][0] - bspline < -MARGIN else "parity", bspline))
    led.close()


def _ref_mean(led, strategy):
    r = led.query("SELECT AVG(mean_acc) FROM results WHERE strategy=? AND mean_acc IS NOT NULL",
                  (strategy,))
    return float(r[0][0]) if r and r[0][0] is not None else float("nan")


if __name__ == "__main__":
    main()
