"""exp_043 - evolutionary (score-fed) LLM feature search, on top of the no-physics prompt.

exp_042 showed the hand-written physics block buys no accuracy. This asks the opposite question:
if the prompt carries no physics but DOES carry feedback -- the best programs so far and how well
they transfer -- does the search find better features?

TWO THINGS THIS BREAKS, both stated rather than buried:
  1. The prompt stops being data-independent. Scores are computed from labels, so this is the
     CAAFE / FeatLLM regime the paper contrasts against, and it is NOT federated-legal: a client
     would have to ship label-derived scores to whoever runs the prompt.
  2. It invites test-tuning. So the evolution runs INSIDE each fold: for held-out tray h, programs
     are scored only on the OTHER trays, and h is untouched until the final fit. Scoring on all
     trays and then reporting leave-one-out would be leakage, which is the failure mode this
     project has already caught several times.

Baseline is the static no-physics bank from exp_042 (same prompt, no feedback, same head/protocol).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_043_evolutionary.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from research_loop.exp_020_model_benchmark import fit_score                      # noqa: E402
from research_loop.models import make_all_models                                 # noqa: E402
from research_loop.sweep import load_task                                        # noqa: E402
from tomato_fl.black_box_llm import BlackBoxLLM                                  # noqa: E402
from tomato_fl.discovery.ledger import RunLedger                                 # noqa: E402
from tomato_fl.discovery.llm_operator import LLMOperator, parse_programs         # noqa: E402
from tomato_fl.discovery.program import column, is_row_independent               # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "experiments", "exp_043_evolutionary")
HEAD, SEED = "calibrated_svm", 0
SEED_CALLS, ROUNDS, ROUND_CALLS, NPER = 2, 2, 2, 16      # 2 + 2*2 = 6 calls per fold


def transfer_score(col, y, g, trays):
    """How well one feature separates classes on the TRAINING trays. 0.5 = chance."""
    a = []
    for t in trays:
        msk = g == t
        if len(set(y[msk].tolist())) < 2:
            continue
        try:
            v = roc_auc_score(y[msk], col[msk])
        except Exception:
            continue
        a.append(max(v, 1.0 - v))
    return float(np.mean(a)) if a else 0.5


def keep_new(cands, have, X, wl):
    """Dedup + the same structural filters used everywhere else (never a score filter)."""
    out = []
    for p in cands:
        d = p.describe()
        if d in have:
            continue
        try:
            c = column(p, X, wl)
            if np.std(c) < 1e-12 or not is_row_independent(p, X, wl):
                continue
        except Exception:
            continue
        have.add(d); out.append(p)
    return out


def evolve_fold(op, X, y, g, wl, train_trays, log):
    """Seed round, then ROUNDS of score-fed refinement. Only train_trays are ever scored."""
    have, progs = set(), []
    for _ in range(SEED_CALLS):
        txt = ""
        try:
            txt = op.llm.complete(op._prompt(NPER, [], {}))
        except Exception:
            pass
        progs += keep_new(parse_programs(txt, wl), have, X, wl)

    for r in range(ROUNDS):
        cols = {p.describe(): column(p, X, wl) for p in progs}
        scores = {d: transfer_score(c, y, g, train_trays) for d, c in cols.items()}
        parents = sorted(progs, key=lambda p: -scores[p.describe()])[:8]
        log.append({"round": r, "n_bank": len(progs),
                    "best": round(max(scores.values()), 4) if scores else None,
                    "parents": [p.describe() for p in parents[:3]]})
        for _ in range(ROUND_CALLS):
            txt = ""
            try:
                txt = op.llm.complete(op._prompt(NPER, parents, scores))
            except Exception:
                pass
            progs += keep_new(parse_programs(txt, wl), have, X, wl)
    return progs


def evaluate(progs, X, y, g, held):
    F = np.column_stack([column(p, X, wl_g) for p in progs]) if progs else np.zeros((len(y), 0))
    F = np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)
    tr, te = g != held, g == held
    pred, s = fit_score(make_all_models(SEED)[HEAD], HEAD, F[tr], y[tr], F[te])
    return float(accuracy_score(y[te], pred)), int(F.shape[1])


def main():
    global wl_g
    os.makedirs(OUT, exist_ok=True)
    X, y, g, wl, _ = load_task("tomato")
    wl_g = wl
    trays = [t for t in np.unique(g) if len(set(y[g == t].tolist())) == 2]
    print("trays:", list(trays))

    res = {"head": HEAD, "seed": SEED, "prompt": "no physics block (physics='')",
           "calls_per_fold": SEED_CALLS + ROUNDS * ROUND_CALLS,
           "protocol": "evolution nested inside each fold; held-out tray never scored",
           "folds": {}}
    accs, nfeat, calls = [], [], 0
    for held in trays:
        train_trays = [t for t in trays if t != held]
        llm = BlackBoxLLM(mock=False, model="gpt-oss-120b", temperature=0.8,
                          max_tokens=6000, timeout=150)
        led = RunLedger(os.path.join(OUT, "ledger_%s.jsonl" % held),
                        meta={"held": str(held), "model": llm.model})
        op = LLMOperator(llm, physics="", ledger=led)          # no physics, as requested
        log = []
        progs = evolve_fold(op, X, y, g, wl, train_trays, log)
        acc, nf = evaluate(progs, X, y, g, held)
        calls += int(llm.n_calls)
        accs.append(acc); nfeat.append(nf)
        res["folds"][str(held)] = {"cold_acc": round(acc, 4), "n_features": nf,
                                   "llm_calls": int(llm.n_calls), "rounds": log,
                                   "programs": [p.describe() for p in progs]}
        print("  held=%-6s feats=%3d  acc=%.4f  (%d calls)" % (held, nf, acc, llm.n_calls))

    res["cold_acc_mean"] = round(float(np.mean(accs)), 4)
    res["n_features_mean"] = round(float(np.mean(nfeat)), 1)
    res["llm_calls_total"] = calls
    print("\nEVOLUTIONARY  mean cold acc = %.4f  (%.0f feats/fold, %d calls total)"
          % (res["cold_acc_mean"], res["n_features_mean"], calls))

    ab = os.path.join(os.path.dirname(__file__), "experiments", "exp_042_prompt_ablation",
                      "metrics.json")
    if os.path.exists(ab):
        base = json.load(open(ab))["arms"]["no_physics"]
        res["baseline_static_no_physics"] = {"cold_acc": base["cold_acc"],
                                             "n_features": base["n_features"]}
        res["delta_vs_static"] = round(res["cold_acc_mean"] - base["cold_acc"], 4)
        print("STATIC no-physics (exp_042) = %.4f  ->  delta %+.4f"
              % (base["cold_acc"], res["delta_vs_static"]))

    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("JSON ->", os.path.join(OUT, "metrics.json"))
    return res


if __name__ == "__main__":
    main()
