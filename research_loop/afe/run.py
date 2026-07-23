"""afe.run - the nested leave-one-tray-out driver.

For each strategy and each held-out tray: build a fold that hides the held-out tray, run the strategy
under a shared budget, then score its final feature bank on the held-out tray across the 10 EVAL_HEADS.
The classical B-spline baseline and the raw-spectrum reference are scored under the identical protocol
so the comparison is like-for-like. Everything lands in a SQLite ledger and a summary metrics.json.

Run:
  PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.run --mock         # 0-API smoke test
  PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.run                # real, gpt-oss-120b
  PYTHONPATH=. .venv-nvflare/Scripts/python.exe -m research_loop.afe.run --strategies caafe,octree --max-calls 16
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from research_loop.afe import common as C
from research_loop.afe.ledger import Ledger
from research_loop.afe.strategies import get_strategies, ORDER
from research_loop.afe.common import (
    EVAL_HEADS, MARGIN, Budget, bspline_matrix, column_on, load_tomato,
    make_fold, score_on_heldout)

OUT = os.path.join(os.path.dirname(__file__), "..", "experiments", "afe_strategy_comparison")
OUT = os.path.abspath(OUT)


def _bank_columns(sources, X, wl):
    """Row-independent columns for a bank on the rows of X; drop any that fail or are constant."""
    cols, keep = [], []
    for s in sources:
        c = column_on(s, X, wl)
        if c is not None and np.std(c) > 1e-12:
            cols.append(c); keep.append(s)
    return (np.column_stack(cols) if cols else np.zeros((X.shape[0], 0))), keep


def score_bank(sources, X_dev, y_dev, X_te, y_te, wl):
    """Score a bank on the held-out tray across EVAL_HEADS. Columns recomputed on dev and test rows
    from the source, so nothing from the strategy's dev-side cache can leak into the held-out score.

    The dev and test matrices MUST carry the same columns in the same order: `keep` is fixed by the
    dev side (non-degenerate on dev, so the train-fit StandardScaler is finite), and the test matrix
    is built from that exact list. A source that fails to COMPUTE on the held-out tray is dropped from
    BOTH sides to preserve alignment; a source that is merely constant on the held-out tray is kept
    (its scaled value is finite because the scaler is fit on dev, where it varies). Without this, a
    per-fold column mismatch makes every head error and the whole fold silently score NaN.
    """
    Cdev, keep = _bank_columns(sources, X_dev, wl)
    if not keep:
        return {"mean": float("nan")}, [], 0
    te_cols = [column_on(s, X_te, wl) for s in keep]
    idx = [i for i, c in enumerate(te_cols) if c is not None]
    if not idx:
        return {"mean": float("nan")}, [], 0
    Cdev = Cdev[:, idx]
    Cte = np.column_stack([te_cols[i] for i in idx])
    keep = [keep[i] for i in idx]
    return score_on_heldout(Cdev, Cte, y_dev, y_te), keep, len(keep)


def baseline_row(name, matrix_fn, X, y, g, wl, trays, ledger):
    """Score a fixed featurizer under the identical nested protocol (no generation, no budget)."""
    per_fold = {}
    for held in trays:
        m = ~np.isin(g, [held]); mt = g == held
        Fdev, Fte = matrix_fn(X[m], wl), matrix_fn(X[mt], wl)
        ph = score_on_heldout(Fdev, Fte, y[m], y[mt], EVAL_HEADS)
        ledger.result(name, held, held, ph["mean"], ph, Fdev.shape[1], 0, 0.0)
        per_fold[str(held)] = ph
    return per_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="use the 0-API MockCodeLLM")
    ap.add_argument("--strategies", default=",".join(ORDER))
    ap.add_argument("--max-calls", type=int, default=20)
    ap.add_argument("--max-seconds", type=float, default=900.0)
    ap.add_argument("--model", default="gpt-oss-120b")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.mock:
        llm = C.MockCodeLLM(seed=C.SEED); backbone = "mock-code"
    else:
        from tomato_fl.black_box_llm import BlackBoxLLM
        llm = BlackBoxLLM(mock=False, model=args.model, temperature=0.8, max_tokens=6000, timeout=150)
        backbone = args.model

    X, y, g, wl, trays = load_tomato()
    ledger = Ledger(os.path.join(args.out, "afe_runs.sqlite"))
    print("tomato: %d samples, trays %s, heads %d, backbone %s, budget %d calls/fold"
          % (len(y), [str(t) for t in trays], len(EVAL_HEADS), backbone, args.max_calls))

    # references under the same protocol
    print("\n[references]")
    refs = {"bspline": baseline_row("bspline", bspline_matrix, X, y, g, wl, trays, ledger),
            "raw": baseline_row("raw", lambda Xs, w: np.nan_to_num(Xs, nan=0.0), X, y, g, wl, trays, ledger)}
    for nm, pf in refs.items():
        mean = float(np.nanmean([pf[str(t)]["mean"] for t in trays]))
        print("  %-8s cold-transfer acc = %.4f" % (nm, mean))
    bspline_mean = float(np.nanmean([refs["bspline"][str(t)]["mean"] for t in trays]))

    summary = {"protocol": "nested leave-one-tray-out, single seed, tomato accuracy",
               "backbone": backbone, "eval_heads": EVAL_HEADS, "budget_calls": args.max_calls,
               "margin": MARGIN, "references": {k: _fold_means(v, trays) for k, v in refs.items()},
               "bspline_mean": bspline_mean, "strategies": {}}

    for strat in get_strategies(args.strategies.split(",")):
        print("\n[%s]" % strat.name)
        fold_scores, calls, cands, walls = {}, 0, 0, 0.0
        for held in trays:
            fold = make_fold(X, y, g, wl, trays, held)
            budget = Budget(args.max_calls, args.max_seconds).start()
            t0 = time.time()
            res = strat.run(fold, budget, llm, ledger)
            wall = time.time() - t0
            Xte, yte = X[g == held], y[g == held]
            ph, kept, nkeep = score_bank(res.sources, fold.X_dev, fold.y_dev, Xte, yte, wl)
            ledger.bank(strat.name, held, kept)
            ledger.result(strat.name, held, held, ph.get("mean"), ph, nkeep, res.n_calls, wall)
            ledger.run(strat.name, held, backbone, args.max_calls, args.max_seconds,
                       res.n_calls, res.n_candidates, wall)
            fold_scores[str(held)] = ph
            calls += res.n_calls; cands += res.n_candidates; walls += wall
            print("  held=%-6s bank=%2d/%2d  dev_fit=%.3f  cold_acc=%.4f  (%d calls, %.0fs)"
                  % (held, nkeep, res.n_candidates, res.dev_fitness if res.dev_fitness == res.dev_fitness
                     else float('nan'), ph.get("mean", float("nan")), res.n_calls, wall))
        mean = float(np.nanmean([fold_scores[str(t)]["mean"] for t in trays]))
        sd = float(np.nanstd([fold_scores[str(t)]["mean"] for t in trays]))
        delta = mean - bspline_mean
        verdict = ("improves" if delta > MARGIN else "worse" if delta < -MARGIN else "parity")
        summary["strategies"][strat.name] = {
            "cold_acc_mean": round(mean, 4), "cold_acc_fold_sd": round(sd, 4),
            "delta_vs_bspline": round(delta, 4), "verdict": verdict,
            "llm_calls": calls, "candidates": cands, "wall_s": round(walls, 1),
            "per_fold": _fold_means(fold_scores, trays)}
        print("  => mean %.4f +/- %.4f | delta vs bspline %+.4f -> %s | %d calls, %.0fs"
              % (mean, sd, delta, verdict, calls, walls))

    ko = summary["strategies"].get("knowledge_only", {}).get("cold_acc_mean")
    if ko is not None:
        for s in summary["strategies"].values():
            s["delta_vs_knowledge_only"] = round(s["cold_acc_mean"] - ko, 4)

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    ledger.close()
    print("\nJSON  -> %s" % os.path.join(args.out, "metrics.json"))
    print("SQLite-> %s" % os.path.join(args.out, "afe_runs.sqlite"))


def _fold_means(fold_scores, trays):
    return {str(t): round(fold_scores[str(t)]["mean"], 4) if fold_scores[str(t)]["mean"] ==
            fold_scores[str(t)]["mean"] else None for t in trays}


if __name__ == "__main__":
    main()
