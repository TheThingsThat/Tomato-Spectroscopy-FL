"""Multi-seed federated cold-transfer: all 4 aggregators x N seeds -> mean +/- SD.

Identical pipeline/metric to run_live_experiment, repeated across seeds (each seed
re-randomizes example sampling, per-client val splits, and ExpeL shuffles; live runs
also pick up fresh LLM non-determinism) to put error bars on the cold-transfer
numbers. Per-(aggregator, seed, fold) atomic checkpointing + --resume. The
tree / pooled-logistic / FedAvg-logistic baselines are deterministic -> computed once.

Usage:  python scripts/run_multiseed.py [--seeds 5] [--resume]
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix, fedavg_logistic_cold_transfer
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rules import RuleSet, fit_rule_oracle

AGGS = ["cluster", "hybrid", "llm", "expel", "reasoningbank", "expelbank"]


def atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def preflight(am):
    if not resolve_api_key():
        sys.exit("No NaviGator key (~/.navigator_key or NAVIGATOR_API_KEY).")
    out = BlackBoxLLM(provider="navigator", model=am, max_tokens=256).complete("Reply with exactly: ok")
    print(f"[preflight] {am} -> {out!r}", flush=True)


def summarize(state, dual):
    cells = state["cells"]
    print("\n=== multi-seed cold-transfer (mean +/- SD over seeds) ===", flush=True)
    for a in AGGS:
        ms = [c["mean"] for k, c in cells.items()
              if k.startswith(a + "_s") and len(c["folds"]) == len(dual) and "mean" in c]
        if ms:
            print(f"  {a:8s} {np.mean(ms):.3f} +/- {np.std(ms):.3f}   "
                  f"(n_seeds={len(ms)})  seeds={[round(m, 3) for m in ms]}")
    print("  per-tray (mean +/- SD across seeds):")
    for a in AGGS:
        row = []
        for t in dual:
            v = [c["folds"][t] for k, c in cells.items() if k.startswith(a + "_s") and t in c["folds"]]
            if v:
                row.append(f"{t}={np.mean(v):.2f}±{np.std(v):.2f}")
        if row:
            print(f"    {a:8s} " + "  ".join(row))
    b = state.get("baselines", {})
    print("  baselines (deterministic):  "
          f"FedAvg-logistic={b.get('fedavg_logistic', {}).get('MEAN')}  "
          f"pooled-tree={b.get('pooled_tree', {}).get('MEAN')}  "
          f"pooled-logistic={b.get('pooled_logistic', {}).get('MEAN')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--aggregators", nargs="+", default=AGGS)
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fewshot", action="store_true",
                    help="prepend K class-balanced label-only exemplars to the client prompt")
    ap.add_argument("--fewshot-k", type=int, default=4)
    ap.add_argument("--cot", action="store_true",
                    help="Auto-CoT: cluster client leaves -> zero-shot-CoT rationale demos")
    ap.add_argument("--cot-k", type=int, default=4)
    ap.add_argument("--agg-cot", action="store_true",
                    help="reason about cross-site feature-consistency before merging (hybrid/llm)")
    ap.add_argument("--agg-fewshot", action="store_true",
                    help="prepend 'site rules -> consensus' demos to the synthesis prompt (hybrid/llm)")
    ap.add_argument("--agg-fewshot-k", type=int, default=2)
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()
    mode = (("_cot" if args.cot else "") + ("_fewshot" if args.fewshot else "")
            + ("_aggcot" if args.agg_cot else "") + ("_aggfewshot" if args.agg_fewshot else ""))
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda",
                                   f"multiseed{mode}.json")

    if not args.skip_preflight:
        preflight(args.aggregator_model)

    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    X = dom.load()[0]
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t, idx in cidx.items() if len(set(y[idx].tolist())) == 2]
    allg = sorted(set(groups.tolist()))

    state = {"cells": {}, "config": vars(args)}
    if args.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] {len(state['cells'])} cells loaded from {out}", flush=True)

    # deterministic baselines, computed once
    if "baselines" not in state:
        tpt, lpt = {}, {}
        for held in dual:
            tr = np.concatenate([cidx[g] for g in allg if g != held])
            te = cidx[held]
            tree = fit_rule_oracle(Fc[tr], y[tr], subset, max_depth=3)
            log = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr])
            tpt[held] = round(float(tree.accuracy(Fc[te], y[te], subset)), 4)
            lpt[held] = round(float(accuracy_score(y[te], log.predict(X[te]))), 4)
        state["baselines"] = {
            "pooled_tree": {**tpt, "MEAN": round(float(np.mean(list(tpt.values()))), 4)},
            "pooled_logistic": {**lpt, "MEAN": round(float(np.mean(list(lpt.values()))), 4)},
            "fedavg_logistic": fedavg_logistic_cold_transfer(dom)}
        atomic_write(out, state)

    for seed in range(args.seeds):
        for agg in args.aggregators:
            key = f"{agg}_s{seed}"
            cell = state["cells"].get(key, {"folds": {}, "client_calls": 0, "agg_calls": 0})
            if len(cell["folds"]) == len(dual):
                print(f"[skip] {key}", flush=True)
                continue
            for held in dual:
                if held in cell["folds"]:
                    continue
                train = [g for g in allg if g != held]
                tr, te = np.concatenate([cidx[g] for g in train]), cidx[held]
                default = 1 if (y[tr] == 1).mean() >= 0.5 else 0
                cfg = RoundConfig(
                    strategy=agg, client_provider="navigator", client_model=args.client_model,
                    aggregator_provider="navigator", aggregator_model=args.aggregator_model, mock=False,
                    concurrency=args.concurrency, eval_examples_per_client=args.eval_examples,
                    max_rounds=args.rounds, seed=seed, fed_mode="mean",
                    fewshot=args.fewshot, fewshot_k=args.fewshot_k, cot=args.cot, cot_k=args.cot_k,
                    agg_cot=args.agg_cot, agg_fewshot=args.agg_fewshot, agg_fewshot_k=args.agg_fewshot_k)
                try:
                    res = run_insight_refinement(dom, cfg, include_groups=train)
                except Exception as e:
                    print(f"[{key} {held}] ERROR: {e} -- leaving for --resume", flush=True)
                    continue
                grs = RuleSet([i.rule for i in res.best_selected], default)
                cell["folds"][held] = round(float(grs.accuracy(Fc[te], y[te], subset)), 4)
                cell["client_calls"] += res.client_calls
                cell["agg_calls"] += res.aggregator_calls
                state["cells"][key] = cell
                atomic_write(out, state)
                print(f"[{key}] {held} cold={cell['folds'][held]:.3f} "
                      f"(client={res.client_calls} agg={res.aggregator_calls})", flush=True)
            if len(cell["folds"]) == len(dual):
                cell["mean"] = round(float(np.mean(list(cell["folds"].values()))), 4)
            state["cells"][key] = cell
            atomic_write(out, state)
            print(f"[{key}] MEAN={cell.get('mean')}", flush=True)
        summarize(state, dual)

    summarize(state, dual)
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
