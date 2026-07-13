"""Multi-seed IN-FEDERATION (Arnab protocol) for the six aggregators + FedAvg baseline.

For each seed: one stratified train/test split per dual tray (test held out of the federation),
each aggregator derives a global insight set from the pooled train splits and is scored on each
tray's test split. FedAvg full-spectrum logistic computed on the same split (deterministic).
Per-(aggregator, seed) atomic checkpointing + --resume. Reports mean +/- SD over seeds.

Usage:  python scripts/run_arnab_multiseed.py [--seeds 5] [--resume]
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit

from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rules import RuleSet

AGGS = ["cluster", "hybrid", "llm", "expel", "reasoningbank", "expelbank"]
TEST_FRAC = 0.3


def atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def split_for_seed(cidx, y, dual, seed):
    train_idx, test_idx = {}, {}
    for t in dual:
        idx = cidx[t]
        tr, te = next(StratifiedShuffleSplit(1, test_size=TEST_FRAC, random_state=seed).split(idx, y[idx]))
        train_idx[t], test_idx[t] = idx[tr], idx[te]
    return train_idx, test_idx


def fedavg_logistic_infed(X, y, train_idx, test_idx, dual, C=1.0):
    cnt = np.array([len(train_idx[t]) for t in dual], float)
    means = np.array([X[train_idx[t]].mean(0) for t in dual])
    vars = np.array([X[train_idx[t]].var(0) for t in dual])
    gmean = np.average(means, 0, weights=cnt)
    gstd = np.sqrt(np.average(vars, 0, weights=cnt) +
                   np.average((means - gmean) ** 2, 0, weights=cnt)) + 1e-9
    coefs, ints, wts = [], [], []
    for t in dual:
        lr = LogisticRegression(C=C, max_iter=5000).fit((X[train_idx[t]] - gmean) / gstd, y[train_idx[t]])
        coefs.append(lr.coef_[0]); ints.append(lr.intercept_[0]); wts.append(len(train_idx[t]))
    gc = np.average(coefs, 0, weights=np.array(wts, float))
    gi = float(np.average(ints, weights=np.array(wts, float)))
    per = {}
    for t in dual:
        te = test_idx[t]
        pred = (((X[te] - gmean) / gstd) @ gc + gi > 0).astype(int)
        per[t] = {"acc": round(float((pred == y[te]).mean()), 4),
                  "f1": round(float(f1_score(y[te], pred, zero_division=0)), 4)}
    return {"per_tray": per,
            "general_acc": round(float(np.mean([per[t]["acc"] for t in dual])), 4),
            "general_f1": round(float(np.mean([per[t]["f1"] for t in dual])), 4)}


def summarize(state, dual, rows):
    cells = state["cells"]
    print("\n=== IN-FEDERATION multi-seed (GENERAL acc mean +/- SD over seeds) ===", flush=True)
    for a in rows:
        accs = [c["general_acc"] for k, c in cells.items() if k.startswith(a + "_s")]
        if accs:
            print(f"  {a:14s} {np.mean(accs):.3f} +/- {np.std(accs):.3f}  (n={len(accs)})", flush=True)
    print("  per-tray acc (mean +/- SD):", flush=True)
    for a in rows:
        row = []
        for t in dual:
            v = [c["per_tray"][t]["acc"] for k, c in cells.items()
                 if k.startswith(a + "_s") and t in c.get("per_tray", {})]
            if v:
                row.append(f"{t}={np.mean(v):.2f}±{np.std(v):.2f}")
        if row:
            print(f"    {a:14s} " + "  ".join(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--aggregators", nargs="+", default=AGGS)
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fewshot", action="store_true",
                    help="prepend K class-balanced label-only exemplars to the client prompt")
    ap.add_argument("--fewshot-k", type=int, default=4)
    ap.add_argument("--cot", action="store_true",
                    help="Auto-CoT: cluster client leaves -> zero-shot-CoT rationale demos")
    ap.add_argument("--cot-k", type=int, default=4)
    ap.add_argument("--show-work", action="store_true",
                    help="clients get feature formulas + a worked CTR2 calc and must show their arithmetic")
    ap.add_argument("--client-max-tokens", type=int, default=128,
                    help="client completion budget; raise for CoT/show-work so reasoning+answer both fit")
    ap.add_argument("--agg-cot", action="store_true",
                    help="reason about cross-site feature-consistency before merging (hybrid/llm)")
    ap.add_argument("--agg-fewshot", action="store_true",
                    help="prepend 'site rules -> consensus' demos to the synthesis prompt (hybrid/llm)")
    ap.add_argument("--agg-fewshot-k", type=int, default=2)
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()
    mode = (("_cot" if args.cot else "") + ("_fewshot" if args.fewshot else "")
            + ("_showwork" if args.show_work else "")
            + ("_aggcot" if args.agg_cot else "") + ("_aggfewshot" if args.agg_fewshot else ""))
    out = os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda", f"arnab_multiseed{mode}.json")

    if not args.skip_preflight:
        if not resolve_api_key():
            sys.exit("No NaviGator key.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=args.aggregator_model,
                                              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    X = dom.load()[0]
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t in sorted(cidx) if len(set(y[cidx[t]].tolist())) == 2]

    state = {"cells": {}, "config": vars(args)}
    if args.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] {len(state['cells'])} cells", flush=True)

    for seed in range(args.seeds):
        train_idx, test_idx = split_for_seed(cidx, y, dual, seed)
        train_pool = np.concatenate([train_idx[t] for t in dual])
        default = 1 if (y[train_pool] == 1).mean() >= 0.5 else 0

        fkey = f"fedavg_logistic_s{seed}"
        if fkey not in state["cells"]:
            state["cells"][fkey] = fedavg_logistic_infed(X, y, train_idx, test_idx, dual)
            atomic_write(out, state)

        for agg in args.aggregators:
            key = f"{agg}_s{seed}"
            if key in state["cells"]:
                print(f"[skip] {key}", flush=True)
                continue
            cfg = RoundConfig(strategy=agg, client_provider="navigator", client_model=args.client_model,
                              aggregator_provider="navigator", aggregator_model=args.aggregator_model,
                              mock=False, concurrency=args.concurrency, eval_examples_per_client=args.eval_examples,
                              max_rounds=args.rounds, seed=seed, fed_mode="mean",
                              client_max_tokens=args.client_max_tokens,
                              fewshot=args.fewshot, fewshot_k=args.fewshot_k, cot=args.cot, cot_k=args.cot_k,
                              show_work=args.show_work,
                              agg_cot=args.agg_cot, agg_fewshot=args.agg_fewshot, agg_fewshot_k=args.agg_fewshot_k)
            try:
                res = run_insight_refinement(dom, cfg, include_groups=dual, include_indices=train_pool)
            except Exception as e:
                print(f"[{key}] ERROR: {e} -- leaving for --resume", flush=True)
                continue
            grs = RuleSet([i.rule for i in res.best_selected], default)
            per = {}
            for t in dual:
                te = test_idx[t]
                pred = grs.predict(Fc[te], subset)
                per[t] = {"acc": round(float((pred == y[te]).mean()), 4),
                          "f1": round(float(f1_score(y[te], pred, zero_division=0)), 4)}
            state["cells"][key] = {
                "per_tray": per,
                "general_acc": round(float(np.mean([per[t]["acc"] for t in dual])), 4),
                "general_f1": round(float(np.mean([per[t]["f1"] for t in dual])), 4),
                "rules": [i.rule.text() for i in res.best_selected],
                "history": res.history,   # per-round val_acc trajectory (for the graphs)
                "demos": res.demos,       # per-client few-shot/CoT demo blocks actually used
                "aggregator_calls": res.aggregator_calls}
            atomic_write(out, state)
            print(f"[{key}] GENERAL={state['cells'][key]['general_acc']:.3f}  "
                  f"rules={state['cells'][key]['rules']}", flush=True)
        summarize(state, dual, args.aggregators + ["fedavg_logistic"])

    summarize(state, dual, args.aggregators + ["fedavg_logistic"])
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
