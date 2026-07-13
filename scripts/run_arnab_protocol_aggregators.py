"""Our four LLM aggregators under Arnab's IN-FEDERATION protocol (NO cold tray).

Every dual-class tray participates: the insight loop derives ONE global rule set from
the union of all trays' TRAIN splits, then we test that set on each tray's held-out TEST
split (never seen by the loop) — the FedAvg-in-federation analog of his slide 13, but with
LLM-synthesized interpretable rules instead of logistic weights.

Single stratified split (seed 0, test_frac 0.3), matching scripts/run_arnab_protocol.py so
the numbers line up with the logistic in-federation table (RESULTS_LOG §8). Live (NaviGator);
per-aggregator atomic checkpoint + --resume.

Usage:  python scripts/run_arnab_protocol_aggregators.py [--resume]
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


def fedavg_logistic_infed(X, y, train_idx, test_idx, dual, C=1.0):
    """FedAvg full-spectrum logistic on the SAME in-federation split (the +1 baseline row):
    federated standardization from per-tray (count/mean/var), local logistic per tray, average
    weights, score each tray's held-out test split. Deterministic — no API."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregators", nargs="+", default=AGGS)
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()
    out = os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda", "arnab_aggregators.json")

    if not args.skip_preflight:
        if not resolve_api_key():
            sys.exit("No NaviGator key.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=args.aggregator_model,
                                              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t in sorted(cidx) if len(set(y[cidx[t]].tolist())) == 2]

    # one stratified train/test split per tray (test held out from the federation)
    train_idx, test_idx = {}, {}
    for t in dual:
        idx = cidx[t]
        tr, te = next(StratifiedShuffleSplit(1, test_size=TEST_FRAC, random_state=args.seed).split(idx, y[idx]))
        train_idx[t], test_idx[t] = idx[tr], idx[te]
    train_pool = np.concatenate([train_idx[t] for t in dual])
    default = 1 if (y[train_pool] == 1).mean() >= 0.5 else 0
    print(f"in-federation: clients={dual}  train_pool={len(train_pool)}  "
          f"test/tray={{{', '.join(f'{t}:{len(test_idx[t])}' for t in dual)}}}  default_cls={default}\n", flush=True)

    state = {"folds_meta": {t: int(len(test_idx[t])) for t in dual}, "results": {}}
    if args.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] {list(state['results'])}", flush=True)

    # +1 baseline row: FedAvg full-spectrum logistic on the SAME split (deterministic, no API)
    X_full = dom.load()[0]
    state["results"]["fedavg_logistic"] = fedavg_logistic_infed(X_full, y, train_idx, test_idx, dual)
    atomic_write(out, state)
    fa = state["results"]["fedavg_logistic"]
    print(f"[fedavg_logistic] GENERAL={fa['general_acc']:.3f}/{fa['general_f1']:.3f} (deterministic)\n", flush=True)

    for agg in args.aggregators:
        if agg in state["results"]:
            print(f"[skip] {agg}", flush=True)
            continue
        cfg = RoundConfig(strategy=agg, client_provider="navigator", client_model=args.client_model,
                          aggregator_provider="navigator", aggregator_model=args.aggregator_model,
                          mock=False, concurrency=args.concurrency, eval_examples_per_client=args.eval_examples,
                          max_rounds=args.rounds, seed=args.seed, fed_mode="mean")
        print(f"\n[run] {agg} in-federation over {dual}", flush=True)
        try:
            res = run_insight_refinement(dom, cfg, include_groups=dual, include_indices=train_pool)
        except Exception as e:
            print(f"[{agg}] ERROR: {e} -- leaving for --resume", flush=True)
            continue
        grs = RuleSet([i.rule for i in res.best_selected], default)
        per = {}
        for t in dual:
            te = test_idx[t]
            pred = grs.predict(Fc[te], subset)
            per[t] = {"acc": round(float((pred == y[te]).mean()), 4),
                      "f1": round(float(f1_score(y[te], pred, zero_division=0)), 4)}
        gen_acc = round(float(np.mean([per[t]["acc"] for t in dual])), 4)
        gen_f1 = round(float(np.mean([per[t]["f1"] for t in dual])), 4)
        state["results"][agg] = {
            "per_tray": per, "general_acc": gen_acc, "general_f1": gen_f1,
            "K": len(res.best_selected), "rules": [i.rule.text() for i in res.best_selected],
            "client_calls": res.client_calls, "aggregator_calls": res.aggregator_calls}
        atomic_write(out, state)
        print(f"[{agg}] " + "  ".join(f"{t}={per[t]['acc']:.2f}/{per[t]['f1']:.2f}" for t in dual) +
              f"  GENERAL={gen_acc:.3f}/{gen_f1:.3f}  K={len(res.best_selected)} "
              f"(client={res.client_calls} agg={res.aggregator_calls})", flush=True)

    # summary table — 5 LLM aggregators + FedAvg-logistic baseline row
    print("\n=== IN-FEDERATION (Arnab protocol) — 5 aggregators + FedAvg, acc/F1 ===", flush=True)
    print("  row          " + "".join(f"{t:>10s}" for t in dual) + "   GENERAL", flush=True)
    for agg in AGGS + ["fedavg_logistic"]:
        r = state["results"].get(agg)
        if not r:
            continue
        label = "FedAvg-log" if agg == "fedavg_logistic" else agg
        row = "".join(f"{r['per_tray'][t]['acc']*100:5.0f}/{r['per_tray'][t]['f1']*100:<4.0f}" for t in dual)
        print(f"  {label:11s}  {row}   {r['general_acc']*100:.0f}/{r['general_f1']*100:.0f}", flush=True)
    print("\n  ref: Arnab (B-spline logistic) GENERAL 85/83", flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
