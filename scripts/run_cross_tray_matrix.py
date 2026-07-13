"""Cross-tray RULE matrix — the rule analog of Arnab's slide-10 logistic cross-client
matrix. Train ONE local insight set per tray (the loop run as a single-client federation
on that tray's TRAIN split) and apply it to EVERY tray's held-out TEST split.

  cell[a][i][j] = accuracy of aggregator a's tray-i insight set on tray-j's test split.

Diagonal = in-distribution; off-diagonal = cross-tray transfer; sub-chance off-diagonal =
inversion. Same stratified split as run_arnab_protocol_aggregators.py (seed 0, test 0.3) so
the diagonal lines up with the in-federation table. A free deterministic tree-oracle matrix
is computed first as a reference. Live (NaviGator); per-(aggregator, source-tray) checkpoint.

Usage:  python scripts/run_cross_tray_matrix.py [--resume]
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rules import RuleSet, fit_rule_oracle

AGGS = ["cluster", "hybrid", "llm", "expel"]
TEST_FRAC = 0.3


def atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def print_matrix(name, mat, dual):
    print(f"\n-- {name}: row = source tray's insights, col = tested-on tray (acc %) --")
    print("            " + "".join(f"{j:>8s}" for j in dual))
    for i in dual:
        print(f"  {i:8s}" + "".join(f"{mat[i]['row'][j]*100:8.0f}" for j in dual))
    for i in dual:
        print(f"    {i} insights: {mat[i]['rules']}")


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
    out = os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda", "cross_tray_matrix.json")

    if not args.skip_preflight:
        if not resolve_api_key():
            sys.exit("No NaviGator key.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=args.aggregator_model,
                                              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t in sorted(cidx) if len(set(y[cidx[t]].tolist())) == 2]
    train_idx, test_idx = {}, {}
    for t in dual:
        idx = cidx[t]
        tr, te = next(StratifiedShuffleSplit(1, test_size=TEST_FRAC, random_state=args.seed).split(idx, y[idx]))
        train_idx[t], test_idx[t] = idx[tr], idx[te]
    print(f"cross-tray matrix over {dual}  (train/test per tray, seed {args.seed})\n", flush=True)

    state = {"matrices": {}}
    if args.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] {list(state['matrices'])}", flush=True)

    # --- deterministic tree-oracle reference matrix (no API) ---
    if "tree_oracle" not in state["matrices"]:
        to = {}
        for i in dual:
            rs = fit_rule_oracle(Fc[train_idx[i]], y[train_idx[i]], subset, max_depth=3)
            to[i] = {"rules": [r.text() for r in rs.rules],
                     "row": {j: round(float(rs.accuracy(Fc[test_idx[j]], y[test_idx[j]], subset)), 3) for j in dual}}
        state["matrices"]["tree_oracle"] = to
        atomic_write(out, state)
        print_matrix("tree_oracle (no-LLM reference)", to, dual)

    # --- aggregator matrices (live, one single-tray loop per source tray) ---
    for a in args.aggregators:
        state["matrices"].setdefault(a, {})
        for i in dual:
            if i in state["matrices"][a]:
                print(f"[skip] {a}/{i}", flush=True)
                continue
            cfg = RoundConfig(strategy=a, client_provider="navigator", client_model=args.client_model,
                              aggregator_provider="navigator", aggregator_model=args.aggregator_model,
                              mock=False, concurrency=args.concurrency, eval_examples_per_client=args.eval_examples,
                              max_rounds=args.rounds, seed=args.seed, fed_mode="mean")
            try:
                res = run_insight_refinement(dom, cfg, include_groups=[i], include_indices=train_idx[i])
            except Exception as e:
                print(f"[{a}/{i}] ERROR: {e} -- leaving for --resume", flush=True)
                continue
            default = 1 if (y[train_idx[i]] == 1).mean() >= 0.5 else 0
            L = RuleSet([k.rule for k in res.best_selected], default)
            row = {j: round(float(L.accuracy(Fc[test_idx[j]], y[test_idx[j]], subset)), 3) for j in dual}
            state["matrices"][a][i] = {"rules": [k.rule.text() for k in res.best_selected],
                                       "row": row, "agg_calls": res.aggregator_calls}
            atomic_write(out, state)
            print(f"[{a}/{i}] row=" + " ".join(f"{j}:{row[j]:.2f}" for j in dual) +
                  f"  rules={[k.rule.text() for k in res.best_selected]} (agg={res.aggregator_calls})", flush=True)

    print("\n" + "=" * 70)
    for name in ["tree_oracle"] + [a for a in AGGS if a in state["matrices"] and state["matrices"][a]]:
        if all(i in state["matrices"][name] for i in dual):
            print_matrix(name, state["matrices"][name], dual)
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
