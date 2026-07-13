"""LIVE cold-transfer experiment for ONE aggregator (Ollama-8B + gpt-oss-120b via
NaviGator). Run four times — one per aggregator — for four separate experiments.

For each held-out tray: derive the global insight set from the OTHER trays (live),
apply it COLD to the held-out tray, and record vs tree/logistic baselines. Atomic
per-fold checkpointing → a 429 storm or interruption never loses completed folds
(re-run with --resume). All API traffic runs at --concurrency (default 8, the
rate-limit-safe setting from the prior project) with the client's built-in
exponential backoff on 429/5xx.

Usage (run when ready; spends API):
  python scripts/run_live_experiment.py --aggregator expel
  python scripts/run_live_experiment.py --aggregator hybrid --resume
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

from tomato_fl.black_box_llm import (DEFAULT_NAVIGATOR_BASE_URL, BlackBoxLLM,
                                     resolve_api_key)
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix, apply_regime_conditional
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rules import RuleSet, fit_rule_oracle


def _atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def preflight(client_model, aggregator_model):
    import requests
    key = resolve_api_key()
    if not key:
        sys.exit("No NaviGator key found (~/.navigator_key or NAVIGATOR_API_KEY).")
    print(f"[preflight] key ends ...{key[-4:]}")
    try:
        r = requests.get(f"{DEFAULT_NAVIGATOR_BASE_URL}/models",
                         headers={"Authorization": f"Bearer {key}"}, timeout=30)
        ids = sorted(m.get("id", "?") for m in r.json().get("data", [])) if r.ok else []
        for m in (client_model, aggregator_model):
            print(f"[preflight] {m}: {'OK' if m in ids else 'NOT LISTED (will try anyway)'}")
    except Exception as e:
        print(f"[preflight] /models check failed ({e}); proceeding to a test call")
    # reasoning models (gpt-oss) need generous headroom for reasoning_content before
    # the final answer — too small a budget returns empty content
    out = BlackBoxLLM(provider="navigator", model=aggregator_model, max_tokens=256).complete(
        "Reply with exactly: ok")
    print(f"[preflight] {aggregator_model} test reply: {out!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregator", required=True,
                    choices=["cluster", "hybrid", "llm", "expel", "reasoningbank", "expelbank"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--budget", type=int, default=None, help="aggregator-call cap")
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fed-mode", default="mean", choices=["mean", "min", "worst2"],
                    help="federated scalar aggregation for grounding/selection")
    ap.add_argument("--regime-conditional", action="store_true",
                    help="route insights by data regime (nearest match) + cross-tray anchors")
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
    suffix = (("_regime" if args.regime_conditional else "")
              + ("_cot" if args.cot else "") + ("_fewshot" if args.fewshot else "")
              + ("_aggcot" if args.agg_cot else "") + ("_aggfewshot" if args.agg_fewshot else ""))
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   "00_eda", f"live_{args.aggregator}{suffix}.json")

    if not args.skip_preflight:
        preflight(args.client_model, args.aggregator_model)

    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    X, _, _, _ = dom.load()
    client_indices = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t, idx in client_indices.items() if len(set(y[idx].tolist())) == 2]
    all_groups = sorted(set(groups.tolist()))

    state = {"aggregator": args.aggregator, "config": vars(args), "folds": {}}
    if args.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] loaded {len(state['folds'])} completed folds from {out}")

    for held in dual:
        if held in state["folds"]:
            print(f"[skip] {held} already done")
            continue
        train_groups = [g for g in all_groups if g != held]
        tr = np.concatenate([client_indices[g] for g in train_groups])
        te = client_indices[held]
        default = 1 if (y[tr] == 1).mean() >= 0.5 else 0
        cfg = RoundConfig(
            strategy=args.aggregator, client_provider="navigator", client_model=args.client_model,
            aggregator_provider="navigator", aggregator_model=args.aggregator_model, mock=False,
            concurrency=args.concurrency, eval_examples_per_client=args.eval_examples,
            max_rounds=args.rounds, query_budget=args.budget, seed=args.seed, fed_mode=args.fed_mode,
            regime_conditional=args.regime_conditional,
            fewshot=args.fewshot, fewshot_k=args.fewshot_k, cot=args.cot, cot_k=args.cot_k,
            agg_cot=args.agg_cot, agg_fewshot=args.agg_fewshot, agg_fewshot_k=args.agg_fewshot_k)
        tag = f"{args.aggregator}{'+regime' if args.regime_conditional else ''}"
        print(f"\n[fold] held-out={held}  train={train_groups}  (strategy={tag})")
        try:
            res = run_insight_refinement(dom, cfg, include_groups=train_groups)
        except Exception as e:
            print(f"[fold {held}] ERROR: {e} — leaving for --resume")
            continue
        tree = fit_rule_oracle(Fc[tr], y[tr], subset, max_depth=3)
        log = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr])
        rec = {"baseline_tree": round(float(tree.accuracy(Fc[te], y[te], subset)), 4),
               "baseline_logistic": round(float(accuracy_score(y[te], log.predict(X[te]))), 4),
               "client_calls": res.client_calls, "aggregator_calls": res.aggregator_calls,
               "history": res.history}
        if args.regime_conditional:
            grs, tel = apply_regime_conditional(res, Fc[te], return_telemetry=True)
            cold = float(grs.accuracy(Fc[te], y[te], subset))
            rec.update({
                "cold_acc": round(cold, 4), "regime_match": tel,
                "n_regimes": len(res.branches), "consistent_features": res.consistent,
                "anchors": [r.text() for r in res.anchors.rules],
                "assignment": res.assignment,
                "branches": {r: [i.rule.text() for i in b] for r, b in res.branches.items()},
            })
            extra = (f"  matched={tel['regime']} dist={tel['distance']} "
                     f"n_branch={tel['n_branch']} n_anchors={tel['n_anchors']}")
        else:
            grs = RuleSet([i.rule for i in res.best_selected], default)
            cold = float(grs.accuracy(Fc[te], y[te], subset))
            rec.update({
                "cold_acc": round(cold, 4), "K": len(res.best_selected),
                "insights": [{"rule": i.rule.text(), "why": i.text, "count": i.count,
                              "grounded_acc": round(i.grounded_acc, 3)} for i in res.best_selected],
            })
            extra = f"  K={len(res.best_selected)}"
        state["folds"][held] = rec
        _atomic_write(out, state)
        print(f"[fold {held}] cold={cold:.3f}  tree={rec['baseline_tree']:.3f}  "
              f"logistic={rec['baseline_logistic']:.3f}{extra}  "
              f"client_calls={res.client_calls} agg_calls={res.aggregator_calls}")

    # summary
    folds = state["folds"]
    if folds:
        m = lambda k: round(float(np.mean([folds[t][k] for t in folds])), 4)
        print(f"\n=== {args.aggregator} cold-transfer summary ===")
        print(f"  MEAN cold={m('cold_acc')}  tree={m('baseline_tree')}  logistic={m('baseline_logistic')}")
        print(f"  total client_calls={sum(folds[t]['client_calls'] for t in folds)}  "
              f"total aggregator_calls={sum(folds[t]['aggregator_calls'] for t in folds)}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
