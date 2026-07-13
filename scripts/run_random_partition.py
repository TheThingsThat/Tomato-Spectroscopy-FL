"""Random-partition control (R21): does the tray STRUCTURE, not the data, cause our gap?

Matched design — every method is run under BOTH partitions, identical protocol/seeds:
  * TRAY   partition: the real 4 dual-class trays (Tray1 is concept-inverted).
  * RANDOM partition: 4 class-stratified random clients (Zhou et al. homogeneous split);
    Tray1's inverted samples are spread across all clients, so no client is coherently inverted.

Protocol = the Arnab in-federation one (scripts/run_arnab_multiseed): per client, StratifiedShuffleSplit
test_size=0.3; the aggregator derives a global ruleset from the pooled train splits; scored per client's
test split; general_acc = mean per-client acc. FedAvg-logistic reference on raw AND B-spline(10).

Methods (top-3 in-fed LLM + FedAvg ref): llm.CoT (reasoning-first client CoT, 512 tok), expelbank (flat),
reasoningbank (flat). The tray arm reproduces the logged 0.799/0.785/0.784; the tray->random delta
isolates the non-IID-structure component of each method's gap (residual up to FedAvg = rule expressiveness).

Writes a `progress` block (cells done + TIME-weighted % using measured per-type cell durations) so the
monitor shows honest progress even though FedAvg cells are ~instant and CoT cells are the slow ones.

Usage:  python scripts/run_random_partition.py --seeds 3 [--fedavg-only] [--resume]
Output: 00_eda/random_partition_control.json
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
from sklearn.metrics import f1_score

from tomato_fl import bspline_features, features
from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
from tomato_fl.domain import RandomPartitionDomain, TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rules import RuleSet
from scripts.run_arnab_multiseed import fedavg_logistic_infed, split_for_seed  # canonical in-fed helpers

# top-3 in-fed LLM methods, each with its exact config; `type` drives the time-weighting
METHODS = {
    "llm_cot": {"strategy": "llm", "cot": True, "cot_k": 4, "client_max_tokens": 512, "type": "llm_cot"},
    "expelbank": {"strategy": "expelbank", "type": "llm_flat"},
    "reasoningbank": {"strategy": "reasoningbank", "type": "llm_flat"},
}
FED = {"fedavg_raw": "fedavg", "fedavg_bspline": "fedavg"}
PRIOR_S = {"fedavg": 0.5, "llm_flat": 90.0, "llm_cot": 180.0}   # per-cell time priors (s)


def atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def plan_cells(seeds):
    """The full ordered (key, type) plan: FedAvg cells first (free), then LLM cells."""
    cells = []
    for seed in range(seeds):
        for part in ("tray", "random"):
            for name, t in FED.items():
                cells.append((f"{part}_{name}_s{seed}", t))
    for seed in range(seeds):
        for part in ("tray", "random"):
            for name, cfg in METHODS.items():
                cells.append((f"{part}_{name}_s{seed}", cfg["type"]))
    return cells


def compute_progress(done_cells, plan):
    """TIME-weighted progress: pct = elapsed_compute / (elapsed + estimated_remaining),
    where remaining uses the MEASURED mean duration per cell-type (prior until one completes).
    Differs from cell-count % because ~instant FedAvg cells and slow CoT cells are weighted."""
    by_type = {}
    for c in done_cells.values():
        by_type.setdefault(c.get("_type", "llm_flat"), []).append(c.get("_dur_s", 0.0))
    mean = {t: (sum(v) / len(v)) for t, v in by_type.items() if v}

    def w(t):
        return mean.get(t, PRIOR_S.get(t, 60.0))
    elapsed = float(sum(c.get("_dur_s", 0.0) for c in done_cells.values()))
    remaining = float(sum(w(t) for key, t in plan if key not in done_cells))
    est_total = elapsed + remaining
    return {
        "cells_done": len(done_cells), "cells_total": len(plan),
        "pct_time": round(100.0 * elapsed / est_total, 1) if est_total > 0 else 0.0,
        "elapsed_s": round(elapsed), "est_remaining_s": round(remaining),
        "est_total_s": round(est_total),
    }


def eval_ruleset(grs, subset, Fc, y, test_idx, clients):
    per = {}
    for t in clients:
        te = test_idx[t]
        pred = grs.predict(Fc[te], subset)
        per[t] = {"acc": round(float((pred == y[te]).mean()), 4),
                  "f1": round(float(f1_score(y[te], pred, zero_division=0)), 4)}
    return per, round(float(np.mean([per[t]["acc"] for t in clients])), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--fedavg-only", action="store_true", help="compute the free FedAvg cells only (no API)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda",
                                   "random_partition_control.json")

    if not args.fedavg_only and not args.skip_preflight:
        if not resolve_api_key():
            sys.exit("No NaviGator key.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=args.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    # shared features (partition changes only the client grouping, never the features)
    tray_dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, tray_groups, ci = _core_matrix(tray_dom)
    X = tray_dom.load()[0]
    C_bspline, _ = bspline_features.compute_bspline_matrix(X, tray_dom.ds.wavelengths, n_basis=10,
                                                          spectrum_norm="mean")
    plan = plan_cells(args.seeds)

    state = {"cells": {}, "config": vars(args), "progress": {}}
    if args.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] {len(state['cells'])} cells", flush=True)

    def save(key, cell, ctype, dur):
        cell["_type"], cell["_dur_s"] = ctype, round(dur, 2)
        state["cells"][key] = cell
        state["progress"] = compute_progress(state["cells"], plan)
        atomic_write(out, state)
        p = state["progress"]
        print(f"[{key}] general={cell.get('general_acc')}  "
              f"cells {p['cells_done']}/{p['cells_total']}  time {p['pct_time']}% "
              f"(~{p['est_remaining_s']}s left)", flush=True)

    def partition(part, seed):
        if part == "tray":
            dom = tray_dom
            cidx = {g: np.where(tray_groups == g)[0] for g in sorted(set(tray_groups.tolist()))}
        else:
            dom = RandomPartitionDomain(n_clients=args.n_clients, seed=seed)
            g = dom.load()[2]
            cidx = {c: np.where(g == c)[0] for c in sorted(set(g.tolist()))}
        clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
        return dom, cidx, clients

    for seed in range(args.seeds):
        for part in ("tray", "random"):
            dom, cidx, clients = partition(part, seed)
            train_idx, test_idx = split_for_seed(cidx, y, clients, seed)
            train_pool = np.concatenate([train_idx[t] for t in clients])
            default = 1 if (y[train_pool] == 1).mean() >= 0.5 else 0

            # ---- FedAvg-logistic reference (free), raw + B-spline(10) ----
            for name, M in (("fedavg_raw", X), ("fedavg_bspline", C_bspline)):
                key = f"{part}_{name}_s{seed}"
                if key in state["cells"]:
                    continue
                t0 = time.time()
                rep = fedavg_logistic_infed(M, y, train_idx, test_idx, clients)
                save(key, {"partition": part, "method": name, "seed": seed, **rep}, "fedavg", time.time() - t0)

            if args.fedavg_only:
                continue
            # ---- the 3 live LLM methods ----
            for name, mcfg in METHODS.items():
                key = f"{part}_{name}_s{seed}"
                if key in state["cells"]:
                    print(f"[skip] {key}", flush=True)
                    continue
                cfg = RoundConfig(strategy=mcfg["strategy"], client_provider="navigator",
                                  client_model=args.client_model, aggregator_provider="navigator",
                                  aggregator_model=args.aggregator_model, mock=False,
                                  concurrency=args.concurrency, eval_examples_per_client=args.eval_examples,
                                  max_rounds=args.rounds, seed=seed, fed_mode="mean",
                                  client_max_tokens=mcfg.get("client_max_tokens", 128),
                                  cot=mcfg.get("cot", False), cot_k=mcfg.get("cot_k", 4))
                t0 = time.time()
                try:
                    res = run_insight_refinement(dom, cfg, include_groups=clients, include_indices=train_pool)
                except Exception as e:
                    print(f"[{key}] ERROR: {type(e).__name__}: {e} -- leaving for --resume", flush=True)
                    continue
                grs = RuleSet([i.rule for i in res.best_selected], default)
                per, general = eval_ruleset(grs, subset, Fc, y, test_idx, clients)
                save(key, {"partition": part, "method": name, "seed": seed, "per_client": per,
                           "general_acc": general,
                           "general_f1": round(float(np.mean([per[t]["f1"] for t in clients])), 4),
                           "rules": [i.rule.text() for i in res.best_selected],
                           "aggregator_calls": res.aggregator_calls}, mcfg["type"], time.time() - t0)

    # ---- summary: tray vs random, per method ----
    print("\n=== RANDOM-PARTITION CONTROL: general_acc mean+/-SD (tray vs random) ===", flush=True)
    for name in list(FED) + list(METHODS):
        row = {}
        for part in ("tray", "random"):
            accs = [c["general_acc"] for k, c in state["cells"].items()
                    if k.startswith(f"{part}_{name}_s") and "general_acc" in c]
            if accs:
                row[part] = (float(np.mean(accs)), float(np.std(accs)), len(accs))
        if "tray" in row and "random" in row:
            tt, rr = row["tray"], row["random"]
            print(f"  {name:16s} tray {tt[0]:.3f}+/-{tt[1]:.3f}  ->  random {rr[0]:.3f}+/-{rr[1]:.3f}"
                  f"  (delta {rr[0]-tt[0]:+.3f})  n={tt[2]}", flush=True)
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
