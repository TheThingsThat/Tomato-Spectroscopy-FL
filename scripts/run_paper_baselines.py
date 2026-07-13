"""Dense CEILING baselines (R22): torch NN + FedProx/FedOpt, matching Zhou et al. 2025 (~0.93 NN+FedProx).

Our only prior realizable ceiling is a one-shot FedAvg-LOGISTIC at 0.836 in-fed. This sweeps the paper's
best methods on our data with a genuine iterative weight-based FL trainer (tomato_fl.federated_nn):

  model{logistic,mlp} x strategy{fedavg,fedprox,fedopt,fedadam} x rep{raw, bspline10}
    x partition{tray,random} x protocol{infed,cold_loto} x seeds  = up to 192 cells.

API-FREE (all local CPU torch). Mirrors scripts/run_random_partition.py: split_for_seed, the tray-vs-random
partition factory, atomic checkpoint + --resume, and the TIME-WEIGHTED progress block. Answers: (a) does
NN+FedProx on B-spline(10) reproduce the paper's ~0.93 (random in-fed)?  (b) does an NN's capacity handle
the concept-inverted Tray1 better than logistic (tray partition)?  (c) FedProx/FedOpt vs FedAvg here?

Usage:  python scripts/run_paper_baselines.py --seeds 3
Repro-first subset:  ... --models mlp --strategies fedprox fedopt --reps bspline10 --partitions random --protocols infed --seeds 3
Output: 00_eda/paper_baselines.json
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np
from sklearn.metrics import f1_score

from tomato_fl import bspline_features
from tomato_fl.domain import RandomPartitionDomain, TomatoSpectraDomain
from tomato_fl.evaluation import confusion_metrics
from tomato_fl.federated_nn import FedConfig, federated_train
from scripts.run_arnab_multiseed import split_for_seed   # per-client StratifiedShuffleSplit test_size=0.3

MODELS = ["logistic", "mlp"]
STRATEGIES = ["fedavg", "fedprox", "fedopt", "fedadam"]
REPS = ["raw", "bspline10"]
PARTITIONS = ["tray", "random"]
PROTOCOLS = ["infed", "cold_loto"]
PRIOR_S = {"logistic_infed": 4.0, "mlp_infed": 10.0, "logistic_cold": 16.0, "mlp_cold": 40.0}


def atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def compute_progress(done_cells, plan):
    by_type = {}
    for c in done_cells.values():
        by_type.setdefault(c.get("_type", "mlp_infed"), []).append(c.get("_dur_s", 0.0))
    mean = {t: (sum(v) / len(v)) for t, v in by_type.items() if v}

    def w(t):
        return mean.get(t, PRIOR_S.get(t, 10.0))
    elapsed = float(sum(c.get("_dur_s", 0.0) for c in done_cells.values()))
    remaining = float(sum(w(t) for key, t in plan if key not in done_cells))
    est_total = elapsed + remaining
    return {"cells_done": len(done_cells), "cells_total": len(plan),
            "pct_time": round(100.0 * elapsed / est_total, 1) if est_total > 0 else 0.0,
            "elapsed_s": round(elapsed), "est_remaining_s": round(remaining), "est_total_s": round(est_total)}


def _cfg(model, strategy, seed):
    return FedConfig(strategy=strategy, model=model, rounds=(40 if model == "mlp" else 60),
                     local_epochs=4, mu=0.01, seed=seed)


def _per(pred, yt, clients_key):
    return {"acc": round(float((pred == yt).mean()), 4),
            "f1": round(float(f1_score(yt, pred, zero_division=0)), 4)}


def _pooled_conf(preds, clients):
    """TP/FP/TN/FN over all test leaves (+ per_tray), from the SAME NN predictions scored above.
    positive = diseased (1); FN = missed disease. `preds` = {client: (pred, y_true)}."""
    allp = np.concatenate([preds[c][0] for c in clients])
    ally = np.concatenate([preds[c][1] for c in clients])
    pooled = confusion_metrics(allp, ally)
    pooled["per_tray"] = {c: confusion_metrics(preds[c][0], preds[c][1]) for c in clients}
    return pooled


def infed_cell(M, y, cidx, clients, model, strategy, seed):
    train_idx, test_idx = split_for_seed(cidx, y, clients, seed)
    fm = federated_train(M, y, train_idx, clients, _cfg(model, strategy, seed))
    per, preds = {}, {}
    for c in clients:
        te = test_idx[c]
        pred = fm.predict(M[te])
        preds[c] = (pred, y[te])
        per[c] = _per(pred, y[te], c)
    return {"per_client": per,
            "general_acc": round(float(np.mean([per[c]["acc"] for c in clients])), 4),
            "general_f1": round(float(np.mean([per[c]["f1"] for c in clients])), 4),
            "confusion": _pooled_conf(preds, clients)}


def cold_cell(M, y, cidx, clients, model, strategy, seed):
    per, preds = {}, {}
    for held in clients:
        train = [c for c in clients if c != held]
        train_idx = {c: cidx[c] for c in train}
        fm = federated_train(M, y, train_idx, train, _cfg(model, strategy, seed))
        te = cidx[held]
        pred = fm.predict(M[te])
        preds[held] = (pred, y[te])
        per[held] = _per(pred, y[te], held)
    return {"per_client": per,
            "general_acc": round(float(np.mean([per[c]["acc"] for c in clients])), 4),
            "general_f1": round(float(np.mean([per[c]["f1"] for c in clients])), 4),
            "confusion": _pooled_conf(preds, clients)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    ap.add_argument("--reps", nargs="+", default=REPS, choices=REPS)
    ap.add_argument("--partitions", nargs="+", default=PARTITIONS, choices=PARTITIONS)
    ap.add_argument("--protocols", nargs="+", default=PROTOCOLS, choices=PROTOCOLS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda", "paper_baselines.json")

    tray_dom = TomatoSpectraDomain()
    X, y, tray_groups, meta = tray_dom.load()
    C_bspline, _ = bspline_features.compute_bspline_matrix(X, meta["wavelengths"], n_basis=10,
                                                          spectrum_norm="mean")
    reps = {"raw": X, "bspline10": C_bspline}

    # cell plan (fast logistic cells first, then mlp) for a monotone progress feel.
    # Structured entries so we never re-parse the key (cold_loto contains an underscore!).
    plan = []
    for model in sorted(args.models, key=lambda m: 0 if m == "logistic" else 1):
        for proto in args.protocols:
            for seed in range(args.seeds):
                for part in args.partitions:
                    for strat in args.strategies:
                        for rep in args.reps:
                            plan.append({
                                "key": f"{proto}_{part}_{model}_{strat}_{rep}_s{seed}",
                                "type": f"{model}_{'cold' if proto == 'cold_loto' else 'infed'}",
                                "proto": proto, "part": part, "model": model,
                                "strat": strat, "rep": rep, "seed": seed})
    plan_pairs = [(p["key"], p["type"]) for p in plan]

    state = {"cells": {}, "config": vars(args), "progress": {}}
    if args.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] {len(state['cells'])} cells", flush=True)

    def save(key, cell, ctype, dur):
        cell["_type"], cell["_dur_s"] = ctype, round(dur, 2)
        state["cells"][key] = cell
        state["progress"] = compute_progress(state["cells"], plan_pairs)
        atomic_write(out, state)
        p = state["progress"]
        print(f"[{key}] general={cell['general_acc']}  cells {p['cells_done']}/{p['cells_total']}  "
              f"time {p['pct_time']}% (~{p['est_remaining_s']}s left)", flush=True)

    def partition(part, seed):
        if part == "tray":
            groups = tray_groups
        else:
            groups = RandomPartitionDomain(n_clients=args.n_clients, seed=seed).load()[2]
        cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
        clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
        return cidx, clients

    for p in plan:
        key = p["key"]
        if key in state["cells"]:
            continue
        cidx, clients = partition(p["part"], p["seed"])
        M = reps[p["rep"]]
        t0 = time.time()
        fn = infed_cell if p["proto"] == "infed" else cold_cell
        cell = fn(M, y, cidx, clients, p["model"], p["strat"], p["seed"])
        cell.update({"protocol": p["proto"], "partition": p["part"], "model": p["model"],
                     "strategy": p["strat"], "rep": p["rep"], "seed": p["seed"]})
        save(key, cell, p["type"], time.time() - t0)

    _summaries(state, args)
    print("\nwrote", out, flush=True)


def _summaries(state, args):
    cells = state["cells"]

    def ms(proto, part, model, strat, rep):
        a = [c["general_acc"] for k, c in cells.items()
             if k.startswith(f"{proto}_{part}_{model}_{strat}_{rep}_s") and "general_acc" in c]
        return (np.mean(a), np.std(a), len(a)) if a else None

    print("\n=== CEILING BASELINES: general_acc mean+/-SD ===", flush=True)
    for proto in args.protocols:
        print(f"\n-- {proto} --  (tray -> random delta) | anchors: one-shot logistic raw 0.836 / bspline ~0.897; paper NN ~0.93", flush=True)
        for model in args.models:
            for rep in args.reps:
                for strat in args.strategies:
                    t = ms(proto, "tray", model, strat, rep) if "tray" in args.partitions else None
                    r = ms(proto, "random", model, strat, rep) if "random" in args.partitions else None
                    tag = f"{model}/{strat}/{rep}"
                    if t and r:
                        print(f"  {tag:28s} tray {t[0]:.3f}+/-{t[1]:.3f} -> random {r[0]:.3f}+/-{r[1]:.3f}  (d {r[0]-t[0]:+.3f})", flush=True)
                    elif t:
                        print(f"  {tag:28s} tray {t[0]:.3f}+/-{t[1]:.3f}", flush=True)
                    elif r:
                        print(f"  {tag:28s} random {r[0]:.3f}+/-{r[1]:.3f}", flush=True)


if __name__ == "__main__":
    main()
