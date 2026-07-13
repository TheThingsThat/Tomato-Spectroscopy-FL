"""UNIFIED BENCHMARK (R24) — every method under ONE fixed protocol, all conformal-wrapped.

The 2x2 grid of {partition} x {structure} == the four testing methods:
  infed          = tray   x train-on-all   (our Arnab in-federation)
  cold_loto      = tray   x hold-one-out   (our cold leave-one-tray-out)
  insample       = random x train-on-all   (Zhou et al. in-sample)
  generalization = random x hold-one-out   (Zhou et al. held-out-client generalization)

FAIRNESS CORE — identical for every method: 80/20 train/test; a conformal calibration fold carved from
the 80% train (inner 80/20 -> fit 64% / cal 16%); hold-out = whole held client is test, others split
80% fit / 20% cal; 3 shared seeds; random = 4 class-stratified clients (RandomPartitionDomain).

Methods (each at its canonical representation): NN+FedProx & iterative FedAvg-logistic (dense, B-spline10);
reasoningbank / client-CoT / expelbank (LLM rules, core indices); PSH hybrid (coefficient-routing, core);
one-shot FedAvg-logistic & pooled-central (cheap refs). Each -> predictions/scores -> conformal.

Usage:  python scripts/run_unified_benchmark.py --seeds 3            (full grid, live LLM)
        python scripts/run_unified_benchmark.py --seeds 1 --no-llm   (free dense-only smoke)
Output: 00_eda/unified_benchmark.json
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tomato_fl import bspline_features
from tomato_fl.conformal import (conformal_report, prob_nonconformity_matrix, rule_nonconformity_matrix)
from tomato_fl.domain import RandomPartitionDomain, TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix
from tomato_fl.federated_nn import FedConfig, federated_standardizer, federated_train
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rules import RuleSet
from scripts.run_hybrid import build_hybrid

PROTOCOLS = {                                    # name -> (partition, structure)
    "infed": ("tray", "train_all"),
    "cold_loto": ("tray", "hold_out"),
    "insample": ("random", "train_all"),
    "generalization": ("random", "hold_out"),
}
DENSE = ["nn_fedprox", "logistic_fedavg"]
LLM = ["reasoningbank", "cot_llm", "expelbank"]
HYBRID = ["psh"]
REFS = ["oneshot_logistic", "pooled_central"]
PRIOR_S = {"dense": 6.0, "hybrid": 8.0, "ref": 1.0, "llm": 120.0}


def atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _sss(idx, y, test_size, rs):
    a, b = next(StratifiedShuffleSplit(1, test_size=test_size, random_state=rs).split(idx, y[idx]))
    return idx[a], idx[b]


def compute_progress(done, plan):
    by = {}
    for c in done.values():
        by.setdefault(c.get("_type", "dense"), []).append(c.get("_dur_s", 0.0))
    mean = {t: sum(v) / len(v) for t, v in by.items() if v}
    w = lambda t: mean.get(t, PRIOR_S.get(t, 10.0))
    elapsed = float(sum(c.get("_dur_s", 0.0) for c in done.values()))
    remaining = float(sum(w(t) for k, t in plan if k not in done))
    tot = elapsed + remaining
    return {"cells_done": len(done), "cells_total": len(plan),
            "pct_time": round(100 * elapsed / tot, 1) if tot > 0 else 0.0,
            "elapsed_s": round(elapsed), "est_remaining_s": round(remaining)}


def make_views(cidx, clients, y, structure, seed):
    """One 'view' per fit/test config: train_all -> a single view; hold_out -> one per held client.
    Each view = {fit:{c:idx}, cal:{c:idx}, test:{c:idx}, clients:[...], held:name|None}."""
    if structure == "train_all":
        fit, cal, test = {}, {}, {}
        for c in clients:
            tr, te = _sss(cidx[c], y, 0.2, seed)                    # 80/20 train/test
            f, ca = _sss(tr, y, 0.2, seed + 1)                      # inner 80/20 -> fit 64% / cal 16%
            fit[c], cal[c], test[c] = f, ca, te
        return [{"fit": fit, "cal": cal, "test": test, "clients": clients, "held": None}]
    views = []
    for held in clients:
        others = [c for c in clients if c != held]
        fit, cal = {}, {}
        for c in others:
            f, ca = _sss(cidx[c], y, 0.2, seed)                     # 80 fit / 20 cal
            fit[c], cal[c] = f, ca
        views.append({"fit": fit, "cal": cal, "test": {held: cidx[held]}, "clients": others, "held": held})
    return views


def _metrics(pred_test, y, test_map):
    """Per-client acc/F1 + general (mean over the test map)."""
    per = {}
    for c, te in test_map.items():
        p = pred_test[c]
        per[c] = {"acc": round(float((p == y[te]).mean()), 4),
                  "f1": round(float(f1_score(y[te], p, zero_division=0)), 4)}
    return per, round(float(np.mean([per[c]["acc"] for c in per])), 4)


def _conformal_prob(proba_fn, M, y, cal_pool, te_pool):
    cal_N = prob_nonconformity_matrix(proba_fn(M[cal_pool]))
    te_N = prob_nonconformity_matrix(proba_fn(M[te_pool]))
    rep = conformal_report(cal_N, y[cal_pool], te_N, y[te_pool], alpha=0.1, mondrian=True,
                           scorer_name="prob", hard_pred=proba_fn(M[te_pool]).argmax(1))
    return {k: rep.get(k) for k in ("coverage", "abstain_rate", "selective_acc")}


def eval_dense(method, M, y, view, seed):
    clients = view["clients"]
    fit_pool = np.concatenate([view["fit"][c] for c in clients])
    cal_pool = np.concatenate([view["cal"][c] for c in clients])
    if method == "nn_fedprox":
        fm = federated_train(M, y, view["fit"], clients, FedConfig(strategy="fedprox", model="mlp", seed=seed))
        proba = fm.predict_proba
    elif method == "logistic_fedavg":
        fm = federated_train(M, y, view["fit"], clients, FedConfig(strategy="fedavg", model="logistic", seed=seed))
        proba = fm.predict_proba
    elif method == "oneshot_logistic":
        gm, gs = federated_standardizer(M, view["fit"], clients)
        cf, it, w = [], [], []
        for c in clients:
            lr = LogisticRegression(max_iter=5000).fit((M[view["fit"][c]] - gm) / gs, y[view["fit"][c]])
            cf.append(lr.coef_[0]); it.append(lr.intercept_[0]); w.append(len(view["fit"][c]))
        gc = np.average(cf, 0, weights=w); gi = float(np.average(it, weights=w))
        def proba(X):
            p = 1 / (1 + np.exp(-(((X - gm) / gs) @ gc + gi))); return np.stack([1 - p, p], 1)
    else:  # pooled_central (illegal ceiling)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(M[fit_pool], y[fit_pool])
        proba = pipe.predict_proba
    pred = {c: proba(M[view["test"][c]]).argmax(1) for c in view["test"]}
    per, general = _metrics(pred, y, view["test"])
    te_pool = np.concatenate([view["test"][c] for c in view["test"]])
    return {"per": per, "general": general, "conformal": _conformal_prob(proba, M, y, cal_pool, te_pool)}


def eval_llm(method, dom, Fc, subset, y, view, seed, args):
    clients = view["clients"]
    fit_pool = np.concatenate([view["fit"][c] for c in clients])
    default = 1 if (y[fit_pool] == 1).mean() >= 0.5 else 0
    cfg = RoundConfig(strategy=("llm" if method == "cot_llm" else method), client_provider="navigator",
                      client_model=args.client_model, aggregator_provider="navigator",
                      aggregator_model=args.aggregator_model, mock=args.mock, concurrency=args.concurrency,
                      eval_examples_per_client=args.eval_examples, max_rounds=args.rounds, seed=seed,
                      fed_mode="mean", cot=(method == "cot_llm"), cot_k=4,
                      client_max_tokens=(512 if method == "cot_llm" else 128))
    res = run_insight_refinement(dom, cfg, include_groups=clients, include_indices=fit_pool)
    grs = RuleSet([i.rule for i in res.best_selected], default)
    pred = {c: grs.predict(Fc[view["test"][c]], subset) for c in view["test"]}
    per, general = _metrics(pred, y, view["test"])
    # conformal (rule base): calibrate on per-client cal folds
    cal_S = np.concatenate([grs.predict_scores_batch(Fc[view["cal"][c]], subset) for c in clients])
    cal_y = np.concatenate([y[view["cal"][c]] for c in clients])
    te_pool = np.concatenate([view["test"][c] for c in view["test"]])
    te_S = grs.predict_scores_batch(Fc[te_pool], subset)
    rep = conformal_report(rule_nonconformity_matrix(cal_S), cal_y, rule_nonconformity_matrix(te_S),
                           y[te_pool], alpha=0.1, mondrian=True, scorer_name="rule",
                           hard_pred=grs.predict(Fc[te_pool], subset))
    return {"per": per, "general": general, "rules": [i.rule.text() for i in res.best_selected],
            "conformal": {k: rep.get(k) for k in ("coverage", "abstain_rate", "selective_acc")}}


def eval_hybrid(Fc, subset, y, view, seed, k_label):
    ens, meta = build_hybrid(Fc, y, view["fit"], view["clients"], subset, llm=None)
    cal_pool = np.concatenate([view["cal"][c] for c in view["clients"]])
    if view["held"] is None:                                        # train_all -> in-fed routing
        pred = {c: ens.predict_proba_infed(Fc[view["test"][c]], [c] * len(view["test"][c])).argmax(1)
                for c in view["test"]}
        per, general = _metrics(pred, y, view["test"])
        te_pool = np.concatenate([view["test"][c] for c in view["test"]])
        te_cl = sum([[c] * len(view["test"][c]) for c in view["test"]], [])
        cal_cl = sum([[c] * len(view["cal"][c]) for c in view["clients"]], [])
        cal_N = prob_nonconformity_matrix(ens.predict_proba_infed(Fc[cal_pool], cal_cl))
        te_N = prob_nonconformity_matrix(ens.predict_proba_infed(Fc[te_pool], te_cl))
        rep = conformal_report(cal_N, y[cal_pool], te_N, y[te_pool], alpha=0.1, mondrian=True,
                               scorer_name="prob", hard_pred=ens.predict_proba_infed(Fc[te_pool], te_cl).argmax(1))
        return {"per": per, "general": general, "flagged": meta["detector"]["flagged"],
                "conformal": {k: rep.get(k) for k in ("coverage", "abstain_rate", "selective_acc")}}
    # hold_out -> cold-safe rules + few-label
    held = view["held"]; te = view["test"][held]
    safe = ens.predict_proba_cold_safe(Fc[te]).argmax(1)
    rng = np.random.default_rng(seed + 7)
    pos, neg = te[y[te] == 1], te[y[te] == 0]; rng.shuffle(pos); rng.shuffle(neg)
    lab = np.concatenate([pos[:k_label // 2], neg[:k_label - k_label // 2]])
    rest = np.array([i for i in te if i not in set(lab.tolist())])
    fewp, _tel = ens.route_cold_fewlabel(Fc[lab], y[lab], Fc[rest]) if len(rest) else (np.zeros((0, 2)), {})
    cal_N = prob_nonconformity_matrix(ens.predict_proba_cold_safe(Fc[cal_pool]))
    te_N = prob_nonconformity_matrix(ens.predict_proba_cold_safe(Fc[te]))
    rep = conformal_report(cal_N, y[cal_pool], te_N, y[te], alpha=0.1, mondrian=True, scorer_name="prob",
                           hard_pred=safe)
    return {"per": {held: {"acc": round(float((safe == y[te]).mean()), 4)}},
            "general": round(float((safe == y[te]).mean()), 4),
            "fewlabel_acc": round(float((fewp.argmax(1) == y[rest]).mean()), 4) if len(rest) else None,
            "flagged": meta["detector"]["flagged"],
            "conformal": {k: rep.get(k) for k in ("coverage", "abstain_rate", "selective_acc")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--k-label", type=int, default=10)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda", "unified_benchmark.json")
    methods = DENSE + REFS + HYBRID + ([] if args.no_llm else LLM)

    if not args.no_llm and not args.mock and not args.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=args.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    tray_dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, tray_groups, ci = _core_matrix(tray_dom)
    X = tray_dom.load()[0]
    Cbs, _ = bspline_features.compute_bspline_matrix(X, tray_dom.ds.wavelengths, n_basis=10, spectrum_norm="mean")

    def mtype(m):
        return "llm" if m in LLM else ("hybrid" if m == "psh" else ("ref" if m in REFS else "dense"))

    # cell plan: dense/ref/hybrid first (free), llm last
    plan = []
    for m in DENSE + REFS + HYBRID + LLM:
        if m in methods:
            for proto in PROTOCOLS:
                for seed in range(args.seeds):
                    plan.append((f"{proto}_{m}_s{seed}", mtype(m)))

    state = {"cells": {}, "config": vars(args), "progress": {}}
    if args.resume and os.path.exists(out):
        state = json.load(open(out)); print(f"[resume] {len(state['cells'])} cells", flush=True)

    def domain_for(part, seed):
        return tray_dom if part == "tray" else RandomPartitionDomain(n_clients=args.n_clients, seed=seed)

    def partition(part, seed):
        g = tray_groups if part == "tray" else domain_for(part, seed).load()[2]
        cidx = {k: np.where(g == k)[0] for k in sorted(set(g.tolist()))}
        clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
        return cidx, clients

    for key, ctype in plan:
        if key in state["cells"]:
            continue
        proto = key.split("_", 1)[0] if key.split("_")[0] in PROTOCOLS else "_".join(key.split("_")[:2])
        # robust proto parse (cold_loto has underscore)
        proto = next(p for p in PROTOCOLS if key.startswith(p + "_"))
        method = key[len(proto) + 1: key.rfind("_s")]
        seed = int(key[key.rfind("_s") + 2:])
        part, structure = PROTOCOLS[proto]
        cidx, clients = partition(part, seed)
        views = make_views(cidx, clients, y, structure, seed)
        dom = domain_for(part, seed)
        t0 = time.time()
        try:
            results = []
            for v in views:
                if method in DENSE or method in REFS:
                    M = Cbs if method in ("nn_fedprox", "logistic_fedavg", "oneshot_logistic", "pooled_central") else Fc
                    results.append(eval_dense(method, M, y, v, seed))
                elif method == "psh":
                    results.append(eval_hybrid(Fc, subset, y, v, seed, args.k_label))
                else:
                    results.append(eval_llm(method, dom, Fc, subset, y, v, seed, args))
        except Exception as e:
            print(f"[{key}] ERROR {type(e).__name__}: {e} -- leaving for --resume", flush=True)
            continue
        # aggregate views (hold_out has one per held client)
        if structure == "train_all":
            cell = results[0]
        else:
            per = {v["held"]: r["general"] for v, r in zip(views, results)}
            cell = {"per_held": per, "general": round(float(np.mean(list(per.values()))), 4),
                    "conformal_by_held": {v["held"]: r["conformal"] for v, r in zip(views, results)}}
            if method == "psh":
                cell["fewlabel_by_held"] = {v["held"]: r.get("fewlabel_acc") for v, r in zip(views, results)}
        cell.update({"protocol": proto, "method": method, "seed": seed, "_type": ctype,
                     "_dur_s": round(time.time() - t0, 2)})
        state["cells"][key] = cell
        state["progress"] = compute_progress(state["cells"], plan)
        atomic_write(out, state)
        p = state["progress"]
        print(f"[{key}] general={cell.get('general')} cells {p['cells_done']}/{p['cells_total']} "
              f"time {p['pct_time']}% (~{p['est_remaining_s']}s left)", flush=True)

    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
