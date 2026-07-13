"""Conformal prediction layer — COLD (leave-one-tray-out) AND IN-FEDERATION, both bases.

For each protocol, calibrate on held-out folds of the TRAINING data and score the target tray:
  * COLD  : fit on the OTHER trays; the held tray is entirely UNSEEN (exchangeability broken hardest).
  * IN-FED: fit on ALL trays' fit-splits; score each tray's own held-out test split (tray was seen).

Reports per tray: conformal coverage (target 1-alpha), abstain rate, selective vs hard accuracy, and
(cold only) few-label coverage on k in {5,10,20}. Bases: the interpretable rule aggregator
(vote-margin nonconformity) and FedAvg-logistic (1 - p(y|x), the ceiling / sharpest detector).

Standalone: touches no baseline runner or locked JSON. Per-cell atomic checkpoint + --resume.
--mock = 0-API dry-run (rule base uses the stub; logistic is real either way).

Usage:  python scripts/run_conformal.py --seeds 1 --protocol both \
          --aggregators llm reasoningbank expel expelbank --alpha 0.1
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
from tomato_fl.conformal import (calibrate, coverage, predict_sets, prob_nonconformity_matrix,
                                 rule_nonconformity_matrix)
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix, conformal_evaluate
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rules import RuleSet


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


class _FedLogit:
    def __init__(self, gmean, gstd, gcoef, gint):
        self.gmean, self.gstd, self.gcoef, self.gint = gmean, gstd, gcoef, gint

    def _z(self, X):
        return ((X - self.gmean) / self.gstd) @ self.gcoef + self.gint

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self._z(X)))
        return np.stack([1 - p, p], axis=1)

    def predict(self, X):
        return (self._z(X) > 0).astype(int)


def fit_fedavg_logit(X, y, fit_idx, groups, C=1.0):
    cnt = np.array([len(fit_idx[t]) for t in groups], float)
    means = np.array([X[fit_idx[t]].mean(0) for t in groups])
    vars_ = np.array([X[fit_idx[t]].var(0) for t in groups])
    gmean = np.average(means, 0, weights=cnt)
    gstd = np.sqrt(np.average(vars_, 0, weights=cnt) +
                   np.average((means - gmean) ** 2, 0, weights=cnt)) + 1e-9
    coefs, ints, wts = [], [], []
    for t in groups:
        lr = LogisticRegression(C=C, max_iter=5000).fit((X[fit_idx[t]] - gmean) / gstd, y[fit_idx[t]])
        coefs.append(lr.coef_[0]); ints.append(lr.intercept_[0]); wts.append(len(fit_idx[t]))
    gc = np.average(coefs, 0, weights=np.array(wts, float))
    gi = float(np.average(ints, weights=np.array(wts, float)))
    return _FedLogit(gmean, gstd, gc, gi)


def few_label_coverage(nonconf_te, y_te, cal, mondrian, ks, seed):
    rng = np.random.default_rng(seed + 99)
    out, n, yy = {}, len(y_te), np.asarray(y_te)
    for k in ks:
        if k > n:
            continue
        cs = []
        for _ in range(10):
            sub = rng.choice(n, size=k, replace=False)
            cs.append(coverage(predict_sets(nonconf_te[sub], cal, mondrian), yy[sub]))
        out[str(k)] = round(float(np.mean(cs)), 4)
    return out


def summarize(state, dual):
    cells = state["cells"]
    print("\n=== CONFORMAL: per-tray coverage (target = 1-alpha) ===", flush=True)
    seen = sorted({(c["protocol"], c["base"], c.get("agg", "logistic")) for c in cells.values()})
    for proto, base, model in seen:
        print(f"\n  [{proto}] base={base} model={model}", flush=True)
        for t in dual:
            c = next((v for k, v in cells.items()
                      if v["protocol"] == proto and v["base"] == base and v.get("agg", "logistic") == model
                      and v["tray"] == t), None)
            if not c:
                continue
            r = c["report"]
            flag = "  <-- COLLAPSE" if (r.get("coverage") is not None and r["coverage"] < 0.7) else ""
            print(f"    {t:6s} coverage={r.get('coverage')}  abstain={r.get('abstain_rate')}  "
                  f"sel_acc={r.get('selective_acc')} hard_acc={r.get('hard_accuracy')}{flag}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--protocol", choices=["cold", "infed", "both"], default="both")
    ap.add_argument("--aggregators", nargs="+", default=["llm", "reasoningbank", "expel", "expelbank"])
    ap.add_argument("--bases", nargs="+", default=["rule", "prob"], choices=["rule", "prob"])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--no-mondrian", action="store_true")
    ap.add_argument("--cal-frac", type=float, default=0.3)
    ap.add_argument("--k-cold", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    mondrian = not args.no_mondrian
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda",
                                   "conformal_full_mock.json" if args.mock else "conformal_full.json")

    if not args.mock and not args.skip_preflight and "rule" in args.bases:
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
        state = json.load(open(out)); print(f"[resume] {len(state['cells'])} cells", flush=True)

    def save(key, cell):
        state["cells"][key] = cell
        atomic_write(out, state)
        r = cell["report"]
        print(f"[{key}] cov={r.get('coverage')} abstain={r.get('abstain_rate')} "
              f"sel={r.get('selective_acc')} hard={r.get('hard_accuracy')}", flush=True)

    def rule_grs(agg, seed, include_groups, include_indices, default):
        cfg = RoundConfig(strategy=agg, client_provider="navigator", client_model=args.client_model,
                          aggregator_provider="navigator", aggregator_model=args.aggregator_model,
                          mock=args.mock, concurrency=args.concurrency,
                          eval_examples_per_client=args.eval_examples, max_rounds=args.rounds,
                          seed=seed, fed_mode="mean")
        res = run_insight_refinement(dom, cfg, include_groups=include_groups, include_indices=include_indices)
        return RuleSet([i.rule for i in res.best_selected], default), [i.rule.text() for i in res.best_selected]

    for seed in range(args.seeds):
        # ---------------- COLD: per held tray, fit on the OTHERS, score the unseen held tray ----------------
        if args.protocol in ("cold", "both"):
            fit_c, cal_c = {}, {}
            for t in dual:
                fit_c[t], cal_c[t] = _sss(cidx[t], y, args.cal_frac, seed)
            for held in dual:
                tg = [t for t in dual if t != held]
                fit_pool = np.concatenate([fit_c[t] for t in tg])
                cal_pool = np.concatenate([cal_c[t] for t in tg])
                te = cidx[held]
                default = 1 if (y[fit_pool] == 1).mean() >= 0.5 else 0
                if "prob" in args.bases:
                    key = f"cold_prob_logistic_{held}_s{seed}"
                    if key not in state["cells"]:
                        lg = fit_fedavg_logit(X, y, {t: fit_c[t] for t in tg}, tg)
                        rep = conformal_evaluate(logistic=lg, X_cal=X[cal_pool], y_cal=y[cal_pool],
                                                 X_te=X[te], y_te=y[te], alpha=args.alpha, mondrian=mondrian)
                        cal = calibrate(prob_nonconformity_matrix(lg.predict_proba(X[cal_pool])), y[cal_pool],
                                        args.alpha, mondrian, "prob")
                        fl = few_label_coverage(prob_nonconformity_matrix(lg.predict_proba(X[te])), y[te],
                                                cal, mondrian, args.k_cold, seed)
                        save(key, {"protocol": "cold", "base": "prob", "tray": held, "report": rep, "few_label": fl})
                if "rule" in args.bases:
                    for agg in args.aggregators:
                        key = f"cold_rule_{agg}_{held}_s{seed}"
                        if key in state["cells"]:
                            continue
                        try:
                            grs, rules = rule_grs(agg, seed, tg, fit_pool, default)
                        except Exception as e:
                            print(f"[{key}] ERROR: {type(e).__name__}: {e} -- leaving for --resume", flush=True); continue
                        cv = {t: (Fc[cal_c[t]], y[cal_c[t]]) for t in tg}
                        rep = conformal_evaluate(ruleset=grs, subset=subset, client_vals=cv,
                                                 Fc_te=Fc[te], y_te=y[te], alpha=args.alpha, mondrian=mondrian)
                        cal_S = np.concatenate([grs.predict_scores_batch(Fc[cal_c[t]], subset) for t in tg])
                        cal_y = np.concatenate([y[cal_c[t]] for t in tg])
                        cal = calibrate(rule_nonconformity_matrix(cal_S), cal_y, args.alpha, mondrian, "rule")
                        fl = few_label_coverage(rule_nonconformity_matrix(grs.predict_scores_batch(Fc[te], subset)),
                                                y[te], cal, mondrian, args.k_cold, seed)
                        save(key, {"protocol": "cold", "base": "rule", "agg": agg, "tray": held,
                                   "rules": rules, "report": rep, "few_label": fl})

        # ---------------- IN-FED: fit on ALL trays' fit-split, score each tray's own test split ----------------
        if args.protocol in ("infed", "both"):
            fit_i, cal_i, test_i = {}, {}, {}
            for t in dual:
                tr, test_i[t] = _sss(cidx[t], y, 0.3, seed)
                fit_i[t], cal_i[t] = _sss(tr, y, args.cal_frac, seed + 1)
            fit_pool = np.concatenate([fit_i[t] for t in dual])
            cal_pool = np.concatenate([cal_i[t] for t in dual])
            default = 1 if (y[fit_pool] == 1).mean() >= 0.5 else 0
            if "prob" in args.bases:
                lg = fit_fedavg_logit(X, y, fit_i, dual)
                for t in dual:
                    key = f"infed_prob_logistic_{t}_s{seed}"
                    if key in state["cells"]:
                        continue
                    rep = conformal_evaluate(logistic=lg, X_cal=X[cal_pool], y_cal=y[cal_pool],
                                             X_te=X[test_i[t]], y_te=y[test_i[t]], alpha=args.alpha, mondrian=mondrian)
                    save(key, {"protocol": "infed", "base": "prob", "tray": t, "report": rep})
            if "rule" in args.bases:
                cv = {t: (Fc[cal_i[t]], y[cal_i[t]]) for t in dual}
                for agg in args.aggregators:
                    if all(f"infed_rule_{agg}_{t}_s{seed}" in state["cells"] for t in dual):
                        continue
                    try:
                        grs, rules = rule_grs(agg, seed, dual, fit_pool, default)   # fit ONCE on all trays
                    except Exception as e:
                        print(f"[infed rule {agg}] ERROR: {type(e).__name__}: {e} -- leaving for --resume", flush=True); continue
                    for t in dual:
                        key = f"infed_rule_{agg}_{t}_s{seed}"
                        rep = conformal_evaluate(ruleset=grs, subset=subset, client_vals=cv,
                                                 Fc_te=Fc[test_i[t]], y_te=y[test_i[t]], alpha=args.alpha, mondrian=mondrian)
                        save(key, {"protocol": "infed", "base": "rule", "agg": agg, "tray": t,
                                   "rules": rules, "report": rep})
        summarize(state, dual)

    summarize(state, dual)
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
