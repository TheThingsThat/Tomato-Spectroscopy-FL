"""Evaluation protocol for the insight-refinement loop.

- compare_aggregators : all four strategies head-to-head (final K, held-out acc,
  aggregator calls, determinism over seeds).
- pareto_size_vs_accuracy : insight-set size vs held-out accuracy ("more is not better").
- compare_baselines : vs no-LLM tree oracle, Phase-2 semantic aggregator, raw logistic.
- loto_personalized_eval : per-tray cross-client transfer + personalization (mirrors PHASE2 Protocol B).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tomato_fl import features as featmod
from tomato_fl.domain import DataDomain
from tomato_fl.regime import compute_regime_descriptor
from tomato_fl.rules import RuleSet, fit_rule_oracle
from tomato_fl.round_loop import RoundConfig, run_insight_refinement, _build_validation_fold
from tomato_fl.server_semantic import personalize


def _core_matrix(domain: DataDomain):
    X, y, groups, meta = domain.load()
    F, names = domain.compute_features(X, meta)
    subset = domain.feature_subset()
    ci = [names.index(n) for n in subset]
    return F, names, subset, F[:, ci], y, groups, ci


def confusion_metrics(pred, y_true, positive: int = 1) -> dict:
    """Binary confusion counts + derived rates. positive = the 'diseased' class (default 1).

    Returns tp/fp/tn/fn (ints) and recall (sensitivity), specificity, precision, accuracy
    (rounded; None when their denominator is 0). Derived FROM the given predictions, so it is
    consistent by construction with any accuracy scored on the SAME predictions.
    FN = missed disease (predicted healthy, is diseased); FP = false alarm (predicted diseased, is healthy)."""
    pred = np.asarray(pred).astype(int)
    y_true = np.asarray(y_true).astype(int)
    pos, neg = int(positive), 1 - int(positive)
    tp = int(np.sum((pred == pos) & (y_true == pos)))
    fp = int(np.sum((pred == pos) & (y_true == neg)))
    tn = int(np.sum((pred == neg) & (y_true == neg)))
    fn = int(np.sum((pred == neg) & (y_true == pos)))
    n = tp + fp + tn + fn
    rate = lambda a, b: round(a / (a + b), 4) if (a + b) else None
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": n,
            "recall": rate(tp, fn), "specificity": rate(tn, fp),
            "precision": rate(tp, fp), "accuracy": round((tp + tn) / n, 4) if n else None}


def compare_aggregators(domain: DataDomain, base: RoundConfig,
                        strategies=("cluster", "hybrid", "llm", "expel"),
                        seeds=(0, 1)) -> List[dict]:
    rows = []
    for strat in strategies:
        accs, ks, calls = [], [], []
        for s in seeds:
            cfg = RoundConfig(**{**base.__dict__, "strategy": strat, "seed": s})
            res = run_insight_refinement(domain, cfg)
            accs.append(res.best_acc); ks.append(len(res.best_selected)); calls.append(res.aggregator_calls)
        rows.append({"strategy": strat, "val_acc_mean": round(float(np.mean(accs)), 4),
                     "val_acc_std": round(float(np.std(accs)), 4),
                     "K_mean": round(float(np.mean(ks)), 2), "agg_calls": int(np.mean(calls))})
    return rows


def pareto_size_vs_accuracy(insights, F_val, y_val, names, ks=range(1, 9)) -> List[dict]:
    """Top-k insights (by importance) vs held-out accuracy. Plateau/dip => 'more is not better'."""
    ranked = sorted([i for i in insights if i.rule is not None],
                    key=lambda i: (i.count, i.grounded_acc if i.grounded_acc == i.grounded_acc else 0),
                    reverse=True)
    default = 1 if (y_val == 1).mean() >= 0.5 else 0
    out = []
    for k in ks:
        rs = RuleSet([i.rule for i in ranked[:k]], default)
        out.append({"k": k, "val_acc": round(rs.accuracy(F_val, y_val, names), 4)})
        if k >= len(ranked):
            break
    return out


def compare_baselines(domain: DataDomain, seed=0, val_frac=0.3) -> dict:
    F, names, subset, Fc, y, groups, ci = _core_matrix(domain)
    client_indices = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    val_idx, train_idx = _build_validation_fold(client_indices, y, val_frac, seed)
    tr = np.concatenate([v for v in train_idx.values()])
    te = val_idx
    # no-LLM tree oracle on core features
    rs = fit_rule_oracle(Fc[tr], y[tr], subset, max_depth=3)
    tree_acc = rs.accuracy(Fc[te], y[te], subset)
    # raw-spectra logistic
    X, _, _, meta = domain.load()
    log = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr])
    raw_acc = accuracy_score(y[te], log.predict(X[te]))
    return {"tree_oracle_core": round(float(tree_acc), 4),
            "raw_logistic": round(float(raw_acc), 4),
            "val_n": int(len(te))}


def fedavg_logistic_cold_transfer(domain: DataDomain) -> dict:
    """FAIR privacy-respecting baseline: a FEDERATED full-spectrum logistic.

    Unlike the pooled logistic (a central-pooling CEILING that is not realizable
    under the no-raw-data-sharing constraint), this never pools raw rows:
      * federated standardization — each client shares only (count, mean, var)
        summary stats; the server forms global mean/std via law-of-total-variance,
      * each dual-class client trains a local logistic on globally-standardized raw
        spectra and shares only its WEIGHTS,
      * the server FedAvg-averages the weights (by client size) and applies the
        global model cold to the held-out tray.
    Same full 300-band input as the pooled ceiling, so the gap isolates the cost of
    the privacy constraint (no pooling)."""
    X, y, groups, meta = domain.load()
    ci = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t, idx in ci.items() if len(set(y[idx].tolist())) == 2]
    all_groups = sorted(set(groups.tolist()))
    rows = {}
    for held in dual:
        train = [g for g in all_groups if g != held]
        cnt = np.array([len(ci[g]) for g in train], dtype=float)
        means = np.array([X[ci[g]].mean(0) for g in train])
        vars = np.array([X[ci[g]].var(0) for g in train])
        gmean = np.average(means, axis=0, weights=cnt)
        within = np.average(vars, axis=0, weights=cnt)
        between = np.average((means - gmean) ** 2, axis=0, weights=cnt)   # law of total variance
        gstd = np.sqrt(within + between) + 1e-9
        coefs, ints, wts = [], [], []
        for g in train:
            idx = ci[g]
            if len(set(y[idx].tolist())) < 2:      # single-class client can't train a logistic
                continue
            lr = LogisticRegression(max_iter=5000).fit((X[idx] - gmean) / gstd, y[idx])
            coefs.append(lr.coef_[0]); ints.append(lr.intercept_[0]); wts.append(len(idx))
        wts = np.array(wts, dtype=float)
        gcoef = np.average(coefs, axis=0, weights=wts)
        gint = float(np.average(ints, weights=wts))
        te = ci[held]
        pred = (((X[te] - gmean) / gstd) @ gcoef + gint > 0).astype(int)
        rows[held] = round(float((pred == y[te]).mean()), 3)
    rows["MEAN"] = round(float(np.mean([rows[t] for t in dual])), 3)
    return rows


def loto_cold_transfer(domain: DataDomain, base: RoundConfig,
                       strategies=("cluster", "hybrid", "llm", "expel")) -> dict:
    """HEADLINE metric: cold transfer to an UNSEEN tray (true leave-one-tray-out).

    For each held-out tray t: derive the global insight set from the OTHER trays
    only (the loop never sees t), then apply it COLD to all of t. No peeking, no
    personalization. Compared against baselines (tree oracle / raw logistic) also
    trained on the training trays and applied cold to t — the honest question is
    whether LLM-synthesized insights transfer to a new tray better than these.
    """
    F, names, subset, Fc, y, groups, ci = _core_matrix(domain)
    X, _, _, _ = domain.load()
    client_indices = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t, idx in client_indices.items() if len(set(y[idx].tolist())) == 2]
    all_groups = sorted(set(groups.tolist()))

    agg = {s: {} for s in strategies}
    base_rows = {}
    for held in dual:
        te = client_indices[held]
        train_groups = [g for g in all_groups if g != held]
        tr = np.concatenate([client_indices[g] for g in train_groups])
        default = 1 if (y[tr] == 1).mean() >= 0.5 else 0
        # cold baselines (trained on training trays only)
        tree = fit_rule_oracle(Fc[tr], y[tr], subset, max_depth=3)
        log = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr])
        base_rows[held] = {"tree_core": round(float(tree.accuracy(Fc[te], y[te], subset)), 3),
                           "raw_logistic": round(float(accuracy_score(y[te], log.predict(X[te]))), 3)}
        # each aggregator: derive insights on training trays, apply cold to held tray
        for s in strategies:
            cfg = RoundConfig(**{**base.__dict__, "strategy": s})
            res = run_insight_refinement(domain, cfg, include_groups=train_groups)
            grs = RuleSet([i.rule for i in res.best_selected], default)
            agg[s][held] = round(float(grs.accuracy(Fc[te], y[te], subset)), 3)
    for s in strategies:
        agg[s]["MEAN"] = round(float(np.mean([agg[s][t] for t in dual])), 3)
    base_rows["MEAN"] = {k: round(float(np.mean([base_rows[t][k] for t in dual])), 3)
                         for k in ("tree_core", "raw_logistic")}
    return {"aggregators": agg, "baselines": base_rows, "trays": dual}


def apply_regime_conditional(res, Fc_te, *, return_telemetry: bool = False):
    """Cold transfer for the regime-conditional path. The held-out tray is UNLABELED:
    we compute its label-free descriptor, match it to the NEAREST training regime, and
    return that regime's branch + the cross-tray anchors. (No novelty gate — the live
    ablation showed a label-free covariate descriptor can't identify the concept-shifted
    tray and the gate mis-fired on normal trays.) No test labels are touched."""
    desc = compute_regime_descriptor(Fc_te, res.subset, robust=res.robust_descriptor)
    regime, dist = res.matcher.match(desc)
    rules = [i.rule for i in res.branches.get(regime, [])] + list(res.anchors.rules)
    rs = RuleSet(rules, res.default_cls)
    if return_telemetry:
        return rs, {"regime": regime, "distance": round(float(dist), 3),
                    "n_branch": len(res.branches.get(regime, [])),
                    "n_anchors": len(res.anchors.rules), "n_rules": len(rules)}
    return rs


def conformal_evaluate(*, ruleset: RuleSet = None, subset: Sequence[str] = None,
                       client_vals: Dict = None, Fc_te: np.ndarray = None,
                       logistic=None, X_cal: np.ndarray = None, y_cal: np.ndarray = None,
                       X_te: np.ndarray = None, y_te: np.ndarray = None,
                       alpha: float = 0.1, mondrian: bool = True) -> dict:
    """Split-conformal report for ONE base (thin bridge to tomato_fl.conformal). Pass EITHER the
    rule base (`ruleset` + `subset` + `client_vals` + `Fc_te`) OR the probabilistic base
    (`logistic` + `X_cal` + `y_cal` + `X_te`). `y_te` optional — coverage/selective-acc are
    reported only when the test tray is labeled. `client_vals={client:(Fc,y)}` are the per-client
    calibration folds that never entered rule-fitting (round_loop._build_per_client_val)."""
    from tomato_fl import conformal as CF
    if ruleset is not None:
        cal_S = np.concatenate([ruleset.predict_scores_batch(Fc, subset)
                                for Fc, _yc in client_vals.values()], axis=0)
        cal_y = np.concatenate([np.asarray(_yc) for _Fc, _yc in client_vals.values()])
        cal_N = CF.rule_nonconformity_matrix(cal_S)
        test_N = CF.rule_nonconformity_matrix(ruleset.predict_scores_batch(Fc_te, subset))
        hard, scorer = ruleset.predict(Fc_te, subset), "rule"
    else:
        cal_N = CF.prob_nonconformity_matrix(logistic.predict_proba(X_cal))
        cal_y = np.asarray(y_cal)
        test_N = CF.prob_nonconformity_matrix(logistic.predict_proba(X_te))
        hard, scorer = logistic.predict(X_te), "prob"
    return CF.conformal_report(cal_N, cal_y, test_N, y_te, alpha=alpha, mondrian=mondrian,
                               scorer_name=scorer, hard_pred=hard)


def loto_cold_transfer_regime(domain: DataDomain, base: RoundConfig,
                              strategies=("cluster", "hybrid", "llm", "expel"),
                              also_flat: bool = True) -> dict:
    """Regime-conditional arm of the cold-transfer headline: per held-out tray, derive
    regime branches + anchors from the OTHER trays, then route the held-out tray to its
    NEAREST regime and score it cold with that branch + anchors. With `also_flat`, the
    plain (non-regime) loop is run on the same folds for a head-to-head ablation. Records
    per-fold telemetry (matched regime, descriptor distance, branch/anchor counts)."""
    F, names, subset, Fc, y, groups, ci = _core_matrix(domain)
    client_indices = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t, idx in client_indices.items() if len(set(y[idx].tolist())) == 2]
    all_groups = sorted(set(groups.tolist()))

    out = {s: {"regime": {}, "flat": {}, "telemetry": {}} for s in strategies}
    for held in dual:
        te = client_indices[held]
        train_groups = [g for g in all_groups if g != held]
        tr = np.concatenate([client_indices[g] for g in train_groups])
        default = 1 if (y[tr] == 1).mean() >= 0.5 else 0
        for s in strategies:
            cfg_r = RoundConfig(**{**base.__dict__, "strategy": s, "regime_conditional": True})
            res = run_insight_refinement(domain, cfg_r, include_groups=train_groups)
            grs, tel = apply_regime_conditional(res, Fc[te], return_telemetry=True)
            out[s]["regime"][held] = round(float(grs.accuracy(Fc[te], y[te], subset)), 3)
            out[s]["telemetry"][held] = tel
            if also_flat:
                cfg_f = RoundConfig(**{**base.__dict__, "strategy": s, "regime_conditional": False})
                resf = run_insight_refinement(domain, cfg_f, include_groups=train_groups)
                gf = RuleSet([i.rule for i in resf.best_selected], default)
                out[s]["flat"][held] = round(float(gf.accuracy(Fc[te], y[te], subset)), 3)
    for s in strategies:
        out[s]["regime"]["MEAN"] = round(float(np.mean([out[s]["regime"][t] for t in dual])), 3)
        if also_flat:
            out[s]["flat"]["MEAN"] = round(float(np.mean([out[s]["flat"][t] for t in dual])), 3)
    return {"results": out, "trays": dual}


def loto_personalized_eval(domain: DataDomain, global_ruleset: RuleSet) -> dict:
    """ORACLE upper bound (NOT a real metric): assumes you have labels from the new
    tray and may adapt to it. Per held-out tray: global-only vs local-only vs
    personalized (global+local). Reported only to bound what local adaptation could
    add IF the new tray were labeled — the real deliverable is `loto_cold_transfer`."""
    F, names, subset, Fc, y, groups, ci = _core_matrix(domain)
    client_indices = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    dual = [t for t, idx in client_indices.items() if len(set(y[idx].tolist())) == 2]
    rows = {}
    for t in dual:
        idx = client_indices[t]
        local = fit_rule_oracle(Fc[idx], y[idx], subset, max_depth=2)
        pers = personalize(global_ruleset, local)
        rows[t] = {"global": round(global_ruleset.accuracy(Fc[idx], y[idx], subset), 3),
                   "local": round(local.accuracy(Fc[idx], y[idx], subset), 3),
                   "personalized": round(pers.accuracy(Fc[idx], y[idx], subset), 3)}
    mean = {k: round(float(np.mean([rows[t][k] for t in dual])), 3)
            for k in ("global", "local", "personalized")}
    rows["MEAN"] = mean
    return rows
