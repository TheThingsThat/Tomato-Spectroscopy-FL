"""exp_045 — CENTRALIZED vs ONE-SHOT-FEDAVG in-fed AUC on MILK, over all 13 representations.

WHY THIS EXISTS. The exp_020 / make_figbench leaderboard is NOT federated. `sweep.infed`
(research_loop/sweep.py:310) and `exp_020_model_benchmark.infed` (line 64) both build a per-client
stratified 70/30 mask and then fit ONE POOLED sklearn head on `F[tr]`, where `tr` spans every
client; `make_figbench.py` imports those two functions verbatim. So `00_eda/figbench_gptoss_milk.json`
(0.7498) and all twelve `experiments/exp_020_model_benchmark/bench_milk_*.json` are CENTRALIZED
numbers. "Federated" in those artifacts means only that the 70/30 split is stratified per client —
no client ever keeps its rows. This script adds the arm that was missing: the same split, the same
heads, but the model fitted WITHOUT pooling rows.

THE FOUR ARMS (identical split, identical head class, identical test rows):
  cent          — the committed protocol verbatim: sklearn Pipeline(StandardScaler, head) on F[tr].
  cent_fedstd   — one head on the pooled training rows, but standardized with the FEDERATED
                  standardizer and scored by its raw decision function. This is the matched
                  control: `federated_standardizer`'s law-of-total-variance mean/var is
                  algebraically identical to StandardScaler's on the same pooled rows, so
                  cent_fedstd ≈ cent, and any cent_fedstd→fed gap is attributable to WEIGHT
                  AVERAGING alone, not to the standardizer or the scoring convention.
  fed_size      — one-shot FedAvg, client weights ∝ n_train_c (the canonical FedAvg weighting and
                  the one every existing helper in this repo uses:
                  `evaluation.fedavg_logistic_cold_transfer`, `run_arnab_multiseed.fedavg_logistic_infed`,
                  `hybrid_coefficients.consensus_coefficients`, `federated_nn`'s server step).
  fed_unif      — the same, weights uniform. Reported because milk's week-clients are wildly
                  unbalanced (W1=316 rows vs W4=59), so the weighting is a real degree of freedom
                  and a "federation costs AUC" claim that only holds for one of the two is an
                  artifact, not a finding.
  fed_rand      — THE DECISIVE CONTROL. Identical to `fed_size`, but the client labels are
                  RESHUFFLED across the training rows (client sizes preserved, membership random,
                  `default_rng(1000+seed)`). This destroys week-to-week heterogeneity while keeping
                  the local sample size and the number of averaged models identical. Whatever
                  `fed_rand` loses is the price of fitting each model on n/8 rows and averaging —
                  pure statistical efficiency, present even under perfect IID. Only
                  `fed_size − fed_rand` is attributable to CLIENT SHIFT. A "federation cost" that
                  `fed_rand` reproduces is not a statement about federation at all. The repo
                  already uses this control elsewhere (`scripts/run_random_partition.py`).

FEDERATION IS ONE-SHOT ON PURPOSE. `federated_nn.federated_train` runs genuine multi-round
FedAvg/FedProx but only for torch logistic/MLP — it cannot carry an LDA or a RidgeClassifier, and
the leaderboard heads are sklearn. One-shot coefficient averaging is the repo's own federated
primitive for sklearn heads (the three helpers named above), so this reuses it rather than
inventing a protocol. `--selfcheck` proves the agreement: on the head where the repo's
`extract_per_client_coefficients` + `consensus_coefficients` applies (logistic), this module's
aggregate is bit-identical to theirs.

HEADS ARE DETERMINISTIC ONLY. `lda`, `ridge`, `logistic_l2` are three of the thirteen heads that
reproduce exactly in this environment; the ten stochastic heads are excluded so nothing here rests
on a cell a concurrent regeneration could move. All three are linear, which is what makes
coefficient averaging meaningful at all.

Run: PYTHONPATH=. .venv/bin/python research_loop/exp_045_infed_federation_cost.py [nseeds] [--selfcheck]
Out: research_loop/experiments/exp_045_infed_federation_cost/metrics.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score

from research_loop.exp_020_model_benchmark import env_stamp
from research_loop.make_figbench import build_bank
from research_loop.models import make_all_models
from research_loop.sweep import feature_sets, load_task
from tomato_fl.federated_nn import federated_standardizer
from tomato_fl.run_io import atomic_write

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "experiments", "exp_045_infed_federation_cost")
PRODUCER = "research_loop/exp_045_infed_federation_cost.py"

TEST_FRAC = 0.3
TASK = "milk"

#: the twelve `sweep._BASE_SETS` representations plus the published LLM band-math bank.
BASE_REPS = ("raw", "wavelet", "bspline", "known", "dsl_bank", "smooth", "gsmooth",
             "snv", "sg1", "sg2", "contrem", "pairwise_brute")
LLM_REP = "gptoss_milk"

#: bare estimators matching the inner step of the roster pipelines. The roster wraps each in a
#: StandardScaler; here the standardization is done globally (federated) and explicitly, so the
#: pipeline wrapper would double-scale.
BARE_HEADS = {
    "logistic_l2": lambda: LogisticRegression(max_iter=3000),
    "ridge": lambda: RidgeClassifier(),
    "lda": lambda: LinearDiscriminantAnalysis(),
}
HEADS = tuple(BARE_HEADS)


# --------------------------------------------------------------------------- protocol
def infed_split(y, g, seed, tf=TEST_FRAC):
    """The committed in-fed mask, re-derived from `exp_020_model_benchmark.infed`.

    Per client, per class, draw `max(1, round(tf*n))` test rows with `default_rng(seed)`; train is
    the complement. Re-derived rather than imported because `infed` fuses the split with the fit
    and returns only metrics — but it is verified against the committed artifacts: with this split,
    `cent` reproduces figbench gptoss_milk/lda 0.7498, gptoss_milk/logistic_l2 0.7215,
    bench dsl_bank/ridge 0.7577, smooth/lda 0.7400 and pairwise_brute/ridge 0.7667, all to 4dp.
    """
    rng = np.random.default_rng(seed)
    te = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
    return ~te, te


def _committed_score(head, Ftr, ytr, Fte, seed):
    """The committed centralized cell: roster pipeline, roster scoring rule, ambient RNG pinned."""
    np.random.seed(seed)                       # exp_020.bench_head / make_figbench.run_bank pin
    m = make_all_models(seed)[head]
    m.fit(Ftr, ytr)
    if hasattr(m, "predict_proba"):
        return np.asarray(m.predict_proba(Fte)[:, 1], float)
    return np.asarray(m.decision_function(Fte), float)


def _linear_params(head, Fs, ys):
    """Fit a bare linear head on already-standardized rows; return (coef, intercept) for class 1."""
    m = BARE_HEADS[head]().fit(Fs, ys)
    return np.asarray(m.coef_, float).ravel().copy(), float(np.asarray(m.intercept_).ravel()[0])


def fed_round(F, y, g, tr, head, weighting):
    """One-shot FedAvg over the week-clients. Returns (coef, intercept, gmean, gstd, n_used).

    Only the federated standardizer's (count, mean, var) summaries and each client's (coef,
    intercept) ever leave a client — no raw rows are pooled, which is the whole point of the arm.
    """
    clients = [c for c in np.unique(g) if ((g == c) & tr).any()]
    tr_idx = {c: np.where((g == c) & tr)[0] for c in clients}
    gmean, gstd = federated_standardizer(F, tr_idx, clients)
    coefs, ints, ws = [], [], []
    for c in clients:
        idx = tr_idx[c]
        if len(set(y[idx].tolist())) < 2:      # a single-class client cannot fit a linear head
            continue
        co, b = _linear_params(head, (F[idx] - gmean) / gstd, y[idx])
        coefs.append(co); ints.append(b)
        ws.append(len(idx) if weighting == "size" else 1.0)
    if not coefs:
        return None
    w = np.asarray(ws, float)
    return (np.average(np.asarray(coefs), axis=0, weights=w),
            float(np.average(np.asarray(ints), weights=w)), gmean, gstd, len(coefs))


def shuffled_groups(g, tr, seed):
    """Client labels permuted among the TRAINING rows; sizes preserved, membership random.

    Test rows keep their real label (they are never used for fitting, and the pooled test set is
    unchanged), so `fed_rand` is scored on exactly the same rows as every other arm.
    """
    gr = np.array(g, copy=True)
    idx = np.where(tr)[0]
    gr[idx] = np.random.default_rng(1000 + seed).permutation(gr[idx])
    return gr


def cell(F, y, g, head, seed):
    """All five arms on one (representation, head, seed). Returns {arm: auc}."""
    tr, te = infed_split(y, g, seed)
    out = {"cent": float(roc_auc_score(y[te], _committed_score(head, F[tr], y[tr], F[te], seed)))}

    clients = list(np.unique(g))
    tr_idx = {c: np.where((g == c) & tr)[0] for c in clients}
    gmean, gstd = federated_standardizer(F, tr_idx, clients)
    Fs_tr, Fs_te = (F[tr] - gmean) / gstd, (F[te] - gmean) / gstd
    co, b = _linear_params(head, Fs_tr, y[tr])
    out["cent_fedstd"] = float(roc_auc_score(y[te], Fs_te @ co + b))

    for gg, wname, key in ((g, "size", "fed_size"), (g, "uniform", "fed_unif"),
                           (shuffled_groups(g, tr, seed), "size", "fed_rand")):
        r = fed_round(F, y, gg, tr, head, wname)
        out[key] = float("nan") if r is None else float(
            roc_auc_score(y[te], ((F[te] - r[2]) / r[3]) @ r[0] + r[1]))
    return out


# --------------------------------------------------------------------------- statistics
def paired(a, b):
    """Paired-on-seed summary of (a - b) with the correct t multiplier for n-1 df."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    t, p = stats.ttest_rel(a, b)
    try:
        wp = float(stats.wilcoxon(d).pvalue)
    except Exception:
        wp = float("nan")
    return {"n": n, "mean": m, "sd": sd, "ci_lo": m - tcrit * se, "ci_hi": m + tcrit * se,
            "t_crit": tcrit, "t": float(t), "p": float(p), "p_wilcoxon": wp,
            "n_neg": int((d < 0).sum()), "n_pos": int((d > 0).sum())}


# --------------------------------------------------------------------------- self-check
def selfcheck(F, y, g, seed=0):
    """Prove this module's one-shot FedAvg IS the repo's, on the head where the repo's applies.

    `hybrid_coefficients.extract_per_client_coefficients` + `.consensus_coefficients` is the repo's
    own size-weighted one-shot FedAvg for sklearn heads; it is hardwired to
    `LogisticRegression(max_iter=5000)`, so the comparison is run against that estimator.
    """
    from tomato_fl.hybrid_coefficients import (consensus_coefficients,
                                               extract_per_client_coefficients)
    tr, _ = infed_split(y, g, seed)
    clients = [str(c) for c in np.unique(g)]
    tr_idx = {str(c): np.where((g == c) & tr)[0] for c in np.unique(g)}
    keys = list(range(F.shape[1]))
    coefs, ints, (gm, gs) = extract_per_client_coefficients(F, y, tr_idx, clients, keys)
    sizes = {c: len(tr_idx[c]) for c in clients}
    repo_coef, used = consensus_coefficients(coefs, keys, sizes)
    repo_b = sum(ints[c] * sizes[c] for c in used) / sum(sizes[c] for c in used)

    gmean, gstd = federated_standardizer(F, tr_idx, clients)
    mine_c, mine_i, ws = [], [], []
    for c in clients:
        idx = tr_idx[c]
        m = LogisticRegression(max_iter=5000).fit((F[idx] - gmean) / gstd, y[idx])
        mine_c.append(m.coef_[0]); mine_i.append(float(m.intercept_[0])); ws.append(len(idx))
    w = np.asarray(ws, float)
    mine_coef = np.average(np.asarray(mine_c), axis=0, weights=w)
    mine_b = float(np.average(np.asarray(mine_i), weights=w))
    return {"max_abs_coef_diff": float(np.abs(repo_coef - mine_coef).max()),
            "abs_intercept_diff": float(abs(repo_b - mine_b)),
            "max_abs_gmean_diff": float(np.abs(gm - gmean).max()),
            "max_abs_gstd_diff": float(np.abs(gs - gstd).max()),
            "n_clients": len(used)}


# --------------------------------------------------------------------------- driver
def build_reps(X, wl):
    reps, meta = {}, {}
    for r in BASE_REPS:
        F = np.nan_to_num(np.asarray(feature_sets(TASK, X, wl, [r])[r][0], float),
                          nan=0.0, posinf=0.0, neginf=0.0)
        reps[r] = F
        meta[r] = {"n_features": int(F.shape[1]), "source": "research_loop.sweep._BASE_SETS[%r]" % r}
    F, _describes, bhash, src = build_bank(LLM_REP, X, wl)
    reps[LLM_REP] = F
    meta[LLM_REP] = {"n_features": int(F.shape[1]), "source": src, "bank_hash": bhash}
    return reps, meta


def main(nseeds=10, do_selfcheck=True):
    seeds = list(range(nseeds))
    X, y, g, wl, primary = load_task(TASK)
    reps, repmeta = build_reps(X, wl)
    sizes = {str(c): int((g == c).sum()) for c in np.unique(g)}
    print("=== exp_045 milk in-fed centralized vs one-shot FedAvg | n=%d pos=%.4f | clients %s ==="
          % (len(y), y.mean(), sizes), flush=True)

    art = {"exp": "exp_045_infed_federation_cost", "producer": PRODUCER, "task": TASK,
           "protocol": "in-fed per-client stratified 70/30 (exp_020_model_benchmark.infed mask)",
           "leaderboard_is_centralized": True, "seeds": seeds, "heads": list(HEADS),
           "client_sizes": sizes, "representations": repmeta, "env": env_stamp(), "cells": {}}

    if do_selfcheck:
        art["selfcheck_vs_repo_fedavg"] = selfcheck(reps["smooth"], y, g)
        print("selfcheck vs hybrid_coefficients FedAvg:", art["selfcheck_vs_repo_fedavg"], flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "metrics.json")
    for head in HEADS:
        for rep in list(BASE_REPS) + [LLM_REP]:
            t0 = time.time()
            rows = [cell(reps[rep], y, g, head, s) for s in seeds]
            rec = {a: [r[a] for r in rows]
                   for a in ("cent", "cent_fedstd", "fed_size", "fed_unif", "fed_rand")}
            rec["n_features"] = repmeta[rep]["n_features"]
            rec["fed_cost_size"] = paired(rec["fed_size"], rec["cent_fedstd"])
            rec["fed_cost_unif"] = paired(rec["fed_unif"], rec["cent_fedstd"])
            rec["fed_cost_rand"] = paired(rec["fed_rand"], rec["cent_fedstd"])
            # the part of the cost that is CLIENT SHIFT rather than n/8-rows-per-model
            rec["shift_component"] = paired(rec["fed_size"], rec["fed_rand"])
            rec["cent_vs_committed"] = paired(rec["cent_fedstd"], rec["cent"])
            rec["sec"] = round(time.time() - t0, 1)
            art["cells"]["%s|%s" % (head, rep)] = rec
            atomic_write(path, art)
            print("  %-12s %-15s nf=%4d  cent=%.4f fedstd=%.4f  fed_size=%.4f fed_unif=%.4f "
                  "fed_rand=%.4f  d_size=%+.4f (p=%.2g)  shift=%+.4f (p=%.2g)  [%.0fs]"
                  % (head, rep, rec["n_features"], np.mean(rec["cent"]), np.mean(rec["cent_fedstd"]),
                     np.mean(rec["fed_size"]), np.mean(rec["fed_unif"]), np.mean(rec["fed_rand"]),
                     rec["fed_cost_size"]["mean"], rec["fed_cost_size"]["p"],
                     rec["shift_component"]["mean"], rec["shift_component"]["p"],
                     rec["sec"]), flush=True)

    # --- claim (b): does the federation cost track feature count?
    art["spearman"] = {}
    for head in HEADS:
        for wkey in ("size", "unif", "rand"):
            names = list(BASE_REPS) + [LLM_REP]
            nf = np.array([art["cells"]["%s|%s" % (head, r)]["n_features"] for r in names], float)
            cost = np.array([art["cells"]["%s|%s" % (head, r)]["fed_cost_%s" % wkey]["mean"]
                             for r in names], float)
            rho, p = stats.spearmanr(nf, cost)
            keep = [i for i, r in enumerate(names) if r != "pairwise_brute"]
            rho2, p2 = stats.spearmanr(nf[keep], cost[keep])
            keep2 = [i for i, r in enumerate(names) if r not in ("pairwise_brute", "dsl_bank")]
            rho3, p3 = stats.spearmanr(nf[keep2], cost[keep2])
            art["spearman"]["%s|%s" % (head, wkey)] = {
                "reps": names, "n_features": nf.tolist(), "cost": cost.tolist(),
                "rho_all": float(rho), "p_all": float(p), "n_all": len(names),
                "rho_drop_pairwise_brute": float(rho2), "p_drop_pairwise_brute": float(p2),
                "n_drop": len(keep),
                "rho_drop_two_largest": float(rho3), "p_drop_two_largest": float(p3),
                "n_drop_two": len(keep2)}

    # --- claim (5): LLM bank vs pairwise_brute, centralized and federated, paired on seeds
    art["llm_vs_brute"] = {}
    for head in HEADS:
        L = art["cells"]["%s|%s" % (head, LLM_REP)]
        B = art["cells"]["%s|pairwise_brute" % head]
        rec = {"centralized": paired(L["cent"], B["cent"]),
               "centralized_fedstd": paired(L["cent_fedstd"], B["cent_fedstd"]),
               "federated_size": paired(L["fed_size"], B["fed_size"]),
               "federated_unif": paired(L["fed_unif"], B["fed_unif"]),
               "federated_rand": paired(L["fed_rand"], B["fed_rand"])}
        # THE CLAIM IS AN INTERACTION, so it needs an interaction test: is the LLM-minus-brute gap
        # actually DIFFERENT under federation, or is "significant centrally, n.s. federated" just
        # the federated arm being noisier? Per seed, d_fed - d_cent, paired.
        dc = np.array(L["cent_fedstd"]) - np.array(B["cent_fedstd"])
        for k, arm in (("interaction_size", "fed_size"), ("interaction_unif", "fed_unif")):
            rec[k] = paired(np.array(L[arm]) - np.array(B[arm]), dc)
        art["llm_vs_brute"][head] = rec

    # --- the leaderboard convention is BEST HEAD PER REPRESENTATION, not a fixed head. Redo the
    # headline comparison that way, per seed, so the choice of logistic_l2 is not doing the work.
    art["llm_vs_brute_besthead"] = {}
    for arm in ("cent_fedstd", "fed_size", "fed_unif"):
        best = {}
        for r in (LLM_REP, "pairwise_brute"):
            M = np.array([art["cells"]["%s|%s" % (h, r)][arm] for h in HEADS])   # (heads, seeds)
            hi = int(np.argmax(M.mean(axis=1)))
            best[r] = {"head": HEADS[hi], "per_seed": M[hi].tolist()}
        art["llm_vs_brute_besthead"][arm] = {
            "llm_head": best[LLM_REP]["head"], "brute_head": best["pairwise_brute"]["head"],
            "stat": paired(best[LLM_REP]["per_seed"], best["pairwise_brute"]["per_seed"])}

    atomic_write(path, art)
    print("JSON ->", path, flush=True)
    return art


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(nseeds=int(a[0]) if a else 10, do_selfcheck=True)
