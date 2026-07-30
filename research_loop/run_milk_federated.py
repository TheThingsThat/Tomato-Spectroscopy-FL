"""The committed producer for the paper's MILK / IN-FED / FEDERATED numbers. 0-API.

READ THIS FIRST — THE LEADERBOARD IS NOT FEDERATED. Every milk in-fed number the project has
published so far is a CENTRALIZED number. `sweep.infed` (research_loop/sweep.py:310) and
`exp_020_model_benchmark.infed` (research_loop/exp_020_model_benchmark.py:123) both build a
per-client stratified 70/30 mask and then fit ONE POOLED sklearn head on `F[tr]`, where `tr` spans
every client; `make_figbench.py` imports both functions verbatim (research_loop/make_figbench.py:61).
So `00_eda/figbench_gptoss_milk.json` (0.7498) and all twelve
`experiments/exp_020_model_benchmark/bench_milk_*.json` are centralized. "Federated" in those
artifacts means ONLY that the 70/30 split is stratified per client — no client ever keeps its rows,
no model is ever averaged. The paper must not repeat that misdescription. This script adds the arm
that was missing: identical splits, identical heads, identical test rows, model fitted WITHOUT
pooling.

WHAT THE RESULT ACTUALLY IS (stated up front so nobody mines this artifact for a nicer story):

  1. Federation costs AUC everywhere. On 39/39 (representation x deterministic head) cells,
     one-shot FedAvg scores below its matched centralized control, under both size- and
     uniform-weighted aggregation.

  2. BUT ~86% OF THAT IS NOT FEDERATION. The `*_iid` arms reshuffle client membership among the
     training rows, preserving client sizes and destroying week-to-week heterogeneity. They
     reproduce most of the loss. What is being measured is mostly the price of fitting 8 models on
     n/8 rows each and averaging them — a sample-splitting effect that exists under perfect IID —
     not a distribution-shift effect. Only `fed - fed_iid` is attributable to client shift, and it
     is individually significant in a small minority of cells.

  3. "FEDERATION COST SCALES WITH DIMENSIONALITY" DOES NOT SURVIVE. It holds on a hand-picked
     7-representation subset (rho=0.857, p=0.014). Across all 13 representations on the same head
     (logistic_l2, size-weighted) it is rho~-0.3, p~0.3, and it dies on the drop-`pairwise_brute`
     leverage check even within the original 7. The `dimensionality` block below reports every
     (algorithm x weighting) combination with both leverage checks so the failure is on the record.

  4. "COMPACTNESS BUYS FEDERATION ROBUSTNESS" IS CONTRADICTED BY ITS OWN MEASUREMENT. The
     `llm_bank_robustness_rank` block ranks all 13 representations by how little they lose under
     federation. The compact 89-feature LLM bank lands in the WORSE half in every arm — it loses
     more than several 256-feature classical representations. The apparent LLM/`pairwise_brute`
     convergence under federation comes from `pairwise_brute` collapsing, not from the LLM bank
     being robust.

  5. THE ONE THING THAT IS REAL is an interaction, and it is head-dependent: the
     LLM-minus-`pairwise_brute` gap narrows under FedAvg on logistic_l2 and ridge, and REVERSES on
     lda (where the LLM bank wins centrally). Under the leaderboard's own best-head-per-
     representation convention the centralized gap is not even significant. See `llm_vs_brute`.

ROBUSTNESS ACROSS FEDERATED ALGORITHMS — the point of the `multiround` block. One-shot coefficient
averaging is the repo's federated primitive for sklearn heads (`evaluation.fedavg_logistic_cold_transfer`,
`run_arnab_multiseed.fedavg_logistic_infed`, `hybrid_coefficients.consensus_coefficients`), but a
referee will (correctly) ask whether any dimensionality story is an artifact of doing exactly one
communication round. `tomato_fl.federated_nn.federated_train` runs genuine multi-round FedAvg and
FedProx — it cannot carry an LDA or a RidgeClassifier, so it runs its own torch logistic head. We
sweep rounds in {1, 5, 30} plus FedProx(mu=0.01) at 30 rounds, EACH against its own matched
centralized control (the same trainer, same rounds, same local epochs, with a single pooled
client), so the comparison isolates partitioning rather than optimizer budget. If a relationship
appears only at one round count, it is a one-shot artifact and is scoped as such. The low round
counts are deliberately UNCONVERGED — `multiround_convergence` reports how far each pooled control
sits below the sklearn centralized fit on the same rows, so a reader can see that an r1 gap is an
optimizer transient and read the federation cost off the converged column.

THE FIVE ONE-SHOT ARMS (identical split, identical head class, identical test rows):
  cent         — the committed protocol verbatim: roster Pipeline(StandardScaler, head) on F[tr].
                 The fidelity gate proves this arm equals the committed artifacts to 4dp.
  cent_fedstd  — one head on the pooled training rows, but standardized with `federated_standardizer`
                 and scored by its raw decision function. Matched control: that standardizer's
                 law-of-total-variance mean/var is algebraically StandardScaler's on the same
                 pooled rows, so cent_fedstd ~ cent, and any cent_fedstd -> fed gap is attributable
                 to WEIGHT AVERAGING alone rather than to the scaler or the scoring convention.
  fed_size     — one-shot FedAvg, client weights proportional to n_train_c (canonical FedAvg, and
                 what every existing helper in this repo uses).
  fed_unif     — the same with uniform weights. Reported because milk's week-clients are wildly
                 unbalanced (W1=316 rows vs W4=59), so the weighting is a real degree of freedom.
  fed_iid      — THE DECISIVE CONTROL described in (2) above.

HEADS ARE DETERMINISTIC ONLY. `lda`, `ridge`, `logistic_l2` are three of the thirteen roster heads
that reproduce exactly in this environment; the ten stochastic heads are excluded so nothing here
rests on a cell a concurrent bench regeneration could move. All three are linear, which is what
makes coefficient averaging meaningful at all.

MANDATORY SENSITIVITY DISCLOSURE. The published bank (hash e420795d852a8a51, 89 features) is the
committed, hash-identified artifact and is kept as the point estimate here even though it is the
WORST of 12 independent generation draws — claims built on it under-state. But the between-draw sd
of in-fed AUC is 0.0110, and several gaps quoted from this artifact are SMALLER than that. The
`generation_noise` block computes the ratio for every headline gap; any claim quoted from here must
carry it.

Run: PYTHONPATH=. .venv/bin/python research_loop/run_milk_federated.py [nseeds] [--check] [--fast]
     --check recomputes and diffs against the committed artifact WITHOUT writing, exiting 1 on any
     divergence (the make_figbench.py convention). --fast skips the multi-round torch block.
     ~45 min for the default 10 seeds; the multi-round block is ~70% of that.
Out: 00_eda/milk_federated.json   (idempotent — same inputs, same file)
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score

from research_loop.exp_020_model_benchmark import env_stamp
from research_loop.make_figbench import build_bank
from research_loop.models import make_all_models
from research_loop.sweep import feature_sets, load_task
from tomato_fl.federated_nn import FedConfig, federated_standardizer, federated_train
from tomato_fl.run_io import atomic_write

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT_PATH = os.path.join(REPO, "00_eda", "milk_federated.json")
PRODUCER = "research_loop/run_milk_federated.py"

TASK = "milk"
TEST_FRAC = 0.3

# `make_all_models` builds the whole 23-head roster on every call, and one unused head
# (PassiveAggressiveClassifier) is deprecated in sklearn 1.8 — so a full run emits ~800 identical
# FutureWarnings that bury the progress log. Silencing only that class keeps the log readable
# without hiding anything the measured heads could raise.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.utils.deprecation")

#: the twelve `sweep._BASE_SETS` representations plus the published LLM band-math bank.
BASE_REPS = ("raw", "wavelet", "bspline", "known", "dsl_bank", "smooth", "gsmooth",
             "snv", "sg1", "sg2", "contrem", "pairwise_brute")
LLM_REP = "gptoss_milk"
ALL_REPS = list(BASE_REPS) + [LLM_REP]

#: bare estimators matching the INNER step of the roster pipelines in `models.make_all_models`.
#: The roster wraps each in a StandardScaler; here standardization is done globally (federated) and
#: explicitly, so the pipeline wrapper would double-scale.
BARE_HEADS = {
    "logistic_l2": lambda: LogisticRegression(max_iter=3000),
    "ridge": lambda: RidgeClassifier(),
    "lda": lambda: LinearDiscriminantAnalysis(),
}
HEADS = tuple(BARE_HEADS)

ONESHOT_ARMS = ("cent", "cent_fedstd", "fed_size", "fed_unif", "fed_iid")

#: (arm_suffix, rounds, strategy, iid). Each fed arm is paired with `cent_r<rounds>`: the SAME
#: trainer with one pooled client, so a fed-vs-cent difference cannot be an optimizer-budget
#: difference. Rounds are swept because a dimensionality claim that holds only at rounds=1 is a
#: statement about one-shot averaging, not about federation.
MR_ROUNDS = (1, 5, 30)
MR_LOCAL_EPOCHS = 5
MR_MU = 0.01

#: between-draw sd of in-fed AUC over the 12 independent generation draws of the milk band-math
#: bank. Every gap claimed from this artifact is reported as a multiple of it.
GENERATION_SD_INFED = 0.0110

#: committed cells the `cent` arm must reproduce to 4dp, else this script is not measuring the
#: published protocol. Values are 5-seed (0-4) means of `infed_auc`.
FIDELITY_CELLS = (
    ("gptoss_milk", "lda", 0.7498, "00_eda/figbench_gptoss_milk.json"),
    ("gptoss_milk", "logistic_l2", 0.7215, "00_eda/figbench_gptoss_milk.json"),
    ("dsl_bank", "ridge", 0.7577, "exp_020_model_benchmark/bench_milk_dsl_bank.json"),
    ("smooth", "lda", 0.7400, "exp_020_model_benchmark/bench_milk_smooth.json"),
    ("pairwise_brute", "ridge", 0.7667, "exp_020_model_benchmark/bench_milk_pairwise_brute.json"),
)


# --------------------------------------------------------------------------- protocol
def infed_split(y, g, seed, tf=TEST_FRAC):
    """The committed in-fed mask, re-derived from `exp_020_model_benchmark.infed` (line 123).

    Per client, per class, draw `max(1, round(tf*n))` test rows with `default_rng(seed)`; train is
    the complement. Re-derived rather than imported because `infed` fuses the split with the fit and
    returns only metrics — but `FIDELITY_CELLS` proves the re-derivation is byte-faithful.
    """
    rng = np.random.default_rng(seed)
    te = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
    return ~te, te


def shuffled_groups(g, tr, seed):
    """Client labels permuted among the TRAINING rows only; sizes preserved, membership random.

    Test rows keep their true client so the pooled test set and the per-client breakdown are
    unchanged — the IID arm is scored on exactly the rows every other arm is scored on.
    """
    gr = np.array(g, copy=True)
    idx = np.where(tr)[0]
    gr[idx] = np.random.default_rng(1000 + seed).permutation(gr[idx])
    return gr


def per_client_auc(y, g, te, score):
    """AUC restricted to each client's own test rows; NaN where that client is single-class."""
    out = {}
    for c in np.unique(g):
        m = te & (g == c)
        yy = y[m]
        out[str(c)] = (float(roc_auc_score(yy, score[m])) if len(np.unique(yy)) == 2
                       else float("nan"))
    return out


# --------------------------------------------------------------------------- one-shot arm
def _committed_score(head, Ftr, ytr, Fte, seed):
    """The committed centralized cell: roster pipeline, roster scoring rule, ambient RNG pinned.

    The `np.random.seed` pin is what `exp_020.bench_head` and `make_figbench.run_bank` do; four
    roster heads read numpy's GLOBAL RNG during fit, so without it a cell depends on head order.
    None of the three heads here is among them, but the pin keeps this arm literally identical to
    the committed code path rather than merely equivalent.
    """
    np.random.seed(seed)
    m = make_all_models(seed)[head]
    m.fit(Ftr, ytr)
    if hasattr(m, "predict_proba"):
        return np.asarray(m.predict_proba(Fte)[:, 1], float)
    return np.asarray(m.decision_function(Fte), float)


def _linear_params(head, Fs, ys):
    """Fit a bare linear head on already-standardized rows; return (coef, intercept) for class 1."""
    m = BARE_HEADS[head]().fit(Fs, ys)
    return np.asarray(m.coef_, float).ravel().copy(), float(np.asarray(m.intercept_).ravel()[0])


def _fedavg_oneshot(F, y, g, tr, head, weighting):
    """One round of FedAvg. Returns (coef, intercept, gmean, gstd) or None if no client can fit.

    Only per-client (count, mean, var) summaries and per-client (coef, intercept) ever leave a
    client — no raw rows are pooled, which is the whole point of the arm.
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
        coefs.append(co)
        ints.append(b)
        ws.append(len(idx) if weighting == "size" else 1.0)
    if not coefs:
        return None
    w = np.asarray(ws, float)
    return (np.average(np.asarray(coefs), axis=0, weights=w),
            float(np.average(np.asarray(ints), weights=w)), gmean, gstd)


def oneshot_cell(F, y, g, head, seed):
    """All five one-shot arms on one (representation, head, seed). Returns (aucs, per_client)."""
    tr, te = infed_split(y, g, seed)
    aucs, pcl = {}, {}

    s = _committed_score(head, F[tr], y[tr], F[te], seed)
    full = np.zeros(len(y))
    full[te] = s
    aucs["cent"] = float(roc_auc_score(y[te], s))
    pcl["cent"] = per_client_auc(y, g, te, full)

    clients = list(np.unique(g))
    tr_idx = {c: np.where((g == c) & tr)[0] for c in clients}
    gmean, gstd = federated_standardizer(F, tr_idx, clients)
    co, b = _linear_params(head, (F[tr] - gmean) / gstd, y[tr])
    full = np.zeros(len(y))
    full[te] = ((F[te] - gmean) / gstd) @ co + b
    aucs["cent_fedstd"] = float(roc_auc_score(y[te], full[te]))
    pcl["cent_fedstd"] = per_client_auc(y, g, te, full)

    for gg, wname, key in ((g, "size", "fed_size"), (g, "uniform", "fed_unif"),
                           (shuffled_groups(g, tr, seed), "size", "fed_iid")):
        r = _fedavg_oneshot(F, y, gg, tr, head, wname)
        if r is None:
            aucs[key] = float("nan")
            pcl[key] = {str(c): float("nan") for c in clients}
            continue
        full = np.zeros(len(y))
        full[te] = ((F[te] - r[2]) / r[3]) @ r[0] + r[1]
        aucs[key] = float(roc_auc_score(y[te], full[te]))
        pcl[key] = per_client_auc(y, g, te, full)
    return aucs, pcl


# --------------------------------------------------------------------------- multi-round arm
def _mr_score(F, y, tr_idx, clients, te, cfg):
    m = federated_train(F, y, tr_idx, clients, cfg)
    return np.asarray(m.predict_proba(F[te])[:, 1], float)


def multiround_cell(F, y, g, seed):
    """Multi-round FedAvg / FedProx vs a matched centralized control, at each round count.

    `cent_r<R>` is the SAME trainer with a single pooled client and the same (rounds, local_epochs),
    so `fed_r<R> - cent_r<R>` isolates the partitioning. It is NOT the same number of gradient
    steps as the federated arm (8 clients each take steps on their own rows), which is intrinsic to
    FedAvg and is exactly why the control has to be the same trainer rather than sklearn.
    """
    tr, te = infed_split(y, g, seed)
    clients = [str(c) for c in np.unique(g)]
    tr_idx = {str(c): np.where((g == c) & tr)[0] for c in np.unique(g)}
    pooled = {"all": np.where(tr)[0]}
    gi = shuffled_groups(g, tr, seed)
    iid_idx = {str(c): np.where((gi == c) & tr)[0] for c in np.unique(gi)}

    def cfg(rounds, strategy="fedavg"):
        return FedConfig(strategy=strategy, model="logistic", rounds=rounds,
                         local_epochs=MR_LOCAL_EPOCHS, mu=MR_MU, seed=seed)

    aucs, pcl = {}, {}

    def record(key, score):
        full = np.zeros(len(y))
        full[te] = score
        aucs[key] = float(roc_auc_score(y[te], score))
        pcl[key] = per_client_auc(y, g, te, full)

    for R in MR_ROUNDS:
        record("cent_r%d" % R, _mr_score(F, y, pooled, ["all"], te, cfg(R)))
        record("fed_r%d" % R, _mr_score(F, y, tr_idx, clients, te, cfg(R)))
    Rmax = MR_ROUNDS[-1]
    record("fedprox_r%d" % Rmax, _mr_score(F, y, tr_idx, clients, te, cfg(Rmax, "fedprox")))
    record("fed_iid_r%d" % Rmax, _mr_score(F, y, iid_idx, clients, te, cfg(Rmax)))
    return aucs, pcl


def mr_arm_pairs():
    """(fed_arm, matched_cent_arm, label) for every multi-round comparison."""
    Rmax = MR_ROUNDS[-1]
    pairs = [("fed_r%d" % R, "cent_r%d" % R, "fedavg_r%d" % R) for R in MR_ROUNDS]
    pairs.append(("fedprox_r%d" % Rmax, "cent_r%d" % Rmax, "fedprox_r%d" % Rmax))
    pairs.append(("fed_iid_r%d" % Rmax, "cent_r%d" % Rmax, "fedavg_iid_r%d" % Rmax))
    return pairs


# --------------------------------------------------------------------------- statistics
def paired(a, b):
    """Paired-on-seed summary of (a - b): mean, 95% CI, t-test, Wilcoxon, sign counts."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = int(len(d))
    m, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, n - 1))
    t, p = stats.ttest_rel(np.asarray(a, float), np.asarray(b, float))
    try:
        wp = float(stats.wilcoxon(d).pvalue)
    except Exception:                                   # zero-variance / all-ties
        wp = float("nan")
    return {"n": n, "mean": m, "sd": sd, "ci_lo": m - tcrit * se, "ci_hi": m + tcrit * se,
            "t": float(t), "p": float(p), "p_wilcoxon": wp,
            "n_neg": int((d < 0).sum()), "n_pos": int((d > 0).sum())}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    n = len(p)
    adj = np.empty(n)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (n - i) * p[j])
        adj[j] = min(1.0, run)
    return adj.tolist()


def spearman_with_leverage(nf, loss, names):
    """Spearman(n_features, federation LOSS) plus the two leverage checks a referee will run.

    LOSS is cent - fed, so POSITIVE loss = federation costs AUC and POSITIVE rho = "wider
    representations lose more", the direction the compactness story needs. `pairwise_brute` (2460
    features) is an extreme x-leverage point on a 13-point rank correlation, and `dsl_bank` (576) is
    the next one; a relationship that only exists with them in is a two-point relationship.
    """
    nf, loss = np.asarray(nf, float), np.asarray(loss, float)
    out = {"reps": list(names), "n_features": nf.tolist(), "loss": loss.tolist()}
    for key, drop in (("all", ()), ("drop_pairwise_brute", ("pairwise_brute",)),
                      ("drop_two_largest", ("pairwise_brute", "dsl_bank"))):
        keep = [i for i, r in enumerate(names) if r not in drop]
        rho, p = stats.spearmanr(nf[keep], loss[keep])
        out[key] = {"n": len(keep), "rho": float(rho), "p": float(p)}
    return out


# --------------------------------------------------------------------------- self-check
def selfcheck_fedavg(F, y, g, seed=0):
    """Prove this module's one-shot FedAvg IS the repo's, on the head where the repo's applies.

    `hybrid_coefficients.extract_per_client_coefficients` + `.consensus_coefficients` is the repo's
    own size-weighted one-shot FedAvg for sklearn heads. It is hardwired to
    `LogisticRegression(max_iter=5000)`, so the comparison uses that estimator. Expected: exact 0.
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
    mc, mi, ws = [], [], []
    for c in clients:
        idx = tr_idx[c]
        m = LogisticRegression(max_iter=5000).fit((F[idx] - gmean) / gstd, y[idx])
        mc.append(m.coef_[0])
        mi.append(float(m.intercept_[0]))
        ws.append(len(idx))
    w = np.asarray(ws, float)
    return {"max_abs_coef_diff": float(np.abs(repo_coef - np.average(np.asarray(mc), 0, weights=w)).max()),
            "abs_intercept_diff": float(abs(repo_b - float(np.average(np.asarray(mi), weights=w)))),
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
        meta[r] = {"n_features": int(F.shape[1]),
                   "source": "research_loop.sweep._BASE_SETS[%r]" % r}
    F, _describes, bhash, src = build_bank(LLM_REP, X, wl)
    reps[LLM_REP] = F
    meta[LLM_REP] = {"n_features": int(F.shape[1]), "source": src, "bank_hash": bhash}
    return reps, meta


def analyse(art):
    """Everything derived from the per-seed cells. Kept separate so it can be re-derived alone."""
    reps = ALL_REPS
    nf = [art["representations"][r]["n_features"] for r in reps]
    A = {}

    # --- federation cost per arm, with Holm across the 13 representations
    cost, dim, rank = {}, {}, {}
    arms = ([("oneshot|%s|%s" % (h, w), "oneshot", h, "fed_%s" % w, "cent_fedstd")
             for h in HEADS for w in ("size", "unif", "iid")]
            + [("multiround|torch_logistic|%s" % lab, "multiround", "torch_logistic", fed, cen)
               for fed, cen, lab in mr_arm_pairs()])
    for label, block, head, fed_arm, cent_arm in arms:
        rows = {}
        for r in reps:
            c = art[block]["%s|%s" % (head, r)]
            rows[r] = paired(c[cent_arm], c[fed_arm])      # cent - fed => positive == a LOSS
        adj = holm([rows[r]["p"] for r in reps])
        for r, a in zip(reps, adj):
            rows[r]["p_holm"] = float(a)
        cost[label] = {"fed_arm": fed_arm, "cent_arm": cent_arm, "per_rep": rows,
                       "n_reps_loss": int(sum(rows[r]["mean"] > 0 for r in reps)),
                       "n_reps_significant": int(sum(rows[r]["p"] < 0.05 for r in reps)),
                       "n_reps_significant_holm": int(sum(rows[r]["p_holm"] < 0.05 for r in reps))}
        losses = [rows[r]["mean"] for r in reps]
        dim[label] = spearman_with_leverage(nf, losses, reps)
        # rank 1 == smallest loss == most federation-robust. The compactness story predicts the
        # 89-feature LLM bank near 1; it is not.
        order = list(np.argsort(losses))
        rank[label] = {"llm_rank": int(order.index(reps.index(LLM_REP)) + 1), "n_reps": len(reps),
                       "llm_loss": float(losses[reps.index(LLM_REP)]),
                       "ranked_reps": [reps[i] for i in order]}
    A["federation_cost"] = cost
    A["dimensionality"] = dim
    A["llm_bank_robustness_rank"] = rank

    # --- how much of the "federation cost" survives destroying client heterogeneity
    dec = {}
    for head in HEADS:
        for r in reps:
            c = art["oneshot"]["%s|%s" % (head, r)]
            tot = paired(c["cent_fedstd"], c["fed_size"])
            iid = paired(c["cent_fedstd"], c["fed_iid"])
            shift = paired(c["fed_iid"], c["fed_size"])
            dec["%s|%s" % (head, r)] = {
                "total_loss": tot["mean"], "iid_component": iid["mean"],
                "shift_component": shift["mean"], "shift_p": shift["p"],
                "iid_fraction": float(iid["mean"] / tot["mean"]) if tot["mean"] else float("nan")}
    fr = [v["iid_fraction"] for v in dec.values() if np.isfinite(v["iid_fraction"])]
    A["iid_decomposition"] = {
        "per_cell": dec, "median_iid_fraction": float(np.median(fr)),
        "n_cells_shift_significant": int(sum(v["shift_p"] < 0.05 and v["shift_component"] > 0
                                             for v in dec.values())),
        "n_cells": len(dec),
        "interpretation": ("iid_fraction is the share of the federation loss reproduced by RANDOM "
                           "clients of the same sizes; only shift_component is attributable to "
                           "week-to-week distribution shift.")}

    # --- the headline comparison, per head and under the leaderboard's own best-head convention
    lvb = {}
    for head in HEADS:
        L = art["oneshot"]["%s|%s" % (head, LLM_REP)]
        B = art["oneshot"]["%s|pairwise_brute" % head]
        rec = {a: paired(L[a], B[a]) for a in ONESHOT_ARMS}
        # The claim is an INTERACTION ("significant centrally, n.s. federated"), and a
        # non-significant federated gap is not evidence of a smaller gap — it can just be a noisier
        # arm. So test the difference of differences directly, paired on seed.
        dc = np.array(L["cent_fedstd"]) - np.array(B["cent_fedstd"])
        for arm in ("fed_size", "fed_unif"):
            rec["interaction_%s" % arm] = paired(np.array(L[arm]) - np.array(B[arm]), dc)
        lvb[head] = rec
    for fed, cen, lab in mr_arm_pairs():
        L = art["multiround"]["torch_logistic|%s" % LLM_REP]
        B = art["multiround"]["torch_logistic|pairwise_brute"]
        lvb["torch_logistic|%s" % lab] = {"federated": paired(L[fed], B[fed]),
                                          "centralized": paired(L[cen], B[cen])}
    A["llm_vs_brute"] = lvb

    # the leaderboard picks the best head per representation, so pinning both representations to
    # one head is not the published convention. Redo it that way, per seed.
    bh = {}
    for arm in ("cent_fedstd", "fed_size", "fed_unif"):
        best = {}
        for r in (LLM_REP, "pairwise_brute"):
            M = np.array([art["oneshot"]["%s|%s" % (h, r)][arm] for h in HEADS])
            hi = int(np.argmax(M.mean(axis=1)))
            best[r] = {"head": HEADS[hi], "mean": float(M[hi].mean()), "per_seed": M[hi].tolist()}
        bh[arm] = {"llm": best[LLM_REP], "brute": best["pairwise_brute"],
                   "stat": paired(best[LLM_REP]["per_seed"], best["pairwise_brute"]["per_seed"])}
    A["llm_vs_brute_besthead"] = bh

    # --- is the torch arm even converged? A fed-vs-cent difference at a round count where NEITHER
    # arm has converged is an optimizer transient, not a federation cost. Compare the pooled
    # control at each round count against the sklearn centralized number on the same rows.
    conv = {}
    for r in reps:
        m = art["multiround"]["torch_logistic|%s" % r]
        ref = float(np.mean(art["oneshot"]["logistic_l2|%s" % r]["cent_fedstd"]))
        conv[r] = {"sklearn_cent_logistic_l2": ref,
                   **{"torch_cent_r%d" % R: float(np.mean(m["cent_r%d" % R])) for R in MR_ROUNDS},
                   "shortfall_at_max_rounds": ref - float(np.mean(m["cent_r%d" % MR_ROUNDS[-1]]))}
    A["multiround_convergence"] = {
        "per_rep": conv,
        "note": ("torch_cent_r<R> is the pooled-client control of the multi-round trainer; the "
                 "sklearn column is the same data fitted to convergence. Low round counts are "
                 "deliberately UNCONVERGED and are included to show that the fed-vs-cent gap is "
                 "round-dependent — read the r%d column, not r1, as the federation cost."
                 % MR_ROUNDS[-1])}

    # --- MANDATORY: every quoted gap as a multiple of generation noise
    gaps = {
        "llm_minus_brute_centralized_logistic_l2": abs(lvb["logistic_l2"]["cent_fedstd"]["mean"]),
        "llm_minus_brute_federated_logistic_l2": abs(lvb["logistic_l2"]["fed_size"]["mean"]),
        "llm_minus_brute_centralized_besthead": abs(bh["cent_fedstd"]["stat"]["mean"]),
        "llm_minus_brute_federated_besthead": abs(bh["fed_size"]["stat"]["mean"]),
    }
    A["generation_noise"] = {
        "between_draw_sd_infed": GENERATION_SD_INFED,
        "n_draws": 12,
        "point_estimate_bank": "published bank e420795d852a8a51 (worst of 12 draws) — kept on "
                               "purpose; claims built on it under-state.",
        "gap_over_sd": {k: float(v / GENERATION_SD_INFED) for k, v in gaps.items()},
        "gap": gaps,
        "rule": "any gap below 1.0x is finer than draw-to-draw generation noise and must be "
                "reported as such wherever it is quoted."}
    return A


def run(nseeds=10, do_multiround=True, verbose=True):
    seeds = list(range(nseeds))
    t_all = time.time()
    X, y, g, wl, primary = load_task(TASK)
    reps, repmeta = build_reps(X, wl)
    sizes = {str(c): int((g == c).sum()) for c in np.unique(g)}

    art = {
        "exp": "run_milk_federated", "producer": PRODUCER, "task": TASK, "primary": primary,
        "n_rows": int(len(y)), "pos_rate": float(y.mean()),
        "majority_acc": float(max(y.mean(), 1 - y.mean())),
        "protocol": {
            "split": "in-fed per-client stratified 70/30, the exp_020_model_benchmark.infed mask",
            "test_frac": TEST_FRAC, "clients": "milk SET (week) groups", "client_sizes": sizes,
            "leaderboard_is_centralized": True,
            "leaderboard_note": ("research_loop/sweep.py:310 and "
                                 "research_loop/exp_020_model_benchmark.py:123 fit ONE POOLED head "
                                 "on F[tr] spanning every client; make_figbench.py:61 imports both "
                                 "verbatim. 'Federated' in figbench_*/bench_* means per-client "
                                 "stratified SPLITTING only."),
        },
        "seeds": seeds, "heads": list(HEADS), "oneshot_arms": list(ONESHOT_ARMS),
        "multiround": {}, "oneshot": {}, "per_client": {},
        "multiround_config": {"model": "torch logistic (federated_nn.LogisticModule)",
                              "rounds": list(MR_ROUNDS), "local_epochs": MR_LOCAL_EPOCHS,
                              "fedprox_mu": MR_MU, "aggregation": "size-weighted",
                              "matched_control": "same trainer, one pooled client, same rounds"},
        "representations": repmeta, "env": env_stamp(),
    }
    if verbose:
        print("=== milk in-fed: centralized vs federated | n=%d pos=%.4f | clients %s ==="
              % (len(y), y.mean(), sizes), flush=True)

    art["selfcheck_vs_repo_fedavg"] = selfcheck_fedavg(reps["smooth"], y, g)
    if verbose:
        print("selfcheck (this FedAvg == hybrid_coefficients FedAvg):",
              art["selfcheck_vs_repo_fedavg"], flush=True)

    # --- one-shot arm
    for head in HEADS:
        for rep in ALL_REPS:
            t0 = time.time()
            rows = [oneshot_cell(reps[rep], y, g, head, s) for s in seeds]
            key = "%s|%s" % (head, rep)
            rec = {a: [r[0][a] for r in rows] for a in ONESHOT_ARMS}
            rec["n_features"] = repmeta[rep]["n_features"]
            rec["sec"] = round(time.time() - t0, 1)
            art["oneshot"][key] = rec
            art["per_client"]["oneshot|" + key] = {
                a: {c: [r[1][a][c] for r in rows] for c in sizes} for a in ONESHOT_ARMS}
            if verbose:
                print("  oneshot %-12s %-15s nf=%4d  cent=%.4f fedstd=%.4f fed_size=%.4f "
                      "fed_unif=%.4f fed_iid=%.4f  [%.0fs]"
                      % (head, rep, rec["n_features"], np.mean(rec["cent"]),
                         np.mean(rec["cent_fedstd"]), np.mean(rec["fed_size"]),
                         np.mean(rec["fed_unif"]), np.mean(rec["fed_iid"]), rec["sec"]), flush=True)

    # --- multi-round arm
    if do_multiround:
        for rep in ALL_REPS:
            t0 = time.time()
            rows = [multiround_cell(reps[rep], y, g, s) for s in seeds]
            key = "torch_logistic|%s" % rep
            arms = list(rows[0][0])
            rec = {a: [r[0][a] for r in rows] for a in arms}
            rec["n_features"] = repmeta[rep]["n_features"]
            rec["sec"] = round(time.time() - t0, 1)
            art["multiround"][key] = rec
            art["per_client"]["multiround|" + key] = {
                a: {c: [r[1][a][c] for r in rows] for c in sizes} for a in arms}
            if verbose:
                print("  multirnd %-15s nf=%4d  " % (rep, rec["n_features"])
                      + " ".join("%s=%.4f" % (a, np.mean(rec[a])) for a in arms)
                      + "  [%.0fs]" % rec["sec"], flush=True)

    # --- fidelity gate: does the `cent` arm reproduce the committed leaderboard?
    gate = []
    for rep, head, committed, src in FIDELITY_CELLS:
        got = float(np.mean(art["oneshot"]["%s|%s" % (head, rep)]["cent"][:5]))
        gate.append({"rep": rep, "head": head, "committed": committed,
                     "recomputed": round(got, 4), "source": src,
                     "match_4dp": bool(round(got, 4) == committed)})
    art["fidelity_gate"] = {"cells": gate, "n_match": int(sum(c["match_4dp"] for c in gate)),
                            "n": len(gate),
                            "note": "5-seed (0-4) means, the committed artifacts' seed set"}
    if verbose:
        print("fidelity gate: %d/%d committed cells reproduce to 4dp"
              % (art["fidelity_gate"]["n_match"], len(gate)), flush=True)
        for c in gate:
            if not c["match_4dp"]:
                print("   MISMATCH %s|%s committed=%.4f recomputed=%.4f"
                      % (c["head"], c["rep"], c["committed"], c["recomputed"]))

    if do_multiround:
        art["analysis"] = analyse(art)
    art["wall_sec"] = round(time.time() - t_all, 1)
    return art


# --------------------------------------------------------------------------- reproduction check
#: per-seed AUC blocks `--check` diffs. `sec` / `wall_sec` are wall-clock and deliberately excluded.
CHECK_BLOCKS = ("oneshot", "multiround")


def compare(new, path, places=4):
    """Diff regenerated per-seed AUCs against the committed artifact. Returns (n, mismatches).

    A missing artifact is NOT a mismatch — there is nothing to reproduce yet — so the first write
    is not reported as a failure. `--check` on a missing artifact is a no-op that exits 0.
    """
    if not os.path.exists(path):
        return 0, []
    with open(path) as f:
        old = json.load(f)
    n, bad = 0, []
    for block in CHECK_BLOCKS:
        for key, rec in new.get(block, {}).items():
            o = old.get(block, {}).get(key)
            if o is None:
                bad.append((block, key, "ABSENT", "present"))
                continue
            for arm, vals in rec.items():
                if arm in ("sec", "n_features") or not isinstance(vals, list):
                    continue
                ov = o.get(arm)
                if ov is None or len(ov) != len(vals):
                    bad.append((block, "%s/%s" % (key, arm), ov, "len=%d" % len(vals)))
                    continue
                for i, (a, b) in enumerate(zip(ov, vals)):
                    n += 1
                    if round(float(a) - float(b), places) != 0:
                        bad.append((block, "%s/%s[%d]" % (key, arm, i), a, b))
    return n, bad


def main(nseeds=10, check=False, fast=False):
    art = run(nseeds=nseeds, do_multiround=not fast)
    n, bad = compare(art, OUT_PATH)
    if n:
        print("\nREPRODUCTION: %d/%d per-seed values match to 4dp (%.2f%%)"
              % (n - len(bad), n, 100.0 * (n - len(bad)) / n))
        for b in bad[:20]:
            print("   MISMATCH %s %s committed=%s regenerated=%s" % b)
    else:
        print("\nREPRODUCTION: NEW (no committed artifact at %s)" % OUT_PATH)
    if not check:
        atomic_write(OUT_PATH, art)
        print("JSON ->", OUT_PATH, flush=True)
    return art, len(bad)


if __name__ == "__main__":
    _pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    _art, _bad = main(nseeds=int(_pos[0]) if _pos else 10,
                      check="--check" in sys.argv[1:], fast="--fast" in sys.argv[1:])
    # --check is a VERIFICATION mode and has to fail loudly. The WRITE path exits 0 even on a diff:
    # a diff there is the expected outcome of an intentional regeneration, not an error.
    sys.exit(1 if ("--check" in sys.argv[1:] and _bad) else 0)
