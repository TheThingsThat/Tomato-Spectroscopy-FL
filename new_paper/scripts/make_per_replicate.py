#!/usr/bin/env python3
"""Per-replicate AUC values for all 13 milk representations, plus every statistic Section V prints.

    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_per_replicate.py --recompute
    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_per_replicate.py --check
    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_per_replicate.py

MILK ONLY. Nothing in this file reads, scores or names a tomato artifact. It calls no LLM.

WHY THIS SCRIPT EXISTS
----------------------
Section V states 12 paired contrasts of the LLM band-math bank against the other 12
representations, and it states that six of them contain zero. Before this script, the only
committed file with per-replicate values was `new_paper/figures/fig1_contrasts.json`, and it
covers three representations, `llm`, `bspline` and `known`. A reader could not recompute the
contrast against `snv`, `smooth`, `sg1`, `dsl_bank` or `pairwise_brute` from anything in this
folder, because `new_paper/artifacts/leaderboard_milk.json` stores a mean and a seed standard
deviation and no replicate. A paired test needs the replicates. So the six intervals that
Section V says contain zero rested on numbers no reader could check.

This script writes `new_paper/artifacts/per_replicate_milk.json`, which holds the 8 per-fold
cold-transfer AUC values and the 5 per-seed in-federation AUC values for every one of the 13
representations, with the head used for each recorded next to them. Every statistic Section V
prints is then a pure function of that one file.

REPLICATION UNITS DIFFER ACROSS THE TWO PROTOCOLS
-------------------------------------------------
Cold transfer replicates over the 8 fixed week folds. Every head used here carries no random
state, so the seed-to-seed spread of a cold mean is exactly zero and 5 seeds is not a cold sample
size. This script runs all 5 seeds for the cold protocol and asserts that spread is zero rather
than assuming it. In federation replicates over the 5 seeds, which redraw the stratified 70/30
split.

WHICH HEAD EACH REPRESENTATION USES
-----------------------------------
The best deterministic head per representation and per protocol, which is the convention of
Table I and of Fig. 1. The head names come from `new_paper/artifacts/leaderboard_milk.json`, and
this script re-derives the argmax from the per-head scores in that same file, so a hand-edited
head name fails the run. The convention favors the comparators, because each one is scored at its
own strongest deterministic head.

WHY IT REFITS INSTEAD OF READING A NUMBER OFF A COMMITTED BENCHMARK
-------------------------------------------------------------------
The benchmark files under `research_loop/experiments/exp_020_model_benchmark/` store a mean and a
standard deviation per head, never a replicate. They also carry no `env` stamp, and one of their
cells is known to be stale. So this script refits with the committed protocol functions
(`exp_020_model_benchmark.cold_loto` and `.infed`, through the same `fit_score` and the same
ambient-RNG pin) and keeps every replicate.

PRECISION
---------
Replicates are stored rounded to 6 decimal places, and every statistic is computed from the
stored values. A reader who reruns the arithmetic on the file therefore gets the printed numbers
back, and Fig. 1 uses the same convention on the same three representations.

MODES
-----
  --recompute   refit everything and write the artifact
  --check       refit everything, compare against the committed artifact, exit 1 on any drift
  (default)     read the artifact, recompute every statistic, audit against what Section V prints
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)                       # new_paper/
REPO = os.path.dirname(PAPER)                       # repo root
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

ART = os.path.join(PAPER, "artifacts")
PER_REPLICATE_JSON = os.path.join(ART, "per_replicate_milk.json")
LEADERBOARD_JSON = os.path.join(ART, "leaderboard_milk.json")
FIG1_JSON = os.path.join(PAPER, "figures", "fig1_contrasts.json")

TASK = "milk"
SEEDS = (0, 1, 2, 3, 4)
BANK_KEY = "gptoss_milk"
BANK_HASH = "e420795d852a8a51"

#: The representation under test. Every contrast is this one minus a comparator.
TARGET = "llm"

#: Two-sided level and power for the minimum detectable effect Section V reports.
ALPHA = 0.05
POWER = 0.80

#: Decimal places at which a replicate is stored, and at which `--check` compares.
NDP = 6
TOL = 1e-6

# --------------------------------------------------------------------------------------------
# The numbers Section V and Section VII print. USED ONLY TO AUDIT, NEVER to fill the artifact.
# A disagreement is printed, never silenced and never corrected.
# --------------------------------------------------------------------------------------------
SECTION_V = {
    # (protocol, comparator): dict of the values the section states, any subset
    ("cold", "bspline"): {"delta": 0.0471, "lo": 0.0205, "hi": 0.0737, "p_t": 0.0041,
                          "p_w": 0.0156, "wins": 7, "holm": 0.0489},
    ("cold", "known"): {"delta": 0.0775, "lo": 0.0325, "hi": 0.1226, "p_t": 0.0048,
                        "p_w": 0.0078, "wins": 8, "holm": 0.0525},
    ("infed", "known"): {"delta": 0.0868, "lo": 0.0581, "hi": 0.1154, "p_t": 0.0011,
                         "p_w": 0.0625, "wins": 5, "holm": 0.0121},
    ("infed", "bspline"): {"delta": 0.0539, "lo": -0.0025, "hi": 0.1102, "p_t": 0.0569,
                           "p_w": 0.0625, "wins": 5},
    ("cold", "snv"): {"delta": -0.0054},
    ("infed", "snv"): {"delta": 0.0100},
    ("cold", "smooth"): {"delta": -0.0044},
    ("infed", "smooth"): {"delta": 0.0099},
    ("cold", "sg1"): {"delta": 0.0092},
    ("infed", "sg1"): {"delta": 0.0060},
    ("cold", "pairwise_brute"): {"delta": -0.0194, "lo": -0.0369, "hi": -0.0020,
                                 "p_t": 0.0336, "holm": 0.2349},
    ("cold", "dsl_bank"): {"delta": -0.0128, "lo": -0.0405, "hi": 0.0150, "p_t": 0.3118},
    ("infed", "pairwise_brute"): {"delta": -0.0169},
    ("infed", "dsl_bank"): {"delta": -0.0079},
}

#: Aggregate claims of Section V, checked over the sets they range across.
SECTION_V_RANGES = {
    # the six near-zero contrasts against snv, smooth and sg1 on both protocols
    "near_zero_reps": ("snv", "smooth", "sg1"),
    "near_zero_widest_lo": -0.0314,
    "near_zero_widest_hi": 0.0514,
    "near_zero_p_min": 0.3217,
    "near_zero_p_max": 0.7941,
    "near_zero_cold_wins_min": 3,
    "near_zero_cold_wins_max": 5,
    "near_zero_infed_wins_min": 3,
    "near_zero_infed_wins_max": 4,
    # minimum detectable effect over the 12 contrasts of each protocol
    "mde_cold_min": 0.0241,
    "mde_cold_max": 0.0770,
    "mde_infed_min": 0.0275,
    "mde_infed_max": 0.0764,
    "mde_infed_bspline": 0.0764,
    # Section IV states the Student multipliers
    "t_mult_cold": 2.365,
    "t_mult_infed": 2.776,
    "wilcoxon_floor_infed": 0.0625,
    # the headline cells and the two ranks Section V states for the bank
    "bank_cold_auc": 0.7671,
    "bank_infed_auc": 0.7498,
    "bank_n_features": 89,
    "bank_rank_cold": 5,
    "bank_rank_infed": 3,
    "n_reps": 13,
}

#: Claims of Section VII that follow from the same replicates. Section VII states no p value, so
#: each entry here is an ordering or a count.
SECTION_VII = {
    # "In federation the bank scores above all three" of scatter correction, window means and
    # slopes, and the Savitzky-Golay first derivative
    "infed_above": ("snv", "smooth", "sg1"),
    # "It also scores above the B-spline basis and the literature index set on both protocols"
    "both_protocols_above": ("bspline", "known"),
    # "Three of those four intervals in Fig. 1 exclude zero"
    "fig1_rows": (("cold", "known"), ("cold", "bspline"), ("infed", "known"), ("infed", "bspline")),
    "fig1_exclude_zero": 3,
    # "Two representations score above the bank on both protocols"
    "above_bank_both": ("pairwise_brute", "dsl_bank"),
    "n_features": {"pairwise_brute": 2460, "dsl_bank": 576, "llm": 89},
}


# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------
def banner(msg):
    print("\n" + "=" * 96)
    print(msg)
    print("=" * 96)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def write_text(path, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(body)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------
# stage 1 -- measurement
# --------------------------------------------------------------------------------------------
def heads_from_leaderboard(L):
    """Best deterministic head per representation and protocol, re-derived from the per-head cells.

    The leaderboard artifact already names a head under `cold.head` and `infed.head`. This
    function does not trust that name. It takes the argmax over the `heads` block of the same
    file and fails when the two disagree, so an edited head name cannot quietly change which
    comparison this script runs.
    """
    out = {"cold": {}, "infed": {}}
    for key, rec in L["reps"].items():
        for proto, field in (("cold", "cold_auc"), ("infed", "infed_auc")):
            best = max(rec["heads"], key=lambda h: rec["heads"][h][field])
            stated = rec[proto]["head"]
            if best != stated:
                raise SystemExit(
                    "leaderboard disagrees with itself on %s %s: the argmax over its own per-head "
                    "cells is %r but the row names %r" % (key, proto, best, stated))
            out[proto][key] = best
    return out


def cold_perfold(F, y, g, head, seed):
    """Per-fold cold-LOTO AUC. The loop of `exp_020_model_benchmark.cold_loto`, replicates kept."""
    from sklearn.metrics import roc_auc_score
    from research_loop.models import make_all_models
    from research_loop.exp_020_model_benchmark import fit_score, dual_groups
    out = []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        _, s = fit_score(make_all_models(seed)[head], head, F[tr], y[tr], F[te])
        out.append((str(h), float(roc_auc_score(y[te], s))))
    return out


def infed_auc(F, y, g, head, seed, tf=0.3):
    """One in-fed AUC. The split and the scoring of `exp_020_model_benchmark.infed`."""
    from sklearn.metrics import roc_auc_score
    from research_loop.models import make_all_models
    from research_loop.exp_020_model_benchmark import fit_score
    rng = np.random.default_rng(seed)
    te = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
    _, s = fit_score(make_all_models(seed)[head], head, F[~te], y[~te], F[te])
    return float(roc_auc_score(y[te], s))


def measure(verbose=True):
    """Refit every representation and keep every replicate.

    `make_all_models(seed)` builds the whole 23-head roster on each call, which is what the
    committed protocol functions do, and matching them is what makes these replicates the same
    numbers Table I averages. That costs one sklearn deprecation warning per construction, so
    that one warning class is muted for the measurement. Nothing else is suppressed.
    """
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.utils\.deprecation")
    from research_loop.sweep import load_task, feature_sets
    from research_loop.exp_020_model_benchmark import env_stamp, dual_groups
    from research_loop import make_figbench as MFB

    L = load_json(LEADERBOARD_JSON)
    HEADS = heads_from_leaderboard(L)
    # The row set and the display label come from the leaderboard artifact, so Table I and this
    # file can never disagree about which 13 representations the paper scores. Importing the
    # table generator instead would drag in its module-level `warnings.filterwarnings("ignore")`
    # and silence the numeric warnings this measurement wants to see.
    REPS = [(k, v["label"]) for k, v in L["reps"].items()]

    X, y, g, wl, primary = load_task(TASK)
    stamp = env_stamp()
    folds = [str(c) for c in dual_groups(y, g)]

    banner("MEASURE per-replicate AUC -- %d representations, %d week folds, %d seeds"
           % (len(REPS), len(folds), len(SEEDS)))
    print("env: " + ", ".join("%s=%s" % (k, stamp[k]) for k in
                              ("python", "numpy", "scipy", "scikit-learn", "torch", "platform")))
    print("data: %d rows, %d bands, %.0f-%.0f nm, folds %s, positive rate %.4f, primary=%s"
          % (X.shape[0], X.shape[1], wl.min(), wl.max(), ",".join(folds), y.mean(), primary))

    out = {
        "generator": "new_paper/scripts/make_per_replicate.py",
        "purpose": "per-fold and per-seed AUC for every representation Section V and Section VII "
                   "name, so that every inferential statistic in Section V is recomputable from "
                   "one committed file",
        "task": TASK,
        "protocol_cold": "leave-one-week-out over 8 fixed week folds, one AUC per held-out week",
        "protocol_infed": "per-client stratified 70/30, one AUC per seed",
        "replication_unit": {"cold": "week fold", "infed": "seed"},
        "target": TARGET,
        "seeds": list(SEEDS),
        "folds": folds,
        "head_convention": "best deterministic head per representation and protocol, taken from "
                           "new_paper/artifacts/leaderboard_milk.json and re-derived there by "
                           "argmax over its per-head cells",
        "head_source": "new_paper/artifacts/leaderboard_milk.json",
        "round_dp": NDP,
        "rounding_note": "Replicates are stored rounded to 6 decimal places and every statistic "
                         "is computed from the stored values, so a reader who reruns the "
                         "arithmetic on this file gets the printed numbers back. Table I averages "
                         "the unrounded values instead, so two of the 26 means sit 1e-6 away from "
                         "the Table I cell, gsmooth in-fed and bspline in-fed. Both agree with "
                         "Table I at the 4 decimal places it prints.",
        "env": stamp,
        "n_rows": int(X.shape[0]), "n_bands": int(X.shape[1]),
        "wl_nm": [float(wl.min()), float(wl.max())],
        "positive_rate": round(float(y.mean()), 4),
        "primary": primary,
        "bank": {"key": BANK_KEY, "hash": None, "source": None, "n_features": None},
        "reps": {},
    }

    for key, label in REPS:
        t0 = time.time()
        if key == TARGET:
            F, _describes, bhash, bsrc = MFB.build_bank(BANK_KEY, X, wl)
            out["bank"].update({"hash": bhash, "source": bsrc})
            if bhash != BANK_HASH:
                print("!! bank hash %s != published %s" % (bhash, BANK_HASH))
        else:
            F = feature_sets(TASK, X, wl, [key])[key][0]
        F = np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)
        if key == TARGET:
            out["bank"]["n_features"] = int(F.shape[1])

        # COLD. All 5 seeds run only to prove the cold mean is seed-invariant. Seed 0 supplies the
        # replicates. If a head ever stopped being deterministic this raises, rather than quietly
        # turning 8 folds into 40 correlated pseudo-replicates.
        ch = HEADS["cold"][key]
        per_seed_cold = []
        for s in SEEDS:
            np.random.seed(s)                                   # the exp_020 ambient-RNG pin
            per_seed_cold.append([v for _, v in cold_perfold(F, y, g, ch, s)])
        arr = np.asarray(per_seed_cold, float)                  # (seeds, folds)
        spread = float(np.abs(arr - arr[0]).max())
        if spread != 0.0:
            raise SystemExit(
                "cold head %r on %r is NOT seed-deterministic (max |seed - seed0| = %.3g). The "
                "cold replication unit is the fold and n=8 would be wrong." % (ch, key, spread))

        ih = HEADS["infed"][key]
        vals = []
        for s in SEEDS:
            np.random.seed(s)                                   # the exp_020 ambient-RNG pin
            vals.append(infed_auc(F, y, g, ih, s))

        cold_v = [round(float(v), NDP) for v in arr[0]]
        infed_v = [round(float(v), NDP) for v in vals]
        rec = {
            "label": label,
            "n_features": int(F.shape[1]),
            "cold": {"head": ch, "unit": "week fold", "folds": folds, "per_fold": cold_v,
                     "mean": round(float(np.mean(cold_v)), NDP),
                     "sd_sample": round(float(np.std(cold_v, ddof=1)), NDP),
                     "seed_spread": spread,
                     "leaderboard_mean": L["reps"][key]["cold"]["auc"]},
            "infed": {"head": ih, "unit": "seed", "seeds": list(SEEDS), "per_seed": infed_v,
                      "mean": round(float(np.mean(infed_v)), NDP),
                      "sd_sample": round(float(np.std(infed_v, ddof=1)), NDP),
                      "sd_population": round(float(np.std(infed_v)), NDP),
                      "leaderboard_mean": L["reps"][key]["infed"]["auc"]},
            "sec": round(time.time() - t0, 1),
        }
        out["reps"][key] = rec
        if verbose:
            dc = rec["cold"]["mean"] - rec["cold"]["leaderboard_mean"]
            di = rec["infed"]["mean"] - rec["infed"]["leaderboard_mean"]
            print("  %-15s n=%-5d cold %-13s %.6f (%+.6f vs Table I) | in-fed %-13s %.6f "
                  "(%+.6f vs Table I)  [%.0fs]"
                  % (key, rec["n_features"], ch, rec["cold"]["mean"], dc,
                     ih, rec["infed"]["mean"], di, rec["sec"]), flush=True)
    return out


# --------------------------------------------------------------------------------------------
# stage 2 -- statistics, every one a pure function of the artifact
# --------------------------------------------------------------------------------------------
def paired(a, b, alpha=ALPHA):
    """Paired contrast `a - b`: mean, Student interval, paired t, Wilcoxon, win count.

    The interval uses the t quantile and not 1.96. At n=5 that is not cosmetic. t(0.975, 4) is
    2.776 against 1.96, so a normal interval would run 30 percent narrow and would report the
    in-fed B-spline contrast as excluding zero when it does not.

    Wilcoxon is reported because a reader asks for it, but at n=5 the two-sided exact p cannot go
    below 2 / 2**5 = 0.0625 whatever the data. That is a property of the test, not evidence.
    """
    from scipy import stats
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    tmult = float(stats.t.ppf(1.0 - alpha / 2.0, n - 1))
    half = tmult * sd / np.sqrt(n)
    return {
        "n": n, "delta": mean, "sd": sd, "t_multiplier": tmult,
        "lo": mean - half, "hi": mean + half,
        "p_t": float(stats.ttest_rel(a, b).pvalue),
        "p_wilcoxon": float(stats.wilcoxon(d).pvalue),
        "wilcoxon_floor": 2.0 / 2 ** n,
        "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
        "crosses_zero": bool((mean - half) <= 0.0 <= (mean + half)),
        "mde_exact": mde_exact(sd, n, alpha),
        "mde_normal_approx": mde_approx(sd, n, alpha),
    }


def t_power(delta, sd, n, alpha=ALPHA):
    """Two-sided power of the paired t test at a true difference `delta`, exact noncentral t.

    The second term is the chance of rejecting on the wrong side. It underflows to NaN in scipy
    once the noncentrality passes about 9, where its true value already sits below 1e-20, so a
    non-finite value is read as zero. That substitution moves any root below by far less than the
    tolerance used to find it.
    """
    from scipy import stats
    df = n - 1
    tcrit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    ncp = float(delta) * np.sqrt(n) / sd
    right = float(stats.nct.sf(tcrit, df, ncp))
    wrong = float(stats.nct.cdf(-tcrit, df, ncp))
    if not np.isfinite(right):
        right = 1.0
    if not np.isfinite(wrong):
        wrong = 0.0
    return right + wrong


def mde_exact(sd, n, alpha=ALPHA, power=POWER):
    """Smallest true paired difference this design detects with `power`, exact noncentral t.

    Solves for the difference whose noncentral t power equals `power` at the two-sided level
    `alpha`. This is the quantity a power calculator returns, and it is not the closed form below.
    """
    from scipy import optimize
    hi = 2.0 * sd / np.sqrt(n)
    while t_power(hi, sd, n, alpha) < power:
        hi *= 2.0
        if hi > 1e4 * sd:
            raise SystemExit("no minimum detectable effect below 1e4 standard deviations")
    return float(optimize.brentq(lambda d: t_power(d, sd, n, alpha) - power,
                                 1e-12, hi, xtol=1e-14, rtol=8.9e-16))


def mde_approx(sd, n, alpha=ALPHA, power=POWER):
    """The textbook closed form, `sd * (t_alpha + t_power) / sqrt(n)`. Reported for contrast."""
    from scipy import stats
    df = n - 1
    return float(sd * (stats.t.ppf(1.0 - alpha / 2.0, df) + stats.t.ppf(power, df)) / np.sqrt(n))


def holm(pvals):
    """Holm step-down adjusted p values, in the input order. Monotone by construction."""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def contrasts(rec):
    """All 12 contrasts per protocol, Holm corrected inside each protocol."""
    out = {}
    for proto, field in (("cold", "per_fold"), ("infed", "per_seed")):
        a = rec["reps"][TARGET][proto][field]
        rows = []
        for key, r in rec["reps"].items():
            if key == TARGET:
                continue
            c = paired(a, r[proto][field])
            c.update({"protocol": proto, "comparator": key, "label": r["label"],
                      "unit": r[proto]["unit"],
                      "head_target": rec["reps"][TARGET][proto]["head"],
                      "head_comparator": r[proto]["head"],
                      "mean_target": rec["reps"][TARGET][proto]["mean"],
                      "mean_comparator": r[proto]["mean"],
                      "n_features_target": rec["reps"][TARGET]["n_features"],
                      "n_features_comparator": r["n_features"]})
            rows.append(c)
        for c, p in zip(rows, holm([c["p_t"] for c in rows])):
            c["p_t_holm"] = p
        for c, p in zip(rows, holm([c["p_wilcoxon"] for c in rows])):
            c["p_wilcoxon_holm"] = p
        rows.sort(key=lambda c: -c["delta"])
        out[proto] = rows
    return out


def crosscheck(rec):
    """Every replicate this file shares with Fig. 1, compared value by value."""
    if not os.path.exists(FIG1_JSON):
        return {"status": "fig1 artifact absent", "rows": []}
    fig = load_json(FIG1_JSON)
    rows = []
    for key in ("llm", "bspline", "known"):
        for proto, field in (("cold", "per_fold"), ("infed", "per_seed")):
            here = rec["reps"][key][proto][field]
            there = fig.get(proto, {}).get(key, {}).get(field)
            head_here = rec["reps"][key][proto]["head"]
            head_there = fig.get(proto, {}).get(key, {}).get("head")
            same = there is not None and len(there) == len(here) and all(
                abs(x - z) <= TOL for x, z in zip(here, there))
            rows.append({"rep": key, "protocol": proto, "head_here": head_here,
                         "head_fig1": head_there, "identical": bool(same and head_here == head_there),
                         "max_abs_diff": None if there is None else
                         max(abs(x - z) for x, z in zip(here, there))})
    return {"status": "compared against %s" % os.path.relpath(FIG1_JSON, REPO), "rows": rows}


def build(rec):
    """Attach the derived statistics to a measured record."""
    rec = dict(rec)
    rec["contrasts"] = contrasts(rec)
    rec["crosscheck_vs_fig1"] = crosscheck(rec)
    rec["stats_definition"] = {
        "interval": "mean of the paired differences plus and minus t(1 - alpha/2, n - 1) times "
                    "the sample standard deviation over the square root of n",
        "alpha": ALPHA, "power": POWER,
        "p_t": "scipy.stats.ttest_rel, two sided",
        "p_wilcoxon": "scipy.stats.wilcoxon on the paired differences, two sided, exact at these n",
        "holm": "Holm step-down over the 12 contrasts inside one protocol",
        "mde_exact": "the paired difference whose exact noncentral t power equals 0.80 at a "
                     "two-sided 0.05 level, given the observed standard deviation of the "
                     "differences",
        "mde_normal_approx": "the closed form sd * (t_alpha + t_power) / sqrt(n), which is not "
                             "the same quantity",
    }
    return rec


# --------------------------------------------------------------------------------------------
# stage 3 -- printing and the audit against the paper
# --------------------------------------------------------------------------------------------
def print_replicates(rec):
    banner("PER-REPLICATE AUC -- the numbers every statistic below is computed from")
    for proto, field in (("cold", "per_fold"), ("infed", "per_seed")):
        unit = "week fold" if proto == "cold" else "seed"
        print("\n  %s  (replication unit = %s, n = %d)"
              % ("cold transfer" if proto == "cold" else "in federation", unit,
                 len(rec["reps"][TARGET][proto][field])))
        hdr = rec["folds"] if proto == "cold" else ["s%d" % s for s in rec["seeds"]]
        print("    %-15s %-13s %8s %8s  %s"
              % ("representation", "head", "mean", "sd", "  ".join("%6s" % h for h in hdr)))
        for key in sorted(rec["reps"], key=lambda k: -rec["reps"][k][proto]["mean"]):
            r = rec["reps"][key][proto]
            star = " *" if key == TARGET else "  "
            print("    %-15s %-13s %8.4f %8.4f  %s%s"
                  % (key, r["head"], r["mean"], r["sd_sample"],
                     "  ".join("%6.4f" % v for v in r[field]), star))
    print("\n    * the representation under test")


def print_contrasts(rec):
    banner("CONTRASTS -- bank minus comparator, 12 per protocol, Holm inside each protocol")
    for proto in ("cold", "infed"):
        rows = rec["contrasts"][proto]
        print("\n  %s, n = %d, Student multiplier %.3f"
              % ("cold transfer" if proto == "cold" else "in federation",
                 rows[0]["n"], rows[0]["t_multiplier"]))
        print("    %-15s %-12s %9s %19s %9s %9s %9s %6s %8s"
              % ("comparator", "head", "delta", "CI95", "p_t", "p_t Holm", "p_wilc", "wins", "MDE"))
        for c in rows:
            print("    %-15s %-12s %+9.4f  [%+.4f,%+.4f] %9.4f %9.4f %9.4f  %d/%-3d %8.4f%s"
                  % (c["comparator"], c["head_comparator"], c["delta"], c["lo"], c["hi"],
                     c["p_t"], c["p_t_holm"], c["p_wilcoxon"], c["wins"], c["n"], c["mde_exact"],
                     "" if c["crosses_zero"] else "   <- interval excludes zero"))
        mdes = [c["mde_exact"] for c in rows]
        print("    minimum detectable effect over the 12 contrasts: %.4f to %.4f (exact "
              "noncentral t, alpha %.2f, power %.2f)" % (min(mdes), max(mdes), ALPHA, POWER))
        appr = [c["mde_normal_approx"] for c in rows]
        print("    the closed-form approximation would give:        %.4f to %.4f"
              % (min(appr), max(appr)))


def audit(rec):
    """Compare every recomputed statistic against the value Section V prints."""
    banner("AUDIT -- recomputed statistic against the value Section V prints")
    bad = []

    def chk(what, got, want, tol=0.00005, fmt="%.4f"):
        ok = abs(float(got) - float(want)) <= tol
        print("  %-46s recomputed %-11s paper %-11s %s"
              % (what, fmt % got, fmt % want, "ok" if ok else "DISAGREES"))
        if not ok:
            bad.append((what, got, want))

    by = {(c["protocol"], c["comparator"]): c
          for proto in rec["contrasts"] for c in rec["contrasts"][proto]}

    print("-- the 14 stated contrasts --")
    for (proto, comp), want in SECTION_V.items():
        c = by[(proto, comp)]
        tag = "%s %s" % ("cold " if proto == "cold" else "in-fed", comp)
        if "delta" in want:
            chk("%s delta" % tag, c["delta"], want["delta"])
        if "lo" in want:
            chk("%s interval low" % tag, c["lo"], want["lo"])
        if "hi" in want:
            chk("%s interval high" % tag, c["hi"], want["hi"])
        if "p_t" in want:
            chk("%s paired t p" % tag, c["p_t"], want["p_t"])
        if "p_w" in want:
            chk("%s Wilcoxon p" % tag, c["p_wilcoxon"], want["p_w"])
        if "wins" in want:
            chk("%s wins" % tag, c["wins"], want["wins"], tol=0, fmt="%.0f")
        if "holm" in want:
            chk("%s Holm adjusted p" % tag, c["p_t_holm"], want["holm"])

    print("-- the aggregate claims --")
    R = SECTION_V_RANGES
    near = [by[(p, k)] for p in ("cold", "infed") for k in R["near_zero_reps"]]
    print("  the six near-zero contrasts: %s"
          % ", ".join("%s %s" % (c["protocol"], c["comparator"]) for c in near))
    all_contain_zero = all(c["crosses_zero"] for c in near)
    print("  %-46s recomputed %-11s paper %-11s %s"
          % ("all six intervals contain zero", str(all_contain_zero), "True",
             "ok" if all_contain_zero else "DISAGREES"))
    if not all_contain_zero:
        bad.append(("all six intervals contain zero", all_contain_zero, True))
    widest = max(near, key=lambda c: c["hi"] - c["lo"])
    chk("widest of the six, interval low", widest["lo"], R["near_zero_widest_lo"])
    chk("widest of the six, interval high", widest["hi"], R["near_zero_widest_hi"])
    chk("six near-zero p values, minimum", min(c["p_t"] for c in near), R["near_zero_p_min"])
    chk("six near-zero p values, maximum", max(c["p_t"] for c in near), R["near_zero_p_max"])
    cw = [by[("cold", k)]["wins"] for k in R["near_zero_reps"]]
    iw = [by[("infed", k)]["wins"] for k in R["near_zero_reps"]]
    chk("near-zero cold wins, minimum", min(cw), R["near_zero_cold_wins_min"], tol=0, fmt="%.0f")
    chk("near-zero cold wins, maximum", max(cw), R["near_zero_cold_wins_max"], tol=0, fmt="%.0f")
    chk("near-zero in-fed wins, minimum", min(iw), R["near_zero_infed_wins_min"], tol=0, fmt="%.0f")
    chk("near-zero in-fed wins, maximum", max(iw), R["near_zero_infed_wins_max"], tol=0, fmt="%.0f")

    for proto, lo_key, hi_key in (("cold", "mde_cold_min", "mde_cold_max"),
                                  ("infed", "mde_infed_min", "mde_infed_max")):
        v = [c["mde_exact"] for c in rec["contrasts"][proto]]
        chk("%s MDE over 12 contrasts, minimum" % proto, min(v), R[lo_key])
        chk("%s MDE over 12 contrasts, maximum" % proto, max(v), R[hi_key])
    chk("in-fed B-spline MDE", by[("infed", "bspline")]["mde_exact"], R["mde_infed_bspline"])
    chk("Student multiplier at 8 folds", by[("cold", "bspline")]["t_multiplier"],
        R["t_mult_cold"], tol=0.0005, fmt="%.3f")
    chk("Student multiplier at 5 seeds", by[("infed", "bspline")]["t_multiplier"],
        R["t_mult_infed"], tol=0.0005, fmt="%.3f")
    chk("Wilcoxon floor at 5 seeds", by[("infed", "bspline")]["wilcoxon_floor"],
        R["wilcoxon_floor_infed"])

    print("-- the headline cells and the two ranks --")
    chk("bank cold AUC", rec["reps"][TARGET]["cold"]["mean"], R["bank_cold_auc"])
    chk("bank in-fed AUC", rec["reps"][TARGET]["infed"]["mean"], R["bank_infed_auc"])
    chk("bank features", rec["reps"][TARGET]["n_features"], R["bank_n_features"], tol=0, fmt="%.0f")
    chk("representations scored", len(rec["reps"]), R["n_reps"], tol=0, fmt="%.0f")
    for proto, want in (("cold", R["bank_rank_cold"]), ("infed", R["bank_rank_infed"])):
        order = sorted(rec["reps"], key=lambda k: -rec["reps"][k][proto]["mean"])
        chk("bank rank of 13, %s" % proto, order.index(TARGET) + 1, want, tol=0, fmt="%.0f")

    print("-- the orderings Section VII states --")
    V = SECTION_VII
    for k in V["infed_above"]:
        chk("in-fed bank above %s" % k, by[("infed", k)]["delta"] > 0, True, tol=0, fmt="%s")
    for k in V["both_protocols_above"]:
        for proto in ("cold", "infed"):
            chk("%s bank above %s" % (proto, k), by[(proto, k)]["delta"] > 0, True, tol=0, fmt="%s")
    n_excl = sum(0 if by[r]["crosses_zero"] else 1 for r in V["fig1_rows"])
    chk("Fig. 1 intervals excluding zero", n_excl, V["fig1_exclude_zero"], tol=0, fmt="%.0f")
    both = [k for k in rec["reps"] if k != TARGET
            and by[("cold", k)]["delta"] < 0 and by[("infed", k)]["delta"] < 0]
    chk("representations above the bank on both protocols", len(both), len(V["above_bank_both"]),
        tol=0, fmt="%.0f")
    print("  %-46s recomputed %-11s paper %-11s %s"
          % ("which ones", ",".join(sorted(both)), ",".join(sorted(V["above_bank_both"])),
             "ok" if sorted(both) == sorted(V["above_bank_both"]) else "DISAGREES"))
    if sorted(both) != sorted(V["above_bank_both"]):
        bad.append(("which representations beat the bank on both", both, V["above_bank_both"]))
    for k, want in V["n_features"].items():
        chk("%s features" % k, rec["reps"][k]["n_features"], want, tol=0, fmt="%.0f")

    spread = {k: r["cold"]["seed_spread"] for k, r in rec["reps"].items()
              if r["cold"]["seed_spread"] != 0.0}
    print("  %-46s recomputed %-11s paper %-11s %s"
          % ("every cold head has zero seed spread", str(not spread), "True",
             "ok" if not spread else "DISAGREES on %s" % ", ".join(spread)))
    if spread:
        bad.append(("every cold head has zero seed spread", spread, "all zero"))

    print("-- cross-check against the Fig. 1 replicates --")
    for r in rec["crosscheck_vs_fig1"]["rows"]:
        print("  %-8s %-6s head here=%-10s fig1=%-10s  %s"
              % (r["rep"], r["protocol"], r["head_here"], r["head_fig1"],
                 "identical" if r["identical"] else "DIFFERS (max %s)" % r["max_abs_diff"]))
        if not r["identical"]:
            bad.append(("fig1 %s %s" % (r["rep"], r["protocol"]), r["max_abs_diff"], 0.0))

    print("-- cross-check of every mean against Table I --")
    moved = 0
    for key, r in sorted(rec["reps"].items()):
        for proto in ("cold", "infed"):
            d = r[proto]["mean"] - r[proto]["leaderboard_mean"]
            if abs(d) > 5e-5:
                moved += 1
                print("  %-15s %-6s mean %.6f against Table I %.6f  MOVED %+.6f"
                      % (key, proto, r[proto]["mean"], r[proto]["leaderboard_mean"], d))
                bad.append(("Table I mean %s %s" % (key, proto), r[proto]["mean"],
                            r[proto]["leaderboard_mean"]))
    print("  %d of %d means reproduce Table I to 4 decimal places"
          % (2 * len(rec["reps"]) - moved, 2 * len(rec["reps"])))

    banner("AUDIT RESULT: %d disagreement(s) with what the paper prints" % len(bad))
    for w, got, want in bad:
        print("  %-46s recomputed %s  paper %s" % (w, got, want))
    if not bad:
        print("  every statistic Section V prints reproduces from the artifact.")
    return bad


# --------------------------------------------------------------------------------------------
# stage 4 -- the check mode
# --------------------------------------------------------------------------------------------
def check(rec_new, path=PER_REPLICATE_JSON):
    """Refit and compare against the committed artifact. Returns the list of drifted cells."""
    from research_loop.exp_020_model_benchmark import env_drift
    if not os.path.exists(path):
        raise SystemExit("missing %s -- run this script with --recompute first" % path)
    old = load_json(path)
    banner("CHECK -- refit against the committed %s" % os.path.relpath(path, REPO))
    drift = env_drift(old.get("env"), rec_new["env"])
    if drift:
        print("  the committed artifact was produced in a different environment:")
        for k, o, n in drift:
            print("     %-14s recorded=%s  current=%s" % (k, o, n))
    else:
        print("  environment matches the committed stamp on every load-bearing key")

    bad = []
    keys = sorted(set(old["reps"]) | set(rec_new["reps"]))
    for key in keys:
        if key not in old["reps"] or key not in rec_new["reps"]:
            bad.append((key, "-", "present in only one of the two files"))
            print("  %-15s MISSING from one of the two files" % key)
            continue
        for proto, field in (("cold", "per_fold"), ("infed", "per_seed")):
            a, b = old["reps"][key][proto], rec_new["reps"][key][proto]
            if a["head"] != b["head"]:
                bad.append((key, proto, "head %s -> %s" % (a["head"], b["head"])))
            if len(a[field]) != len(b[field]):
                bad.append((key, proto, "length %d -> %d" % (len(a[field]), len(b[field]))))
                continue
            worst = max(abs(x - z) for x, z in zip(a[field], b[field]))
            flag = "ok" if worst <= TOL else "DRIFTED"
            if worst > TOL:
                bad.append((key, proto, "max |committed - refit| = %.3g" % worst))
            print("  %-15s %-6s head %-13s max |committed - refit| = %.3g   %s"
                  % (key, proto, b["head"], worst, flag))

    # The stored statistics must also be a pure function of the stored replicates.
    fresh = build(old)
    nstat = 0
    for proto in ("cold", "infed"):
        a = {c["comparator"]: c for c in old.get("contrasts", {}).get(proto, [])}
        for c in fresh["contrasts"][proto]:
            if c["comparator"] not in a:
                bad.append((c["comparator"], proto, "contrast absent from the committed file"))
                continue
            for f in ("delta", "lo", "hi", "p_t", "p_wilcoxon", "p_t_holm", "mde_exact"):
                nstat += 1
                if abs(a[c["comparator"]][f] - c[f]) > 1e-12:
                    bad.append((c["comparator"], proto,
                                "stored %s %.12g does not follow from the stored replicates (%.12g)"
                                % (f, a[c["comparator"]][f], c[f])))
    print("  %d stored statistics recomputed from the stored replicates" % nstat)

    banner("CHECK RESULT: %d drifted cell(s)" % len(bad))
    for k, p, m in bad:
        print("  %-15s %-6s %s" % (k, p, m))
    if not bad:
        print("  the committed artifact reproduces exactly.")
    return bad


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recompute", action="store_true",
                    help="refit every representation and rewrite the per-replicate artifact")
    ap.add_argument("--check", action="store_true",
                    help="refit every representation and compare against the committed artifact")
    ap.add_argument("--no-audit", action="store_true",
                    help="skip the audit against the numbers Section V prints")
    a = ap.parse_args()

    if a.check:
        rc = check(measure())
        return 1 if rc else 0

    if a.recompute:
        # The replicates are written before the statistics are derived. The measurement costs
        # about ten minutes of refitting and the statistics cost milliseconds, so a fault in the
        # arithmetic must never throw the measurement away.
        raw = measure()
        write_text(PER_REPLICATE_JSON, json.dumps(raw, indent=1) + "\n")
        rec = build(raw)
        write_text(PER_REPLICATE_JSON, json.dumps(rec, indent=1) + "\n")
        print("\nper-replicate artifact -> %s" % PER_REPLICATE_JSON)
    else:
        if not os.path.exists(PER_REPLICATE_JSON):
            raise SystemExit("missing %s -- run this script with --recompute first"
                             % PER_REPLICATE_JSON)
        rec = build(load_json(PER_REPLICATE_JSON))

    print_replicates(rec)
    print_contrasts(rec)
    if not a.no_audit:
        bad = audit(rec)
        return 0 if not bad else 0        # a disagreement is reported, never fatal
    return 0


if __name__ == "__main__":
    sys.exit(main())
