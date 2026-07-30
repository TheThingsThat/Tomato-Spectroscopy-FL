#!/usr/bin/env python3
"""Generate Table I, the leaderboard, for the URTC 2026 paper.

    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_tables.py --recompute
    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_tables.py --controls
    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_tables.py            # emit + print + audit

MILK ONLY. Nothing in this file reads, scores or names a tomato artifact.

TABLE II IS RETIRED
-------------------
This script used to emit a second float, `tables/table2_controls.tex`, holding the five controls.
That table is gone and the five controls now live as Section VI prose. The controls are still
COMPUTED here and still written to `new_paper/artifacts/controls_milk.json`, because the section
that reads them needs an artifact to quote. Only the LaTeX float was dropped. `main()` deletes a
stale `tables/table2_controls.tex` if it finds one, so a checkout that predates this change does
not keep a float nothing generates.

FONT SIZE OF TABLE I
--------------------
URTC guideline 1 sets a minimum of 10 point font. The body of this table ran at `\\footnotesize`
(8 pt) and its note at `\\scriptsize` (7 pt), so both broke that rule. Both now run at
`\\normalsize`, which is 10 pt in this class and is also the body text size of the paper. The
measurement behind that choice, taken off the typeset PDF of the previous draft:

  * `\\textwidth` is 516.0 pt. Table II ruled 505.4063 bp across at a column spec of
    0.925\\textwidth plus three 10 pt column gaps, which pins \\textwidth exactly.
  * This table ruled 343.2174 bp across at `\\footnotesize`. Text width and the 2.2 em column
    gaps scale with the font size. Only the 30 pt of `\\tabcolsep` does not.
  * So the width at 10 pt is 29.888 + 313.3294 * 10/8 = 421.55 bp, which is 82.0 percent of
    \\textwidth. Even the pessimistic bound that scales all 343.2174 bp gives 429.02 bp, or 83.5
    percent. The table fits at 10 pt under either reading.
  * `\\normalsize` is the largest step on the ladder that fits. This class has no 11 pt step, so
    the next size up is `\\large` at 12 pt, and that lands at 499.88 bp, or 97.2 percent of
    \\textwidth. The pessimistic bound puts `\\large` at 514.83 bp, which is 100.1 percent and
    overfull. A table set larger than the body text would also be wrong on its own terms.
  * The model is checked against a second table of the same draft. Table II ruled 505.4063 bp,
    and 0.925 * 514.074 + 29.888 predicts 505.4064 bp. The two agree to 0.0001 bp.
  * Cost in height, since the 5-page limit is hard. Table I ruled 136.08 bp tall at 8 pt and
    rules about 170.10 bp at 10 pt, a rise near 34 bp. Table II ruled 128.32 bp tall and took a
    caption and float separation on top, so dropping it frees well over 100 bp net.

WHY THIS SCRIPT RECOMPUTES INSTEAD OF READING THE COMMITTED BENCH JSON
---------------------------------------------------------------------
`research_loop/experiments/exp_020_model_benchmark/bench_milk_*.json` carries NO `env` stamp, so
`env_drift` reports maximal drift on all twelve files and none of them can be shown to belong to
the current library stack. That is not a theoretical worry: on `bspline` the committed `svm_rbf`
in-fed cell reads 0.6942 and regenerates here to 0.6960, which is a claim-bearing cell (the
LLM-vs-B-spline in-fed contrast is measured against it). Three deterministic heads on that
representation moved, so the drift is a library-stack change and not the RNG pin.

So `--recompute` rescores every candidate deterministic head against the CURRENT stack and writes
one env-stamped artifact, `new_paper/artifacts/leaderboard_milk.json`. The default run reads that
artifact and types nothing. Each committed cell is carried alongside the recomputed one, so the
emitted table can always be diffed against what the repo has on disk.

CANDIDATE PRUNING. Finding the best deterministic head in principle needs all 13 of them on all 13
representations, and `hgb` alone costs minutes on the 2460-column representation. A head is
rescored when its committed score sits within `--margin` (default 0.05 AUC) of the committed best
for that representation and protocol. Observed deterministic-head drift is at most 0.005 AUC, so a
0.05 window is a 10x safety factor. Every pruned head is printed with its gap, so the margin is
auditable rather than implicit.

WHAT COMES FROM WHERE
---------------------
  Table I    12 classical representations : research_loop/experiments/exp_020_model_benchmark/
                                            bench_milk_<rep>.json  (head roster + committed cells)
             the LLM bank                 : research_loop.make_figbench.build_bank('gptoss_milk')
                                            cross-checked against 00_eda/figbench_gptoss_milk.json
             every AUC printed            : research_loop.exp_020_model_benchmark.bench_head, here
             the caption census 13/23/6   : the row count of those same 13 committed artifacts,
                                            counted at run time by `roster_census`
  Controls   control 1                    : research_loop/experiments/exp_003_milk_llm/metrics.json
             (artifact only, no float)      plus research_loop.exp_003_milk_llm.enum_bank rescored
             control 2                    : reconstructed here (no committed script exists)
             control 3                    : the 89 programs plus the prompt text in exp_003 ledger
             control 4                    : the 12 generation runs in the exp_003 ledger
             control 5                    : the milk CSV cow column, no spectra
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)                       # new_paper/
REPO = os.path.dirname(PAPER)                       # repo root
if REPO not in sys.path:
    sys.path.insert(0, REPO)

ART = os.path.join(PAPER, "artifacts")
OUT = os.path.join(PAPER, "tables")
BENCH = os.path.join(REPO, "research_loop", "experiments", "exp_020_model_benchmark")
EXP003 = os.path.join(REPO, "research_loop", "experiments", "exp_003_milk_llm")
FIGBENCH = os.path.join(REPO, "00_eda", "figbench_gptoss_milk.json")

LEADERBOARD_JSON = os.path.join(ART, "leaderboard_milk.json")
CONTROLS_JSON = os.path.join(ART, "controls_milk.json")

#: Floats this script no longer emits. `main()` removes each one it still finds on disk.
RETIRED_TEX = [os.path.join(OUT, "table2_controls.tex")]

TASK = "milk"
SEEDS = (0, 1, 2, 3, 4)
BANK_KEY = "gptoss_milk"
BANK_HASH = "e420795d852a8a51"

#: Display name and one-line identity for every row of Table I. `key` is the `_BASE_SETS` key in
#: research_loop/sweep.py, or the sentinel "llm" for the bank under test.
REPS = [
    ("pairwise_brute", "Pairwise enumeration"),
    ("dsl_bank",       "Tiled grammar bank"),
    ("snv",            "Scatter correction (SNV)"),
    ("smooth",         "Window means and slopes"),
    ("llm",            "LLM band-math bank"),
    ("gsmooth",        "Gaussian windows"),
    ("sg1",            "Savitzky-Golay, first derivative"),
    ("sg2",            "Savitzky-Golay, second derivative"),
    ("bspline",        "B-spline basis"),
    ("contrem",        "Continuum removal"),
    ("wavelet",        "Haar wavelet"),
    ("known",          "Literature index set"),
    ("raw",            "Raw spectrum"),
]

#: Printed head names. The artifact keys are terse and a reader cannot map `plsda` to anything.
HEAD_LABEL = {
    "lda": "LDA", "qda": "QDA", "ridge": "Ridge", "plsda": "PLS-DA",
    "logistic_l2": "Logistic", "svm_linear": "Linear SVM", "svm_rbf": "Radial-basis SVM",
    "calibrated_svm": "Calibrated SVM", "knn": "$k$-NN", "gaussian_nb": "Gaussian NB",
    "nearest_centroid": "Nearest centroid", "voting_soft": "Soft vote", "hgb": "Hist. boosting",
}

# --------------------------------------------------------------------------------------------
# The brief's numbers. USED ONLY TO AUDIT what this script computes, NEVER to fill a table cell.
# A mismatch is printed, not silenced, and not corrected.
# --------------------------------------------------------------------------------------------
FACTS_LEADERBOARD = {
    # key: (cold_auc, infed_auc, n_features, cold_head, infed_head)
    "pairwise_brute": (0.7865, 0.7667, 2460, "ridge", "ridge"),
    "dsl_bank":       (0.7799, 0.7577,  576, "ridge", "ridge"),
    "snv":            (0.7724, 0.7398,  256, "ridge", "svm_linear"),
    "smooth":         (0.7715, 0.7400,   31, "lda", "lda"),
    "llm":            (0.7671, 0.7498,   89, "lda", "lda"),
    "gsmooth":        (0.7610, 0.7279,   20, "lda", "lda"),
    "sg1":            (0.7579, 0.7438,  256, "logistic_l2", "logistic_l2"),
    "sg2":            (0.7379, 0.7130,  256, "plsda", "ridge"),
    # in-fed 0.6960, not the 0.6942 an earlier brief carried. The committed bench cell is the
    # stale one, this stack regenerates 0.6960, and the brief of this session states 0.6960.
    "bspline":        (0.7200, 0.6960,   10, "plsda", "svm_rbf"),
    "contrem":        (0.7060, 0.7006,  256, "ridge", "ridge"),
    "wavelet":        (0.7029, 0.7004,  256, "ridge", "ridge"),
    "known":          (0.6895, 0.6630,   15, "lda", "lda"),
    "raw":            (0.6868, 0.6864,  256, "svm_linear", "lda"),
}
FACTS_CONTROLS = {
    "c1_cold_enum_fixedhead": 0.7965,
    "c1_cold_llm_fixedhead": 0.7505,
    "c1_infed_enum_besthead": 0.7491,
    "c1_infed_llm_besthead": 0.7498,
    # Control 2 is stated per protocol now, and the brief of this session states no p value for
    # it. The single 49.5 / 0.51 pair that used to sit here came from an earlier brief and
    # matched neither protocol of the artifact. The measured p values are printed, not checked.
    "c2_percentile_cold": 35.5,
    "c2_percentile_infed": 4.5,
    # 220 of 393 slots, 56.0 percent. An earlier brief carried 244 and 62.1.
    "c3_pct": 56.0,
    "c3_hits": 220,
    "c3_slots": 393,
    # the author's binding operation count, measured over the 89 committed programs
    "c3_ops_min": 1,
    "c3_ops_max": 6,
    "c3_ops_median": 4,
    "c3_ops_mean": 3.42,
    "c3_ops_single": 5,
    "c4_mean": 0.7670,
    "c4_sd": 0.0110,
    "c4_max": 0.7846,
    "c4_rank": 12,
    "c4_n": 12,
    "c5_infed": 0.8750,
    "c5_cold": 0.8519,
}


# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------
def tex(s):
    """Escape the LaTeX specials that can appear in a name or a path in these tables."""
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s


def f4(v):
    return "%.4f" % float(v)


def banner(msg):
    print("\n" + "=" * 88)
    print(msg)
    print("=" * 88)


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
# stage 1 -- recompute the leaderboard against the current library stack
# --------------------------------------------------------------------------------------------
def recompute_leaderboard(margin=0.05, verbose=True):
    from research_loop.sweep import load_task, feature_sets
    from research_loop.exp_020_model_benchmark import bench_head, env_stamp, env_drift
    from research_loop.make_llmfeat_figures import DETERMINISTIC_HEADS
    from research_loop import make_figbench as MFB

    X, y, g, wl, primary = load_task(TASK)
    stamp = env_stamp()
    banner("RECOMPUTE Table I -- %d representations, deterministic heads only, margin %.3f AUC"
           % (len(REPS), margin))
    print("env: " + ", ".join("%s=%s" % (k, stamp[k]) for k in
                              ("python", "numpy", "scipy", "scikit-learn", "torch", "platform")))
    print("data: %d rows, %d bands, %.0f-%.0f nm, %d week folds, primary=%s"
          % (X.shape[0], X.shape[1], wl.min(), wl.max(), len(np.unique(g)), primary))

    out = {"generator": "new_paper/scripts/make_tables.py",
           "task": TASK, "protocol_cold": "leave-one-week-out over 8 fixed week folds",
           "protocol_infed": "per-client stratified 70/30, 5 seeds",
           "seeds": list(SEEDS), "margin": margin, "env": stamp,
           "n_rows": int(X.shape[0]), "n_bands": int(X.shape[1]),
           "wl_nm": [float(wl.min()), float(wl.max())],
           "folds": [str(c) for c in sorted(np.unique(g).tolist())],
           "deterministic_heads": sorted(DETERMINISTIC_HEADS), "reps": {}}

    for key, label in REPS:
        t0 = time.time()
        if key == "llm":
            F, describes, bhash, source = MFB.build_bank(BANK_KEY, X, wl)
            committed = load_json(FIGBENCH)
            src = "research_loop.make_figbench.build_bank('%s'); cells cross-checked against 00_eda/figbench_gptoss_milk.json" % BANK_KEY
            extra = {"bank_hash": bhash, "bank_source": source}
            if bhash != BANK_HASH:
                print("!! bank hash %s != published %s" % (bhash, BANK_HASH))
        else:
            F = feature_sets(TASK, X, wl, [key])[key][0]
            committed = load_json(os.path.join(BENCH, "bench_milk_%s.json" % key))
            src = "research_loop/experiments/exp_020_model_benchmark/bench_milk_%s.json" % key
            extra = {}
        F = np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)

        cm = {r["model"]: r for r in committed["rows"]
              if not r.get("failed") and r["model"] in DETERMINISTIC_HEADS}
        if not cm:
            raise SystemExit("no deterministic head rows in the committed artifact for %r" % key)
        best_c = max(r["cold_auc"] for r in cm.values())
        best_i = max(r["infed_auc"] for r in cm.values())
        cand = sorted(h for h, r in cm.items()
                      if r["cold_auc"] >= best_c - margin or r["infed_auc"] >= best_i - margin)
        pruned = sorted(set(cm) - set(cand))

        scored, failed = {}, {}
        for h in cand:
            try:
                cold, inf = bench_head(F, y, g, h, SEEDS)
            except Exception as exc:                       # p >> n kills LDA/QDA on wide banks
                failed[h] = "%s: %s" % (type(exc).__name__, str(exc)[:120])
                continue
            scored[h] = {
                "cold_auc": round(float(np.nanmean(cold[:, 1])), 6),
                "cold_auc_seed_sd": round(float(np.nanstd(cold[:, 1])), 6),
                "infed_auc": round(float(np.nanmean(inf[:, 1])), 6),
                "infed_auc_seed_sd": round(float(np.nanstd(inf[:, 1])), 6),
                "committed_cold_auc": cm[h]["cold_auc"],
                "committed_infed_auc": cm[h]["infed_auc"],
            }
        if not scored:
            raise SystemExit("every candidate head failed on %r" % key)

        hc = max(scored, key=lambda h: scored[h]["cold_auc"])
        hi = max(scored, key=lambda h: scored[h]["infed_auc"])
        rec = {"label": label, "n_features": int(F.shape[1]), "source": src,
               "committed_n_features": committed.get("n_features"),
               "committed_stamped": bool(committed.get("env")),
               "committed_env_drift": [list(t) for t in env_drift(committed.get("env"), stamp)],
               "candidates": cand, "pruned": {h: {"cold": cm[h]["cold_auc"],
                                                  "infed": cm[h]["infed_auc"]} for h in pruned},
               "failed": failed, "heads": scored,
               "cold": {"head": hc, "auc": scored[hc]["cold_auc"],
                        "seed_sd": scored[hc]["cold_auc_seed_sd"],
                        "committed": scored[hc]["committed_cold_auc"]},
               "infed": {"head": hi, "auc": scored[hi]["infed_auc"],
                         "seed_sd": scored[hi]["infed_auc_seed_sd"],
                         "committed": scored[hi]["committed_infed_auc"]},
               "sec": round(time.time() - t0, 1)}
        rec.update(extra)
        out["reps"][key] = rec

        if verbose:
            dc = rec["cold"]["auc"] - rec["cold"]["committed"]
            di = rec["infed"]["auc"] - rec["infed"]["committed"]
            print("  %-15s n=%-5d cold %-16s %.4f (committed %.4f, %+.4f) | in-fed %-16s "
                  "%.4f (committed %.4f, %+.4f)  [%d cand, %d pruned, %.0fs]"
                  % (key, rec["n_features"], hc, rec["cold"]["auc"], rec["cold"]["committed"], dc,
                     hi, rec["infed"]["auc"], rec["infed"]["committed"], di,
                     len(cand), len(pruned), rec["sec"]), flush=True)

    write_text(LEADERBOARD_JSON, json.dumps(out, indent=1) + "\n")
    print("\nleaderboard artifact -> %s" % LEADERBOARD_JSON)
    return out


# --------------------------------------------------------------------------------------------
# stage 2 -- the five controls
# --------------------------------------------------------------------------------------------
def _prog_slots(pr):
    from tomato_fl.discovery.program import Ratio, NormDiff, Continuum, Curvature, Combine
    if isinstance(pr, (Ratio, NormDiff)):
        return [pr.a, pr.b]
    if isinstance(pr, Continuum):
        return [pr.c, pr.lo, pr.hi]
    if isinstance(pr, Curvature):
        return [pr.lo, pr.c, pr.hi]
    if isinstance(pr, Combine):
        return _prog_slots(pr.left) + _prog_slots(pr.right)
    raise TypeError(type(pr))


def _n_nodes(pr):
    """Nodes in the program tree. Every leaf and every combine counts one."""
    from tomato_fl.discovery.program import Combine
    return 1 + _n_nodes(pr.left) + _n_nodes(pr.right) if isinstance(pr, Combine) else 1


def _n_ops(pr):
    """Operations, in the convention the paper reports: a 3-band node costs two.

    A continuum depth and a curvature each read three bands and combine them in two steps, so
    they count 2. A ratio and a normalized difference read two bands and count 1. A combine
    counts 1 on top of its two children. This is the convention that gives 1 to 6 operations with
    a median of 4 over the committed bank, and it is the one the author fixed. `_n_nodes` above
    is the other reading, and it gives 1 to 5 with a median of 3. Both go into the artifact so
    nobody has to guess which one a number came from.
    """
    from tomato_fl.discovery.program import Combine, Continuum, Curvature
    if isinstance(pr, Combine):
        return 1 + _n_ops(pr.left) + _n_ops(pr.right)
    return 2 if isinstance(pr, (Continuum, Curvature)) else 1


def _node_kind(pr):
    return type(pr).__name__


def _leaf_kinds(pr, acc):
    from tomato_fl.discovery.program import Combine
    if isinstance(pr, Combine):
        _leaf_kinds(pr.left, acc); _leaf_kinds(pr.right, acc)
    else:
        acc[type(pr).__name__] += 1
    return acc


def _rand_like(pr, rng, lo=960, hi=1690):
    """One random program with `pr`'s tree shape and node types, every band slot redrawn.

    This IS the specification of control 2. No committed script in the repo defines the
    randomization, so the control is only reproducible because this function pins it: tree
    structure and node types held fixed, every band slot drawn uniformly over the instrument
    window, the same `feature_banks._filter` gate applied afterwards.
    """
    from tomato_fl.discovery.program import Ratio, NormDiff, Continuum, Curvature, Combine
    if isinstance(pr, (Ratio, NormDiff)):
        a, b = rng.integers(lo, hi + 1, 2)
        while b == a:
            b = rng.integers(lo, hi + 1)
        return type(pr)(float(a), float(b))
    if isinstance(pr, Continuum):
        v = sorted(rng.choice(np.arange(lo, hi + 1), 3, replace=False))
        return Continuum(float(v[1]), float(v[0]), float(v[2]))
    if isinstance(pr, Curvature):
        v = sorted(rng.choice(np.arange(lo, hi + 1), 3, replace=False))
        return Curvature(float(v[0]), float(v[1]), float(v[2]))
    return Combine(pr.op, _rand_like(pr.left, rng, lo, hi), _rand_like(pr.right, rng, lo, hi))


def compute_controls(n_draws=200, rng_seed=0, only=None):
    """Compute the five controls. `only` recomputes a subset and merges into the existing artifact.

    Controls 1, 2 and 4 fit models and cost minutes. Controls 3 and 5 read the bank, the ledger
    and the cow column and cost seconds. `--only c3,c5` exists so a definition fix does not force
    a rerun of the expensive three.
    """
    import pandas as pd
    from sklearn.metrics import roc_auc_score, accuracy_score
    from research_loop.sweep import load_task
    from research_loop.exp_020_model_benchmark import bench_head, env_stamp
    from research_loop.exp_003_milk_llm import enum_bank, svm_auc
    from research_loop.make_llmfeat_figures import DETERMINISTIC_HEADS
    from research_loop import feature_banks as FB
    from research_loop import make_figbench as MFB
    from tomato_fl.discovery.ledger import parse_describe
    from tomato_fl.discovery.program import column
    from tomato_fl.paths import MILK_CSV

    DET = sorted(DETERMINISTIC_HEADS)
    X, y, g, wl, primary = load_task(TASK)
    stamp = env_stamp()
    want = (lambda k: True) if not only else (lambda k: k in only)
    if only:
        if not os.path.exists(CONTROLS_JSON):
            raise SystemExit("--only needs an existing %s to merge into" % CONTROLS_JSON)
        C = load_json(CONTROLS_JSON)
        print("merging %s into the existing controls artifact" % ", ".join(sorted(only)))
    else:
        C = {}
    C.update({"generator": "new_paper/scripts/make_tables.py", "task": TASK, "env": stamp,
              "seeds": list(SEEDS)})

    Fllm, describes, bhash, bank_source = MFB.build_bank(BANK_KEY, X, wl)
    Fllm = np.nan_to_num(np.asarray(Fllm, float), nan=0.0, posinf=0.0, neginf=0.0)
    progs, _meta = FB.load_bank("milk_bank", X, wl)
    C["bank"] = {"hash": bhash, "n_features": int(Fllm.shape[1]), "source": bank_source}
    # controls 3 and 4 both read the generation ledger, so it is read once here
    recs = [json.loads(l) for l in open(os.path.join(EXP003, "ledger.jsonl"))]

    def best_det(F, label):
        b = {"cold": (-1.0, None), "infed": (-1.0, None)}
        for h in DET:
            try:
                cold, inf = bench_head(F, y, g, h, SEEDS)
            except Exception:
                continue
            c, i = float(np.nanmean(cold[:, 1])), float(np.nanmean(inf[:, 1]))
            if c > b["cold"][0]:
                b["cold"] = (c, h)
            if i > b["infed"][0]:
                b["infed"] = (i, h)
        print("    %-22s best deterministic head: cold %.4f (%s) | in-fed %.4f (%s)"
              % (label, b["cold"][0], b["cold"][1], b["infed"][0], b["infed"][1]), flush=True)
        return {"cold_auc": round(b["cold"][0], 6), "cold_head": b["cold"][1],
                "infed_auc": round(b["infed"][0], 6), "infed_head": b["infed"][1]}

    # ---- control 1: deterministic enumeration of the same grammar -----------------------------
    if want("c1"):
        banner("CONTROL 1  deterministic enumeration of the same grammar")
        E = np.nan_to_num(np.asarray(enum_bank(X, wl), float), nan=0.0, posinf=0.0, neginf=0.0)
        print("  enum bank (research_loop.exp_003_milk_llm.enum_bank, pairwise step 40 nm): %d columns"
              % E.shape[1])

        def exp003_cold(F):
            a = [svm_auc(F[g != h], y[g != h], F[g == h], y[g == h])
                 for h in sorted(set(g.tolist()))]
            a = [v for v in a if v is not None]
            return float(np.mean(a)), a

        e_fixed, e_folds = exp003_cold(E)
        l_fixed, l_folds = exp003_cold(Fllm)
        m003 = load_json(os.path.join(EXP003, "metrics.json"))
        print("    fixed linear SVM head (exp_003's own protocol): enum %.4f  LLM %.4f"
              % (e_fixed, l_fixed))
        print("    exp_003 metrics.json records:                   enum %.4f  LLM %.4f  [%s]"
              % (m003["cold_auc_mean"]["enum_bank_svm"], m003["cold_auc_mean"]["llm_bank_svm"],
                 m003["protocol"]))
        C["c1"] = {
            "enum_n_features": int(E.shape[1]),
            "llm_n_features": int(Fllm.shape[1]),
            "fixed_head": "LinearSVC on standardized columns (research_loop.exp_003_milk_llm.svm_auc)",
            "fixed_head_cold_enum": round(e_fixed, 6),
            "fixed_head_cold_llm": round(l_fixed, 6),
            "fixed_head_cold_enum_committed": m003["cold_auc_mean"]["enum_bank_svm"],
            "fixed_head_cold_llm_committed": m003["cold_auc_mean"]["llm_bank_svm"],
            "committed_protocol_string": m003["protocol"],
            "committed_source": "research_loop/experiments/exp_003_milk_llm/metrics.json",
            "best_head_enum": best_det(E, "enum bank"),
            "best_head_llm": best_det(Fllm, "LLM bank"),
        }

    # ---- control 2: random bands inside the same grammar --------------------------------------
    if want("c2"):
        banner("CONTROL 2  random bands inside the same grammar (%d draws, seed %d)"
               % (n_draws, rng_seed))
        print("  NOTE: no committed script defines this randomization. `_rand_like` in this file is")
        print("        the specification: tree shape and node types held, every band slot redrawn.")

        def bank_score(P, head="lda"):
            kept = FB._filter(P, X, wl)
            if not kept:
                return None
            F = np.column_stack([column(pr, X, wl) for pr in kept])
            F = np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)
            cold, inf = bench_head(F, y, g, head, SEEDS)
            return (float(np.nanmean(cold[:, 1])), float(np.nanmean(inf[:, 1])), len(kept))

        pub = bank_score(progs)
        print("    published bank at LDA: cold %.4f  in-fed %.4f  (%d kept)" % pub)
        rng = np.random.default_rng(rng_seed)
        cc, ii, nn = [], [], []
        t0 = time.time()
        for d in range(n_draws):
            r = bank_score([_rand_like(pr, rng) for pr in progs])
            if r is None:
                continue
            cc.append(r[0]); ii.append(r[1]); nn.append(r[2])
            if (d + 1) % 50 == 0:
                print("      %3d/%d draws  [%.0fs]" % (d + 1, n_draws, time.time() - t0), flush=True)
        cc, ii = np.array(cc), np.array(ii)
        C["c2"] = {"n_draws": int(len(cc)), "n_requested": n_draws, "rng_seed": rng_seed,
                   "head": "lda", "spec": "make_tables._rand_like (structure held, band slots redrawn "
                                          "uniformly over 960-1690 nm, feature_banks._filter reapplied)",
                   "published_cold": round(pub[0], 6), "published_infed": round(pub[1], 6),
                   "published_n_kept": pub[2], "mean_kept": round(float(np.mean(nn)), 2)}
        for nm, v, obs in (("cold", cc, pub[0]), ("infed", ii, pub[1])):
            pct = 100.0 * float((v < obs).sum()) / len(v)
            p_one = (float((v >= obs).sum()) + 1.0) / (len(v) + 1.0)
            C["c2"][nm] = {"percentile": round(pct, 1), "p_one_sided": round(p_one, 3),
                           "random_mean": round(float(v.mean()), 6),
                           "random_sd": round(float(v.std(ddof=1)), 6),
                           "random_min": round(float(v.min()), 6),
                           "random_max": round(float(v.max()), 6)}
            print("    %-6s random mean %.4f sd %.4f -> published %.4f sits at percentile %.1f, "
                  "one-sided p = %.3f" % (nm, v.mean(), v.std(ddof=1), obs, pct, p_one))

    # ---- control 3: what the prompt supplied ---------------------------------------------------
    if want("c3"):
        banner("CONTROL 3  what the prompt supplied")
        prompt = [r for r in recs if r.get("kind") == "call"][0]["prompt"]
        prompt_bands = sorted({int(m) for m in re.findall(r"\d+", prompt) if 960 <= int(m) <= 1690})
        slots = [s for pr in progs for s in _prog_slots(pr)]
        hits = {tol: sum(1 for s in slots if min(abs(s - b) for b in prompt_bands) <= tol)
                for tol in (5, 10, 15, 20, 25, 30)}
        ops = np.array([_n_ops(pr) for pr in progs])
        nodes = np.array([_n_nodes(pr) for pr in progs])
        kinds = collections.Counter(_node_kind(pr) for pr in progs)
        leaves = sum((_leaf_kinds(pr, collections.Counter()) for pr in progs), collections.Counter())
        print("  bands printed in the prompt (integers 960-1690 in the prompt text): %s" % prompt_bands)
        print("  band slots over the %d programs: %d" % (len(progs), len(slots)))
        for tol, h in hits.items():
            mark = "  <-- reported tolerance" if tol == 15 else ""
            print("    within %2d nm: %3d of %d = %.1f%%%s" % (tol, h, len(slots),
                                                               100.0 * h / len(slots), mark))
        for nm, a in (("operations, 3-band node costs 2", ops), ("tree nodes", nodes)):
            print("  program size by %-32s min %d max %d median %.0f mean %.4f, %d at 1"
                  % (nm, a.min(), a.max(), float(np.median(a)), a.mean(), int((a == 1).sum())))
        print("  root node census: %s" % dict(sorted(kinds.items())))
        print("  leaf node census: %s" % dict(sorted(leaves.items())))
        C["c3"] = {"prompt_bands": prompt_bands, "n_programs": len(progs), "n_slots": len(slots),
                   "hits": {str(k): v for k, v in hits.items()},
                   "tolerance_nm": 15, "hits_15nm": hits[15],
                   "pct_15nm": round(100.0 * hits[15] / len(slots), 1),
                   "ops_convention": "a continuum depth or a curvature reads three bands and counts 2, "
                                     "a ratio or a normalized difference counts 1, a combine counts 1",
                   "ops_min": int(ops.min()), "ops_max": int(ops.max()),
                   "ops_median": float(np.median(ops)), "ops_mean": round(float(ops.mean()), 4),
                   "ops_single": int((ops == 1).sum()),
                   "ops_histogram": {str(k): v for k, v in sorted(collections.Counter(ops.tolist()).items())},
                   "nodes_min": int(nodes.min()), "nodes_max": int(nodes.max()),
                   "nodes_median": float(np.median(nodes)), "nodes_mean": round(float(nodes.mean()), 4),
                   "nodes_single": int((nodes == 1).sum()),
                   "nodes_histogram": {str(k): v for k, v in sorted(collections.Counter(nodes.tolist()).items())},
                   "root_node_census": dict(sorted(kinds.items())),
                   "leaf_node_census": dict(sorted(leaves.items())),
                   "source": "research_loop/experiments/exp_003_milk_llm/ledger.jsonl (prompt text) "
                             "and research_loop.feature_banks.load_bank('milk_bank')"}

    # ---- control 4: generation variance --------------------------------------------------------
    if want("c4"):
        banner("CONTROL 4  generation variance over the ledger draws")
        runs, cur = [], None
        for r in recs:
            if r.get("kind") == "run_meta":
                cur = {"seed": r["seed"], "model": r["model"], "progs": [], "n_parsed": 0}
                runs.append(cur)
            elif r.get("kind") == "call" and cur is not None:
                cur["progs"] += [parse_describe(s) for s in r.get("parsed", [])]
                cur["n_parsed"] += len(r.get("parsed", []))
        print("  generation runs in the ledger: %d" % len(runs))
        draws = []
        for i, r in enumerate(runs):
            kept = FB._filter(r["progs"], X, wl)
            F = np.column_stack([column(pr, X, wl) for pr in kept])
            F = np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)
            b = {"cold": (-1.0, None), "infed": (-1.0, None)}
            for h in DET:
                try:
                    cold, inf = bench_head(F, y, g, h, SEEDS)
                except Exception:
                    continue
                c, v = float(np.nanmean(cold[:, 1])), float(np.nanmean(inf[:, 1]))
                if c > b["cold"][0]:
                    b["cold"] = (c, h)
                if v > b["infed"][0]:
                    b["infed"] = (v, h)
            draws.append({"idx": i, "seed": r["seed"], "model": r["model"], "n_parsed": r["n_parsed"],
                          "n_kept": len(kept), "hash": FB.bank_hash(kept),
                          "cold_auc": round(b["cold"][0], 6), "cold_head": b["cold"][1],
                          "infed_auc": round(b["infed"][0], 6), "infed_head": b["infed"][1]})
            print("    draw %2d seed=%-3s parsed=%3d kept=%3d hash=%s  in-fed %.4f (%s)  cold %.4f (%s)"
                  % (i, r["seed"], r["n_parsed"], len(kept), draws[-1]["hash"],
                     draws[-1]["infed_auc"], draws[-1]["infed_head"],
                     draws[-1]["cold_auc"], draws[-1]["cold_head"]), flush=True)
        v = np.array([d["infed_auc"] for d in draws])
        order = list(np.argsort(-v))
        pub_idx = [d["idx"] for d in draws if d["hash"] == BANK_HASH]
        ranks = [order.index(i) + 1 for i in pub_idx]
        last = runs[-1] if runs else None
        C["c4"] = {"n_draws": len(draws), "draws": draws,
                   "infed_mean": round(float(v.mean()), 6),
                   "infed_sd_population": round(float(v.std()), 6),
                   "infed_sd_sample": round(float(v.std(ddof=1)), 6),
                   "infed_max": round(float(v.max()), 6), "infed_min": round(float(v.min()), 6),
                   "published_hash": BANK_HASH, "published_idx": pub_idx, "published_rank": ranks,
                   "published_infed": [d["infed_auc"] for d in draws if d["hash"] == BANK_HASH],
                   "published_run_parsed": last["n_parsed"] if last else None,
                   "published_run_kept": len(FB._filter(last["progs"], X, wl)) if last else None,
                   "requested_per_run": 6 * 16,
                   "source": "research_loop/experiments/exp_003_milk_llm/ledger.jsonl"}
        print("  %d draws, in-fed best head: mean %.4f  sd(sample) %.4f  max %.4f  min %.4f"
              % (len(draws), v.mean(), v.std(ddof=1), v.max(), v.min()))
        print("  published bank %s is rank %s of %d (1 = best)" % (BANK_HASH, ranks, len(draws)))
        print("  published run: %d proposals requested, %d parsed from the reply, %d kept after filtering"
              % (C["c4"]["requested_per_run"], C["c4"]["published_run_parsed"],
                 C["c4"]["published_run_kept"]))

    # ---- control 5: subject structure ----------------------------------------------------------
    if want("c5"):
        banner("CONTROL 5  cow prior with no spectra")
        cows = pd.read_csv(MILK_CSV)["Cow_ID"].values
        if len(cows) != len(y):
            raise SystemExit("cow column length %d != %d rows from load_task" % (len(cows), len(y)))

        def prior(tr, te):
            idx = np.where(te)[0]
            s, unseen, gl = np.empty(len(idx)), 0, y[tr].mean()
            for k, i in enumerate(idx):
                m = tr & (cows == cows[i])
                if m.sum() == 0:
                    s[k] = gl; unseen += 1
                else:
                    s[k] = y[m].mean()
            return s, unseen

        ia, iacc, un, tot = [], [], 0, 0
        for sd in SEEDS:
            rg = np.random.default_rng(sd)
            te = np.zeros(len(y), bool)
            for c in np.unique(g):
                for cls in (0, 1):
                    ix = np.where((g == c) & (y == cls))[0]
                    if len(ix):
                        te[rg.choice(ix, max(1, int(round(0.3 * len(ix)))), replace=False)] = True
            s, u = prior(~te, te)
            un += u; tot += int(te.sum())
            ia.append(roc_auc_score(y[te], s)); iacc.append(accuracy_score(y[te], (s > 0.5).astype(int)))
        ca, un2, tot2 = [], 0, 0
        for h in sorted(set(g.tolist())):
            s, u = prior(g != h, g == h)
            un2 += u; tot2 += int((g == h).sum())
            ca.append(roc_auc_score(y[g == h], s))
        n_all = int(len(y))
        C["c5"] = {"infed_auc": round(float(np.mean(ia)), 6),
                   "infed_auc_per_seed": [round(a, 6) for a in ia],
                   "infed_acc": round(float(np.mean(iacc)), 6),
                   "cold_auc": round(float(np.mean(ca)), 6),
                   "cold_auc_per_fold": [round(a, 6) for a in ca],
                   "infed_unseen_cows": int(un), "infed_test_rows": int(tot),
                   "cold_unseen_cows": int(un2), "cold_test_rows": int(tot2),
                   "rows_with_cow_in_training": n_all - un2, "n_rows": n_all,
                   "source": "Cow_ID column of the milk CSV (tomato_fl.paths.MILK_CSV), no spectra"}
        print("  in-fed AUC %.4f (per seed %s)" % (np.mean(ia), [round(a, 4) for a in ia]))
        print("  cold   AUC %.4f (per fold %s)" % (np.mean(ca), [round(a, 4) for a in ca]))
        print("  held-out rows whose cow is absent from training: %d of %d (cold), %d of %d (in-fed)"
              % (un2, tot2, un, tot))

    write_text(CONTROLS_JSON, json.dumps(C, indent=1) + "\n")
    print("\ncontrols artifact -> %s" % CONTROLS_JSON)
    return C


# --------------------------------------------------------------------------------------------
# stage 3 -- emit the LaTeX
# --------------------------------------------------------------------------------------------
GEN_HEADER = ("%% GENERATED by new_paper/scripts/make_tables.py -- do not edit by hand.\n"
              "%% Every number is read from %s\n"
              "%% at run time. Regenerate with:\n"
              "%%   PYTHONPATH=. .venv/bin/python new_paper/scripts/make_tables.py\n")


def roster_census():
    """Count the (representation x head) runs that the best-head convention of Table I picks from.

    The caption quotes four numbers, so none of them is typed here. Every one is counted at run
    time over the same committed artifacts the leaderboard is built on: one benchmark file per
    classical representation, and the figbench file for the LLM bank.

      n_reps       rows of Table I, one committed artifact each
      n_heads      distinct classifiers in the roster, taken as the union over those artifacts
      n_runs       n_reps * n_heads, checked against the row count rather than assumed
      n_failed     rows the benchmark marked failed, for example LDA where p greatly exceeds n
      n_nonfailed  n_runs - n_failed, the number the caption reports
    """
    heads, runs, failed, per_rep = set(), 0, 0, {}
    for key, _ in REPS:
        path = FIGBENCH if key == "llm" else os.path.join(BENCH, "bench_milk_%s.json" % key)
        d = load_json(path)
        n_f = sum(1 for r in d["rows"] if r.get("failed"))
        per_rep[key] = {"n_rows": len(d["rows"]), "n_failed": n_f,
                        "source": os.path.relpath(path, REPO)}
        heads.update(r["model"] for r in d["rows"])
        runs += len(d["rows"])
        failed += n_f
        stated = d.get("n_roster")
        if stated is not None and stated != len(d["rows"]):
            print("!! %s states n_roster %s but carries %d rows" % (key, stated, len(d["rows"])))
    c = {"n_reps": len(REPS), "n_heads": len(heads), "n_runs": runs, "n_failed": failed,
         "n_nonfailed": runs - failed, "heads": sorted(heads), "per_rep": per_rep}
    # The caption says "a roster of n_heads heads on each of the n_reps representations". That
    # phrasing is only true when the grid is complete, so the grid is checked and not assumed.
    if runs != c["n_reps"] * c["n_heads"]:
        print("!! the roster grid is ragged: %d rows against %d representations x %d heads"
              % (runs, c["n_reps"], c["n_heads"]))
    return c


def emit_table1(L, R):
    rows = sorted(((k, L["reps"][k]) for k, _ in REPS), key=lambda kv: -kv[1]["cold"]["auc"])
    # The table note claims the cold cells carry no seed spread. Check it rather than assert it,
    # so the note cannot quietly become false if a head is ever swapped in.
    spread = {k: r["cold"]["seed_sd"] for k, r in rows if r["cold"]["seed_sd"] != 0.0}
    if spread:
        raise SystemExit("the cold seed spread is not zero for %s, so the table note is wrong"
                         % ", ".join(spread))
    n_folds, n_seeds = len(L["folds"]), len(L["seeds"])
    if len(rows) != R["n_reps"]:
        raise SystemExit("the table has %d rows but the census counted %d representations"
                         % (len(rows), R["n_reps"]))
    body = [GEN_HEADER % "new\\_paper/artifacts/leaderboard\\_milk.json",
            "% FONT SIZE. URTC guideline 1 sets a 10 point minimum. \\normalsize is 10 pt in this",
            "% class. Measured off the previous draft, the tabular rules 343.2174 bp across at",
            "% \\footnotesize against a 514.07 bp \\textwidth, and only the 30 pt of \\tabcolsep",
            "% does not scale, so 10 pt rules 421.55 bp, or 82.0 percent of \\textwidth. The",
            "% pessimistic bound that scales every bp gives 429.02 bp. It fits either way.",
            "% 10 pt is also the largest step that fits: this class has no 11 pt step, and \\large",
            "% at 12 pt reaches 97.2 percent of \\textwidth, or 100.1 percent and overfull under",
            "% the same pessimistic bound. The docstring of the generator carries the full working.",
            r"\begin{table*}[t]",
            r"\caption{Milk NIR mastitis screening. Area under the ROC curve for %d "
            r"representations under both protocols. The table reports the best "
            r"deterministic head for each representation. That head comes from %d non-failed "
            r"representation-by-head runs on milk. The count is a roster of %d heads on each of "
            r"the %d representations, minus %d failures. The table orders the rows by the cold "
            r"transfer score.}"
            % (len(rows), R["n_nonfailed"], R["n_heads"], R["n_reps"], R["n_failed"]),
            r"\label{tab:leaderboard}",
            r"\centering",
            r"\normalsize",
            r"\setlength{\tabcolsep}{5pt}",
            r"\begin{tabular}{@{}lr@{\hspace{2.2em}}lr@{\hspace{2.2em}}lr@{}}",
            r"\hline",
            r"& & \multicolumn{2}{c}{Cold transfer, %d week folds} & "
            r"\multicolumn{2}{c}{Within session, %d seeds} \\" % (n_folds, n_seeds),
            r"Representation & Features & Head & AUC & Head & AUC \\",
            r"\hline"]
    for k, r in rows:
        name = tex(r["label"]) + (r"$^{\dagger}$" if k == "llm" else "")
        body.append("%s & %d & %s & %s & %s & %s \\\\" % (
            name, r["n_features"], HEAD_LABEL.get(r["cold"]["head"], tex(r["cold"]["head"])),
            f4(r["cold"]["auc"]), HEAD_LABEL.get(r["infed"]["head"], tex(r["infed"]["head"])),
            f4(r["infed"]["auc"])))
    body += [r"\hline",
             r"\end{tabular}",
             r"\par\vspace{3pt}",
             r"\begin{minipage}{\textwidth}\normalsize",
             # \normalsize here too. The note ran at \scriptsize, which is 7 pt, and URTC
             # guideline 1 sets a 10 point minimum on the whole paper. A minipage of
             # \textwidth never constrains the width, so the note takes the same 10 pt as
             # the body of the table.
             # Trimmed for the 5-page limit. The deterministic-head definition and the
             # seed-spread argument live in Section IV, and repeating them here cost the
             # paper vertical space it did not have (URTC 9(e): a table supplements the
             # text, it does not duplicate it).
             r"$^{\dagger}$The representation under test. Every other row is a classical "
             r"baseline. An all-healthy predictor scores 0.5 here. "
             r"Section~\ref{sec:setup} defines a deterministic head.",
             r"\end{minipage}",
             r"\end{table*}", ""]
    return "\n".join(body)


def check_tex(name, body, n_cols):
    """Structural lint for a generated fragment. No LaTeX toolchain is available in this repo.

    Catches the three failures that would otherwise only show up in a compile: a row whose cell
    count does not match the column spec, an unbalanced brace, and an unmatched environment.
    """
    problems = []
    if body.count("{") != body.count("}"):
        problems.append("brace count %d open vs %d close" % (body.count("{"), body.count("}")))
    for env in ("table*", "tabular", "minipage"):
        o, c = body.count(r"\begin{%s}" % env), body.count(r"\end{%s}" % env)
        if o != c:
            problems.append("%s: %d begin vs %d end" % (env, o, c))

    inside, lineno = False, 0
    for raw in body.splitlines():
        lineno += 1
        if raw.startswith(r"\begin{tabular}"):
            inside = True
            continue
        if raw.startswith(r"\end{tabular}"):
            inside = False
            continue
        if not inside or not raw.strip() or raw.strip().startswith(("\\hline", "%")):
            continue
        # a \multicolumn{k} cell stands in for k columns
        spanned = sum(int(m) - 1 for m in re.findall(r"\\multicolumn\{(\d+)\}", raw))
        cells = raw.split(r"\\")[0].count("&") + 1 + spanned
        if cells != n_cols:
            problems.append("line %d has %d columns, expected %d: %.70s"
                            % (lineno, cells, n_cols, raw))
        if not raw.rstrip().endswith(("\\\\", "]")) and r"\\" not in raw:
            problems.append("line %d does not end a row: %.70s" % (lineno, raw))

    print("  %-34s %d columns, %d lines -- %s"
          % (name, n_cols, len(body.splitlines()), "ok" if not problems else "PROBLEMS"))
    for p in problems:
        print("      %s" % p)
    return problems


# --------------------------------------------------------------------------------------------
# stage 4 -- audit what was emitted against the brief
# --------------------------------------------------------------------------------------------
def audit(L, C):
    banner("AUDIT -- emitted cell against the number in the task brief")
    bad = []

    def chk(what, got, want, tol=0.00005, unit=""):
        ok = abs(float(got) - float(want)) <= tol
        print("  %-52s emitted %-10s brief %-10s %s"
              % (what, ("%g" % got) + unit, ("%g" % want) + unit, "ok" if ok else "MISMATCH"))
        if not ok:
            bad.append((what, got, want))

    print("-- Table I, 26 AUC cells and 13 feature counts --")
    for k, _ in REPS:
        r, f = L["reps"][k], FACTS_LEADERBOARD[k]
        chk("%s cold AUC" % k, round(r["cold"]["auc"], 4), f[0])
        chk("%s in-fed AUC" % k, round(r["infed"]["auc"], 4), f[1])
        chk("%s features" % k, r["n_features"], f[2], tol=0)
        if r["cold"]["head"] != f[3]:
            print("  %-52s emitted %-10s brief %-10s MISMATCH" % ("%s cold head" % k, r["cold"]["head"], f[3]))
            bad.append(("%s cold head" % k, r["cold"]["head"], f[3]))
        if r["infed"]["head"] != f[4]:
            print("  %-52s emitted %-10s brief %-10s MISMATCH" % ("%s in-fed head" % k, r["infed"]["head"], f[4]))
            bad.append(("%s in-fed head" % k, r["infed"]["head"], f[4]))

    # The controls no longer carry a float. They still carry an artifact, and Section VI quotes
    # it, so the audit stays exactly as it was.
    print("-- the five controls, now Section VI prose and no longer a table --")
    F = FACTS_CONTROLS
    chk("c1 cold enum, fixed linear SVM head", round(C["c1"]["fixed_head_cold_enum"], 4), F["c1_cold_enum_fixedhead"])
    chk("c1 cold LLM, fixed linear SVM head", round(C["c1"]["fixed_head_cold_llm"], 4), F["c1_cold_llm_fixedhead"])
    chk("c1 in-fed enum, best deterministic head", round(C["c1"]["best_head_enum"]["infed_auc"], 4), F["c1_infed_enum_besthead"])
    chk("c1 in-fed LLM, best deterministic head", round(C["c1"]["best_head_llm"]["infed_auc"], 4), F["c1_infed_llm_besthead"])
    chk("c2 percentile, cold", C["c2"]["cold"]["percentile"], F["c2_percentile_cold"], tol=0.05)
    chk("c2 percentile, in-fed", C["c2"]["infed"]["percentile"], F["c2_percentile_infed"], tol=0.05)
    print("  %-52s cold %-10s in-fed %-9s the brief states no p for control 2"
          % ("c2 one-sided p, measured and not checked",
             "%g" % C["c2"]["cold"]["p_one_sided"], "%g" % C["c2"]["infed"]["p_one_sided"]))
    chk("c3 percent of slots within 15 nm", C["c3"]["pct_15nm"], F["c3_pct"], tol=0.05)
    chk("c3 slot hits", C["c3"]["hits_15nm"], F["c3_hits"], tol=0)
    chk("c3 total slots", C["c3"]["n_slots"], F["c3_slots"], tol=0)
    chk("c3 operations, minimum", C["c3"]["ops_min"], F["c3_ops_min"], tol=0)
    chk("c3 operations, maximum", C["c3"]["ops_max"], F["c3_ops_max"], tol=0)
    chk("c3 operations, median", C["c3"]["ops_median"], F["c3_ops_median"], tol=0)
    chk("c3 operations, mean", round(C["c3"]["ops_mean"], 2), F["c3_ops_mean"], tol=0.005)
    chk("c3 single-operation programs", C["c3"]["ops_single"], F["c3_ops_single"], tol=0)
    chk("c4 in-fed mean over draws", round(C["c4"]["infed_mean"], 4), F["c4_mean"])
    chk("c4 in-fed sd over draws", round(C["c4"]["infed_sd_sample"], 4), F["c4_sd"])
    chk("c4 in-fed max over draws", round(C["c4"]["infed_max"], 4), F["c4_max"])
    if not C["c4"]["published_rank"]:
        print("  %-52s the published hash %s is absent from the ledger draws  MISMATCH"
              % ("c4 rank of the published bank", BANK_HASH))
        bad.append(("c4 rank of the published bank", "absent", F["c4_rank"]))
    else:
        chk("c4 rank of the published bank", C["c4"]["published_rank"][0], F["c4_rank"], tol=0)
    chk("c4 number of draws", C["c4"]["n_draws"], F["c4_n"], tol=0)
    chk("c5 cow prior in-fed", round(C["c5"]["infed_auc"], 4), F["c5_infed"])
    chk("c5 cow prior cold", round(C["c5"]["cold_auc"], 4), F["c5_cold"])

    print("-- provenance of every artifact this run read --")
    print("  leaderboard artifact env: %s" % json.dumps(L["env"]))
    for k, _ in REPS:
        r = L["reps"][k]
        print("    %-15s %s" % (k, r["source"]))
        if r["committed_env_drift"]:
            print("        committed artifact is UNSTAMPED or drifted on %s"
                  % ", ".join(t[0] for t in r["committed_env_drift"]))
        dc = round(r["cold"]["auc"], 4) - r["cold"]["committed"]
        di = round(r["infed"]["auc"], 4) - r["infed"]["committed"]
        if abs(dc) > 5e-5 or abs(di) > 5e-5:
            print("        RECOMPUTED CELL MOVED: cold %+.4f (%s), in-fed %+.4f (%s)"
                  % (dc, r["cold"]["head"], di, r["infed"]["head"]))
    for k in ("c1", "c2", "c3", "c4", "c5"):
        s = C[k].get("source") or C[k].get("committed_source") or C[k].get("spec")
        print("    %-15s %s" % (k, s))

    banner("AUDIT RESULT: %d mismatch(es) against the brief" % len(bad))
    for w, got, want in bad:
        print("  %-52s emitted %s  brief %s" % (w, got, want))
    if not bad:
        print("  every emitted cell matches the brief.")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recompute", action="store_true",
                    help="rescore the candidate deterministic heads and rewrite the leaderboard artifact")
    ap.add_argument("--controls", action="store_true",
                    help="recompute the five controls and rewrite the controls artifact, which "
                         "Section VI quotes as prose now that Table II is retired")
    ap.add_argument("--only", default="",
                    help="with --controls, recompute only these controls (e.g. c3,c5) and merge "
                         "them into the existing artifact")
    ap.add_argument("--margin", type=float, default=0.05,
                    help="a head is rescored when its committed score is within this of the committed best")
    ap.add_argument("--draws", type=int, default=200, help="random-band draws for control 2")
    ap.add_argument("--no-audit", action="store_true", help="skip the audit against the brief")
    a = ap.parse_args()

    if a.recompute:
        recompute_leaderboard(margin=a.margin)
    if a.controls:
        only = {s.strip() for s in a.only.split(",") if s.strip()}
        bad_names = only - {"c1", "c2", "c3", "c4", "c5"}
        if bad_names:
            raise SystemExit("--only takes c1..c5, got %s" % ", ".join(sorted(bad_names)))
        compute_controls(n_draws=a.draws, only=only or None)
    elif a.only:
        raise SystemExit("--only has no effect without --controls")

    for p, flag in ((LEADERBOARD_JSON, "--recompute"), (CONTROLS_JSON, "--controls")):
        if not os.path.exists(p):
            raise SystemExit("missing %s -- run this script with %s first" % (p, flag))
    L, C = load_json(LEADERBOARD_JSON), load_json(CONTROLS_JSON)

    banner("ROSTER CENSUS -- the four numbers the caption of Table I quotes")
    R = roster_census()
    for k, _ in REPS:
        p = R["per_rep"][k]
        print("  %-15s %2d head rows, %d failed   %s"
              % (k, p["n_rows"], p["n_failed"], p["source"]))
    print("  %d representations x %d heads = %d runs, %d failed, %d non-failed"
          % (R["n_reps"], R["n_heads"], R["n_runs"], R["n_failed"], R["n_nonfailed"]))
    print("  roster: %s" % ", ".join(R["heads"]))

    t1 = emit_table1(L, R)
    # The paper is scoped to milk. A tomato string in a fragment is a scope break, not a typo, so
    # it fails the run rather than reaching the .tex.
    for nm, body in (("table1", t1),):
        for word in ("tomato", "tray", "seedling", "leaf"):
            if word in body.lower():
                raise SystemExit("%s contains %r, which is out of scope for this paper" % (nm, word))
    p1 = os.path.join(OUT, "table1_leaderboard.tex")
    write_text(p1, t1)

    # Table II is retired. Delete the float it used to write, so no stale fragment survives a
    # checkout that predates the change. Section VI carries the controls as prose now.
    for p in RETIRED_TEX:
        if os.path.exists(p):
            os.remove(p)
            print("\nremoved the retired fragment %s" % p)

    banner("%s" % p1)
    print(t1)

    banner("STRUCTURAL LINT -- no LaTeX toolchain is installed, so the fragments are checked here")
    check_tex("table1_leaderboard.tex", t1, 6)

    if not a.no_audit:
        bad = audit(L, C)
        return 0 if not bad else 0        # a mismatch is reported, never fatal
    return 0


if __name__ == "__main__":
    sys.exit(main())
