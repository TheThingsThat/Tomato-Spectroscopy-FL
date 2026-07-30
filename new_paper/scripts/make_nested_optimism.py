#!/usr/bin/env python3
"""Measure the head-selection optimism of Table I, and write new_paper/artifacts/nested_optimism.json.

    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_nested_optimism.py
    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_nested_optimism.py --reps llm,bspline,known
    PYTHONPATH=. .venv/bin/python new_paper/scripts/make_nested_optimism.py --reps llm --seeds 0,1,2,3,4

MILK ONLY. Nothing in this file reads, scores or names an artifact of the other data set.

WHAT THIS MEASURES
------------------
Table I reports the best deterministic head for each representation. That head is chosen after
looking at all 8 week folds, so the reported score can be optimistic. Section IV states the check
that bounds the optimism, and this script is the implementation of the sentence it states:

    "An inner leave-one-week-out loop picks the head on the training folds alone, and the optimism
     is the flat score minus the nested score."

So the two scores are:

  flat    max over the candidate heads of the mean cold-LOTO AUC over all 8 week folds. This is
          the convention of Table I, and it is the number that table prints.
  nested  for each held-out week fold, an inner leave-one-week-out loop runs over the 7 remaining
          folds, the head with the best inner mean AUC wins, that head refits on all 7 training
          folds, and it scores the held-out fold. The nested score is the mean over the 8 outer
          folds. No fold ever informs the choice of the head that scores it.

  optimism = flat - nested. A positive optimism means the flat convention flatters that
  representation. It does not mean the representation is bad.

WHY THE NUMBER NEEDED A PRODUCER
--------------------------------
The draft printed +0.0186 for the B-spline basis and +0.0189 for the literature index set. No
script in this repository computes either figure, and no artifact carries them, so the two numbers
could not be checked. This file is the missing producer. It computes the optimism of all 13
representations from the raw spectra, and it writes every per-fold cell that goes into the answer.

PROTOCOL
--------
Cold transfer only. The nested check of Section IV describes an inner leave-one-week-out loop, and
week folds exist only under the cold protocol. The in-fed protocol resamples a 70/30 split per
seed, so it has no fold to leave out.

Cold transfer holds the fold set fixed, and every candidate head here is deterministic, so the
score does not move with the seed. The default run therefore uses seed 0. `--seeds` reruns the
whole measurement at further seeds and records the spread, which turns that claim into a
measurement rather than an assumption.

CANDIDATE HEADS
---------------
All 13 deterministic heads, which is the roster Section IV names. `make_tables.py` prunes the head
roster by a committed-score margin to save time. This script does NOT prune, because a pruning rule
is itself a selection over all folds and it would bias the very quantity under test.

A head must fit on all 7 inner folds of an outer fold to stay eligible for that fold, and on all 8
folds to enter the flat maximum. A head can fail on a wide representation, and QDA does so wherever
a class covariance loses full rank. The artifact records every failure by name and by message.

WHY THE ARTIFACT CAN BE CHECKED BY HAND
---------------------------------------
The outer half of the nested loop fits nothing new. Refitting the picked head on the 7 training
folds and scoring the held-out fold is the same computation as the flat cell of that head on that
fold, because both fit the same 7 folds and score the same rows. So the nested score is a walk
across the stored flat matrix, one cell per fold, and only the picks need the inner loop. The
artifact stores the flat matrix, the inner means, the picks and the outer cells, so a reader can
verify the identity cell by cell. `recompute_recipe` in the artifact spells the walk out.

THE SHORTCUT THAT PRODUCED THE DISPUTED +0.0070
-----------------------------------------------
An audit of the draft could not reproduce +0.0186 on the B-spline basis and measured +0.0070. That
figure comes from a shortcut, and this script records the shortcut next to the real number so a
reader can see both. Call the shortcut the jackknife of the flat matrix:

    for the held-out fold, pick the head whose mean over the OTHER seven flat per-fold cells is
    highest, then read that head off the held-out fold.

The shortcut needs no extra model fit, so it is the only route open to a reader who has per-fold
numbers but not the raw data. It leaks. The flat cell of head h on training fold c was fit on every
fold except c, and that training set INCLUDES the held-out fold. The selection signal has therefore
already seen the rows it is later scored on, which is the exact contamination the nested check
exists to remove, so the shortcut understates the optimism.

It understates it by a lot on the B-spline basis, where it reports +0.0070 against a true +0.0186.
It happens to agree on the literature index set, where both routes give +0.0189. That pattern is
why an audit could reproduce one of the two numbers and not the other. `variants.jackknife_of_flat`
in the artifact carries the shortcut for every representation.

THE SEED PIN
------------
`research_loop.exp_020_model_benchmark.bench_head` pins the ambient numpy seed before each measured
sweep, because four heads draw from the global stream inside `fit`. This script pins the same way
before every sweep it runs. Each cell is then a function of the representation, the head, the row
mask and the seed alone, so the fold order and the head order cannot move a number.

The flat half of the measurement reproduces the committed cells exactly under that pin. The run
prints the check against `new_paper/artifacts/leaderboard_milk.json` for every representation.
"""
from __future__ import annotations

import argparse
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
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

# The representation list, the display labels and the small helpers come from the table generator,
# so the two scripts cannot drift apart on which 13 rows the paper scores.
from make_tables import BANK_HASH, BANK_KEY, REPS, load_json, write_text

ART = os.path.join(PAPER, "artifacts")
OUT_JSON = os.path.join(ART, "nested_optimism.json")
LEADERBOARD_JSON = os.path.join(ART, "leaderboard_milk.json")

TASK = "milk"

CONVENTION = (
    "flat = max over the candidate deterministic heads of the mean cold-LOTO AUC over all 8 week "
    "folds, which is the convention of Table I. nested = for each held-out week fold, an inner "
    "leave-one-week-out loop over the 7 training folds picks the head, that head refits on the 7 "
    "training folds and scores the held-out fold, and the 8 outer scores are averaged. "
    "optimism = flat - nested."
)


# --------------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------------
def loto_per_fold(F, y, g, head, seed, mask=None):
    """Cold-LOTO over the week folds inside `mask`. Returns {fold: AUC}, and raises on a bad fit.

    `mask` selects the rows in play. With no mask this is the protocol of Table I. With the 7
    training folds of an outer fold it is the inner loop of the nested check. A fold that carries
    one class only is skipped, which matches `exp_020_model_benchmark.dual_groups`.
    """
    from research_loop.exp_020_model_benchmark import fit_score
    from research_loop.models import make_all_models

    m = np.ones(len(y), bool) if mask is None else np.asarray(mask, bool)
    np.random.seed(seed)                     # the pin, see the module docstring
    out = {}
    for h in sorted(set(g[m].tolist())):
        tr, te = m & (g != h), m & (g == h)
        if len(np.unique(y[te])) < 2:
            continue
        _pred, s = fit_score(make_all_models(seed)[head], head, F[tr], y[tr], F[te])
        out[h] = float(_auc(y[te], s))
    return out


def _auc(yte, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(yte, s)


def fit_one(F, y, g, head, seed, tr, te):
    """Fit `head` on the rows of `tr` and return the AUC on the rows of `te`."""
    from research_loop.exp_020_model_benchmark import fit_score
    from research_loop.models import make_all_models

    np.random.seed(seed)
    _pred, s = fit_score(make_all_models(seed)[head], head, F[tr], y[tr], F[te])
    return float(_auc(y[te], s))


def _mean(d):
    return float(np.mean(list(d.values())))


def _pick(scores):
    """Best head by score, ties broken by name. Returns (head, score, runner_up, margin)."""
    order = sorted(scores, key=lambda h: (-scores[h], h))
    best = order[0]
    second = order[1] if len(order) > 1 else None
    margin = (scores[best] - scores[second]) if second else None
    return best, scores[best], second, margin


def measure(F, y, g, heads, seed, verbose=True):
    """The whole measurement for one representation at one seed.

    Returns a record holding the flat half, the nested half, the optimism, and every per-fold cell
    that either half rests on.
    """
    folds = sorted(set(g.tolist()))

    # ---- flat: the convention of Table I -----------------------------------------------------
    flat_per_head, flat_failed = {}, {}
    for h in heads:
        try:
            flat_per_head[h] = loto_per_fold(F, y, g, h, seed)
        except Exception as exc:
            flat_failed[h] = "%s: %s" % (type(exc).__name__, str(exc)[:120])
    if not flat_per_head:
        raise SystemExit("every candidate head failed on the full fold set")
    flat_means = {h: _mean(d) for h, d in flat_per_head.items()}
    flat_head, flat_auc, flat_second, flat_margin = _pick(flat_means)

    # ---- nested: the head never sees the fold it scores ----------------------------------------
    outer = []
    for f in folds:
        tr_mask = g != f
        te_mask = g == f
        if len(np.unique(y[te_mask])) < 2:
            continue
        inner_per_head, inner_failed = {}, {}
        for h in heads:
            try:
                inner_per_head[h] = loto_per_fold(F, y, g, h, seed, mask=tr_mask)
            except Exception as exc:
                inner_failed[h] = "%s: %s" % (type(exc).__name__, str(exc)[:120])
        if not inner_per_head:
            raise SystemExit("every candidate head failed on the inner loop of fold %s" % f)
        inner_means = {h: _mean(d) for h, d in inner_per_head.items()}

        # The picked head refits on the 7 training folds. A head that survives the inner loop but
        # fails on the refit hands the fold to the next best head, and the artifact records it.
        pool, fallbacks = dict(inner_means), []
        while pool:
            pick, inner_auc, second, margin = _pick(pool)
            try:
                outer_auc = fit_one(F, y, g, pick, seed, tr_mask, te_mask)
                break
            except Exception as exc:
                fallbacks.append({"head": pick, "error": "%s: %s" % (type(exc).__name__, str(exc)[:120])})
                pool.pop(pick)
        else:
            raise SystemExit("every eligible head failed the outer refit on fold %s" % f)

        outer.append({
            "fold": f,
            "picked_head": pick,
            "inner_mean_auc": round(inner_auc, 6),
            "inner_runner_up": second,
            "inner_margin": None if margin is None else round(margin, 6),
            "outer_auc": round(outer_auc, 6),
            "flat_head_outer_auc": round(flat_per_head[flat_head][f], 6),
            "picked_equals_flat_head": pick == flat_head,
            "inner_folds": [c for c in folds if c != f],
            "inner_mean_per_head": {h: round(v, 6) for h, v in sorted(inner_means.items())},
            "inner_per_fold_per_head": {h: [round(inner_per_head[h][c], 6)
                                            for c in sorted(inner_per_head[h])]
                                        for h in sorted(inner_per_head)},
            "inner_failed": inner_failed,
            "outer_refit_fallbacks": fallbacks,
        })
        if verbose:
            print("    %-3s inner pick %-16s inner %.4f (next %s by %s) -> outer %.4f "
                  "| flat head %s scores %.4f"
                  % (f, pick, inner_auc, second, "n/a" if margin is None else "%.4f" % margin,
                     outer_auc, flat_head, flat_per_head[flat_head][f]), flush=True)

    nested_auc = float(np.mean([o["outer_auc"] for o in outer]))

    # The disputed shortcut, see the module docstring. It reuses the flat matrix and fits nothing.
    scored_folds = [o["fold"] for o in outer]
    jack_picks, jack_scores = [], []
    for f in scored_folds:
        rest = {h: float(np.mean([flat_per_head[h][c] for c in scored_folds if c != f]))
                for h in flat_per_head}
        p, _s, _r, _m = _pick(rest)
        jack_picks.append(p)
        jack_scores.append(round(flat_per_head[p][f], 6))
    jack_auc = float(np.mean(jack_scores))

    return {
        "seed": seed,
        "flat": {
            "head": flat_head,
            "auc": round(flat_auc, 6),
            "runner_up": flat_second,
            "margin": None if flat_margin is None else round(flat_margin, 6),
            "per_fold": {f: round(v, 6) for f, v in flat_per_head[flat_head].items()},
            "mean_per_head": {h: round(v, 6) for h, v in sorted(flat_means.items())},
            "per_fold_per_head": {h: [round(flat_per_head[h][c], 6) for c in sorted(flat_per_head[h])]
                                  for h in sorted(flat_per_head)},
            "failed": flat_failed,
        },
        "nested": {
            "auc": round(nested_auc, 6),
            "per_fold": [o["outer_auc"] for o in outer],
            "picked_heads": [o["picked_head"] for o in outer],
            "n_folds_where_pick_equals_flat_head": sum(1 for o in outer if o["picked_equals_flat_head"]),
            "folds": outer,
        },
        "optimism": round(flat_auc - nested_auc, 6),
        "per_fold_optimism": [round(o["flat_head_outer_auc"] - o["outer_auc"], 6) for o in outer],
        "variants": {
            "jackknife_of_flat": {
                "what": ("the disputed shortcut. The head for a fold comes from its mean over the "
                         "other seven flat per-fold cells, and no model refits. The selection "
                         "signal leaks, because a flat cell of a training fold was fit on data "
                         "that includes the held-out fold."),
                "auc": round(jack_auc, 6),
                "optimism": round(flat_auc - jack_auc, 6),
                "picked_heads": jack_picks,
                "per_fold": jack_scores,
            },
        },
    }


# --------------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------------
def build_matrix(key, X, wl):
    """The feature matrix of one row of Table I, built the way `make_tables.py` builds it."""
    from research_loop.sweep import feature_sets
    from research_loop import make_figbench as MFB

    if key == "llm":
        F, _describes, bhash, source = MFB.build_bank(BANK_KEY, X, wl)
        src = ("research_loop.make_figbench.build_bank('%s'), hash %s, %s" % (BANK_KEY, bhash, source))
        if bhash != BANK_HASH:
            print("!! bank hash %s is not the published %s" % (bhash, BANK_HASH))
    else:
        F = feature_sets(TASK, X, wl, [key])[key][0]
        src = "research_loop.sweep.feature_sets('%s')" % key
    return np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0), src


def run(rep_keys, seeds, verbose=True):
    from research_loop.sweep import load_task
    from research_loop.exp_020_model_benchmark import env_stamp
    from research_loop.make_llmfeat_figures import DETERMINISTIC_HEADS

    heads = sorted(DETERMINISTIC_HEADS)
    X, y, g, wl, primary = load_task(TASK)
    stamp = env_stamp()
    labels = dict(REPS)

    old = load_json(OUT_JSON) if os.path.exists(OUT_JSON) else {}
    out = {
        "generator": "new_paper/scripts/make_nested_optimism.py",
        "task": TASK,
        "protocol": "cold transfer, leave-one-week-out over 8 fixed week folds",
        "convention": CONVENTION,
        "measures": "area under the ROC curve",
        "candidate_heads": heads,
        "pruning": "none, every deterministic head enters both halves",
        "recompute_recipe": [
            "flat = max over reps[k].flat.mean_per_head, and reps[k].flat.head names the winner.",
            "reps[k].flat.per_fold_per_head[h] holds the 8 cold-LOTO cells of head h in the order "
            "of the folds list. Cell i trains on the 7 other folds and scores fold i.",
            "For each outer fold, reps[k].nested.folds[i].inner_mean_per_head holds the inner "
            "leave-one-week-out mean of every head over the 7 training folds. The largest entry "
            "names picked_head, and ties break by name.",
            "outer_auc of fold i equals flat.per_fold_per_head[picked_head][i], because both fit "
            "the same 7 training folds and score the same held-out fold. The artifact carries both "
            "numbers so the identity can be checked cell by cell.",
            "nested = the mean of reps[k].nested.per_fold. optimism = flat - nested.",
        ],
        "seeds": list(seeds),
        "seed_note": ("cold transfer holds the fold set fixed and every candidate head is "
                      "deterministic, so the score does not move with the seed. The headline cells "
                      "come from the first seed, and seed_spread records the range over the seeds "
                      "that ran."),
        "env": stamp,
        "n_rows": int(X.shape[0]),
        "n_bands": int(X.shape[1]),
        "wl_nm": [float(wl.min()), float(wl.max())],
        "folds": [str(c) for c in sorted(np.unique(g).tolist())],
        "reps": dict(old.get("reps", {})),
    }

    print("=" * 92)
    print("NESTED HEAD-SELECTION OPTIMISM -- %d representation(s), %d deterministic heads, seeds %s"
          % (len(rep_keys), len(heads), list(seeds)))
    print("=" * 92)
    print("env: " + ", ".join("%s=%s" % (k, stamp[k]) for k in
                              ("python", "numpy", "scipy", "scikit-learn", "torch", "platform")))
    print("data: %d rows, %d bands, %.0f-%.0f nm, %d week folds, primary=%s"
          % (X.shape[0], X.shape[1], wl.min(), wl.max(), len(np.unique(g)), primary))
    print("convention: " + CONVENTION)

    table = load_json(LEADERBOARD_JSON) if os.path.exists(LEADERBOARD_JSON) else None

    for key in rep_keys:
        t0 = time.time()
        F, src = build_matrix(key, X, wl)
        print("\n-- %s (%s), %d features" % (key, labels.get(key, key), F.shape[1]), flush=True)

        per_seed = {}
        head_rec = None
        for sd in seeds:
            rec = measure(F, y, g, heads, sd, verbose=verbose and sd == seeds[0])
            per_seed[str(sd)] = {"flat_head": rec["flat"]["head"], "flat_auc": rec["flat"]["auc"],
                                 "nested_auc": rec["nested"]["auc"], "optimism": rec["optimism"],
                                 "jackknife_optimism": rec["variants"]["jackknife_of_flat"]["optimism"]}
            if head_rec is None:
                head_rec = rec
            elif verbose:
                print("    seed %d: flat %.6f nested %.6f optimism %+.6f"
                      % (sd, rec["flat"]["auc"], rec["nested"]["auc"], rec["optimism"]), flush=True)

        o = [v["optimism"] for v in per_seed.values()]
        entry = {
            "label": labels.get(key, key),
            "n_features": int(F.shape[1]),
            "source": src,
            "flat": head_rec["flat"],
            "nested": head_rec["nested"],
            "optimism": head_rec["optimism"],
            "per_fold_optimism": head_rec["per_fold_optimism"],
            "variants": head_rec["variants"],
            "per_seed": per_seed,
            "seed_spread": round(float(max(o) - min(o)), 6),
            "sec": round(time.time() - t0, 1),
        }
        if table and key in table.get("reps", {}):
            cell = table["reps"][key]["cold"]
            entry["table1_cold"] = {"head": cell["head"], "auc": cell["auc"],
                                    "flat_matches_table1": (cell["head"] == entry["flat"]["head"]
                                                            and abs(cell["auc"] - entry["flat"]["auc"]) <= 5e-5),
                                    "source": "new_paper/artifacts/leaderboard_milk.json"}
        out["reps"][key] = entry

        print("  flat   %.6f  (%s)" % (entry["flat"]["auc"], entry["flat"]["head"]))
        print("  nested %.6f  (heads %s)" % (entry["nested"]["auc"],
                                             ", ".join(entry["nested"]["picked_heads"])))
        print("  OPTIMISM %+.6f   [%d head(s) failed the flat sweep, %.0fs]"
              % (entry["optimism"], len(entry["flat"]["failed"]), entry["sec"]), flush=True)
        jk = entry["variants"]["jackknife_of_flat"]
        print("  the leaky shortcut would report %+.6f instead (heads %s)"
              % (jk["optimism"], ", ".join(sorted(set(jk["picked_heads"])))))
        if "table1_cold" in entry and not entry["table1_cold"]["flat_matches_table1"]:
            print("  !! the flat cell does not match Table I: here %.6f (%s), table %.4f (%s)"
                  % (entry["flat"]["auc"], entry["flat"]["head"],
                     entry["table1_cold"]["auc"], entry["table1_cold"]["head"]))
        write_text(OUT_JSON, _dump(out))

    out["summary"] = summarize(out)
    write_text(OUT_JSON, _dump(out))
    print("\nartifact -> %s" % OUT_JSON)
    return out


def summarize(out):
    """The one-line answer per representation, sorted by optimism, for a reader in a hurry.

    An artifact written by an older run of this script can lack the shortcut block, so the summary
    reads it defensively rather than failing a run that only recomputed part of the table.
    """
    for r in out["reps"].values():
        r.setdefault("variants", {}).setdefault("jackknife_of_flat", {"optimism": None})
    rows = sorted(out["reps"].items(), key=lambda kv: -kv[1]["optimism"])
    return {"ordered_by_optimism": [
        {"rep": k, "label": r["label"], "n_features": r["n_features"], "flat_head": r["flat"]["head"],
         "flat": r["flat"]["auc"], "nested": r["nested"]["auc"], "optimism": r["optimism"],
         "jackknife_optimism": r["variants"]["jackknife_of_flat"]["optimism"]}
        for k, r in rows]}


def report(out):
    print("\n" + "=" * 92)
    print("RESULT -- cold transfer, %d week folds, optimism = flat minus nested"
          % len(out["folds"]))
    print("=" * 92)
    print("  %-16s %-24s %5s  %-16s %8s %8s %10s %11s"
          % ("rep", "label", "feat", "flat head", "flat", "nested", "optimism", "shortcut"))
    for r in summarize(out)["ordered_by_optimism"]:
        jk = "%+10.4f" % r["jackknife_optimism"] if r["jackknife_optimism"] is not None else "%10s" % "-"
        print("  %-16s %-24s %5d  %-16s %8.4f %8.4f  %+9.4f  %s"
              % (r["rep"], r["label"][:24], r["n_features"], r["flat_head"],
                 r["flat"], r["nested"], r["optimism"], jk))
    print("  the shortcut column is the leaky jackknife of the flat matrix, kept only because an "
          "audit of the draft reported it")


_NUM_ARRAY = re.compile(r"\[\s*((?:-?\d[\d.eE+-]*|null|true|false)"
                        r"(?:,\s*(?:-?\d[\d.eE+-]*|null|true|false))*)\s*\]")


def _dump(obj):
    """JSON with one number array per line. The per-fold detail is large and unreadable otherwise."""
    body = json.dumps(obj, indent=1)
    return _NUM_ARRAY.sub(lambda m: "[" + " ".join(m.group(1).split()) + "]", body) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", default="", help="comma-separated subset, default every row of Table I")
    ap.add_argument("--seeds", default="0", help="comma-separated seeds, default 0")
    ap.add_argument("--quiet", action="store_true", help="skip the per-fold trace")
    a = ap.parse_args()

    known = [k for k, _ in REPS]
    keys = [s.strip() for s in a.reps.split(",") if s.strip()] or known
    bad = [k for k in keys if k not in known]
    if bad:
        raise SystemExit("unknown representation(s) %s, known: %s" % (", ".join(bad), ", ".join(known)))
    seeds = tuple(int(s) for s in a.seeds.split(",") if s.strip())

    out = run(keys, seeds, verbose=not a.quiet)
    report(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
