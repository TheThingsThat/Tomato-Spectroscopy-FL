"""B3 — the dimensionality-matched control. 0-API.

THE QUESTION THIS SETTLES. On milk the LLM band-math bank beats B-splines on 13/23 heads cold and
14/23 in-fed (5 seeds). But the bank has **89 features** and the B-spline rep has **10**. The
project's own paper already concedes the objection: `paper/sections/01_introduction.tex:38` says
the milk edge "is dimensionality and an evaluation artifact rather than representation." Until
that is tested, Claim B rests on an advantage a reviewer can attribute to feature count alone.

So: give every representation the SAME budget k and re-run. If the LLM bank still leads at matched
k, the advantage is representational. If it converges to the others, it was dimensionality -- which
is a publishable answer too, and the honest one.

Two controls matter equally:

* `pairwise_brute` at the same k -- the R41/R43 `Br_brute` enumerator that BEAT the LLM's
  composites on 3/4 trays. It has never been entered into this comparison, and its absence is the
  most likely reviewer objection to Claim B.
* `known` at the same k -- the hand-built expert index bank. "LLM vs human, same budget."

LEAKAGE. Selection is the dangerous part. Ranking features by AUC over ALL rows and then splitting
would let the held-out fold choose the features -- a leak that inflates every cold number. Here the
top-k is re-selected **inside every fold, on training rows only** (`_rank_train_only`), and the
standardizer is fitted on training rows only as well (it is inside the pipeline, so `.fit` on the
training slice is the only thing that ever sees test rows' statistics). This mirrors R41/R43.

Run:  PYTHONPATH=. .venv/bin/python research_loop/run_b3_matched_k.py [task ...]
Out:  00_eda/b3_matched_k_<task>.json
"""
from __future__ import annotations

import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research_loop import feature_banks as FB
from research_loop.sweep import feature_sets, load_task
from tomato_fl.discovery.program import column
from tomato_fl.discovery.stats import feature_auc
from tomato_fl.run_io import atomic_write, resolve_out

#: every rep gets the same budget; `llm_bandmath` is the LLM bank from feature_banks.
REPS = ["bspline", "raw", "snv", "sg1", "contrem", "known", "wavelet",
        "dsl_bank", "pairwise_brute", "llm_bandmath"]

#: budgets. 10 = the B-spline rep's native width; 89 = the milk LLM bank's width.
K_VALUES = [5, 10, 20, 40, 80]

HEAD = "logistic_l2"


def _head():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def build_rep(task, rep, X, wl):
    """Return (F, n_features, provenance). `llm_bandmath` comes from the pinned bank registry."""
    if rep == "llm_bandmath":
        progs, meta = FB.load_bank(FB.default_bank_name(task), X, wl)
        F = np.column_stack([column(p, X, wl) for p in progs])
        return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0), F.shape[1], meta["bank_hash"]
    F = feature_sets(task, X, wl, [rep])[rep][0]
    return np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0), F.shape[1], None


def _rank_train_only(F, y, tr, cache=None, key=None):
    """Column indices ordered by |AUC - 0.5| computed on TRAINING ROWS ONLY.

    `tr` must be a boolean mask. Ranking over ALL rows would let the held-out fold choose the
    features -- the exact leak this protocol exists to avoid.

    The ranking depends only on (rep, training mask), NOT on k and not on the head's seed, so it is
    cached: without this, `pairwise_brute` would recompute 1890 AUCs for every k and every seed.
    """
    if cache is not None and key in cache:
        return cache[key]
    a = np.array([abs(feature_auc(F[tr, j], y[tr]) - 0.5) for j in range(F.shape[1])])
    order = np.argsort(-a)
    if cache is not None:
        cache[key] = order
    return order


def _fit_eval(F, y, tr, te, k, seed, cache=None, key=None):
    sel = _rank_train_only(F, y, tr, cache, key)[:min(k, F.shape[1])]
    clf = _head()
    clf.fit(F[tr][:, sel], y[tr])
    s = clf.predict_proba(F[te][:, sel])[:, 1]
    pred = (s > 0.5).astype(int)
    acc = accuracy_score(y[te], pred)
    auc = roc_auc_score(y[te], s) if len(np.unique(y[te])) == 2 else np.nan
    return float(acc), float(auc)


def cold_loto(F, y, g, k, seed, cache=None):
    """Returns (mean_acc, mean_auc, per_fold) with per_fold carrying BOTH metrics.

    R100/N1: this used to persist per-fold ACCURACY only. Cold-LOTO folds and the head are
    deterministic, so the seed contributes no variance -- the ONLY uncertainty available is the
    spread ACROSS FOLDS, and for the AUC headline that spread was never written to the artifact.
    R93 therefore reported a +0.0107 AUC gap as decisive when the paired fold test gives p=0.415.
    Persist both, so any comparison can be tested on its real replication unit.
    """
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    accs, aucs, per = [], [], {}
    for h in dual:
        tr, te = g != h, g == h
        # cache key is the held-out client: the cold training mask is the same for every seed and k
        a, u = _fit_eval(F, y, tr, te, k, seed, cache, ("cold", str(h)))
        accs.append(a); aucs.append(u)
        per[str(h)] = {"acc": round(a, 4), "auc": (round(u, 4) if u == u else None)}
    return float(np.mean(accs)), float(np.nanmean(aucs)), per


def infed(F, y, g, k, seed, tf=0.3, cache=None):
    rng = np.random.default_rng(seed)
    te = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
    # in-fed split depends on the seed, so the ranking is cached per seed
    return _fit_eval(F, y, ~te, te, k, seed, cache, ("infed", seed))[:2]


def run(task, seeds=(0, 1, 2, 3, 4)):
    X, y, g, wl, primary = load_task(task)
    rows, t0 = [], time.time()
    print("=== B3 dimensionality-matched control: task=%s head=%s seeds=%s ===" % (
        task, HEAD, list(seeds)), flush=True)
    for rep in REPS:
        try:
            F, native, bank_hash = build_rep(task, rep, X, wl)
        except Exception as exc:
            print("  %-16s BUILD FAILED %s" % (rep, exc), flush=True)
            continue
        cache = {}                               # per-rep: ranking depends only on the train mask
        for k in K_VALUES:
            if k > native:                       # a rep cannot be padded up to a budget it lacks
                continue
            folds = [cold_loto(F, y, g, k, s, cache) for s in seeds]
            c = np.array([f[:2] for f in folds])
            i = np.array([infed(F, y, g, k, s, cache=cache) for s in seeds])
            row = {"rep": rep, "k": k, "n_features_native": int(native), "bank_hash": bank_hash,
                   "per_fold": folds[0][2],          # deterministic across seeds; see cold_loto
                   "n_folds": len(folds[0][2]),
                   "cold_acc": round(float(c[:, 0].mean()), 4),
                   "cold_acc_std": round(float(c[:, 0].std()), 4),
                   "cold_auc": round(float(np.nanmean(c[:, 1])), 4),
                   "infed_acc": round(float(i[:, 0].mean()), 4),
                   "infed_auc": round(float(np.nanmean(i[:, 1])), 4)}
            rows.append(row)
            print("  %-16s k=%-3d cold_acc=%.4f±%.4f cold_auc=%.4f  infed_auc=%.4f  (native=%d)" % (
                rep, k, row["cold_acc"], row["cold_acc_std"], row["cold_auc"],
                row["infed_auc"], native), flush=True)
    summary = {"exp": "b3_matched_k", "task": task, "primary": primary, "head": HEAD,
               "seeds": list(seeds), "k_values": K_VALUES,
               "selection": "top-k by |AUC-0.5| re-selected per fold on TRAINING ROWS ONLY",
               "elapsed_sec": round(time.time() - t0, 1), "rows": rows}
    out = resolve_out("b3_matched_k", task)
    atomic_write(out, summary)
    print("JSON ->", out, flush=True)
    return summary


if __name__ == "__main__":
    for t in ([a for a in sys.argv[1:] if a in ("tomato", "milk")] or ["tomato", "milk"]):
        run(t)
