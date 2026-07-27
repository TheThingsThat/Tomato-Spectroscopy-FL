"""exp_020 — 5-seed benchmark of the FULL model roster (17 models incl. MLP + 1D-CNN), both tasks.

Every model is evaluated under the frozen protocols (cold-LOTO + in-fed), 5 seeds, on a chosen
representation, reporting BOTH accuracy and AUC (tomato primary=acc, milk primary=AUC). Classical models
run on the standard B-spline representation (best classical rep); deep models (mlp/cnn) additionally run on
RAW spectra (their natural feature-learning input). Incremental per-model saving.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_020_model_benchmark.py <task> <rep> [models] [nseeds]
  task  = milk | tomato ; rep = bspline | raw | smooth | dsl_bank ; models = all | csv ; default nseeds=5
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.sweep import load_task, feature_sets
from research_loop.models import make_all_models
from tomato_fl.run_io import atomic_write

HERE = os.path.dirname(__file__)


def fit_score(model, name, Ftr, ytr, Fte):
    """Return (pred[int], score[float ~P(y=1)]) handling plsda / torch / classical."""
    if name == "plsda":
        nc = min(getattr(model, "n_components", 8), Ftr.shape[1], max(1, Ftr.shape[0] - 1))
        model.n_components = int(nc)
        model.fit(Ftr, ytr.astype(float))
        s = model.predict(Fte).ravel()
        return (s > 0.5).astype(int), s
    model.fit(Ftr, ytr)
    pred = model.predict(Fte).astype(int)
    if hasattr(model, "predict_proba"):
        try:
            s = model.predict_proba(Fte)[:, 1]
        except Exception:
            s = pred.astype(float)
    elif hasattr(model, "decision_function"):
        s = model.decision_function(Fte)
    else:
        s = pred.astype(float)
    return pred, np.asarray(s, float)


def dual_groups(y, g):
    return [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]


def cold_loto(F, y, g, name, seed):
    accs, aucs = [], []
    for h in dual_groups(y, g):
        tr, te = g != h, g == h
        pred, s = fit_score(make_all_models(seed)[name], name, F[tr], y[tr], F[te])
        accs.append(accuracy_score(y[te], pred))
        aucs.append(roc_auc_score(y[te], s) if len(np.unique(y[te])) == 2 else np.nan)
    return float(np.mean(accs)), float(np.nanmean(aucs))


def infed(F, y, g, name, seed, tf=0.3):
    rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
    for c in np.unique(g):
        for cls in (0, 1):
            idx = np.where((g == c) & (y == cls))[0]
            if len(idx):
                te[rng.choice(idx, max(1, int(round(tf * len(idx)))), replace=False)] = True
    tr = ~te
    pred, s = fit_score(make_all_models(seed)[name], name, F[tr], y[tr], F[te])
    acc = accuracy_score(y[te], pred)
    auc = roc_auc_score(y[te], s) if len(np.unique(y[te])) == 2 else np.nan
    return float(acc), float(auc)


def main(task="tomato", rep="bspline", which="all", nseeds=5):
    seeds = tuple(range(nseeds))
    X, y, g, wl, primary = load_task(task)
    F = feature_sets(task, X, wl, [rep])[rep][0]
    F = np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)
    names = list(make_all_models(0).keys()) if which == "all" else which.split(",")

    od = os.path.join(HERE, "experiments", "exp_020_model_benchmark")
    os.makedirs(od, exist_ok=True)
    out = os.path.join(od, "bench_%s_%s.json" % (task, rep))
    summary = json.load(open(out)) if os.path.exists(out) else {
        "exp": "exp_020_model_benchmark", "task": task, "rep": rep, "primary": primary,
        "n_features": int(F.shape[1]), "seeds": list(seeds), "rows": []}
    done = {r["model"] for r in summary["rows"]}

    print("=== exp_020 benchmark task=%s rep=%s (%d feats) primary=%s, %d seeds ===" % (
        task, rep, F.shape[1], primary, nseeds))
    for name in names:
        if name in done:
            continue
        t0 = time.time()
        # A model that cannot fit this representation must not abort the whole rep. On wide banks
        # (pairwise_brute = 1890 feats, 469 samples) QDA/LDA legitimately fail with a rank-deficient
        # covariance -- p >> n, not a bug. Previously that exception propagated and truncated the
        # run, leaving an artifact that LOOKED complete: bench_tomato_raw.json has 17 of 23 models
        # for exactly this reason, with nothing recording why the other 6 are absent.
        try:
            cold = np.array([cold_loto(F, y, g, name, s) for s in seeds])   # (seeds,2)[acc,auc]
            inf = np.array([infed(F, y, g, name, s) for s in seeds])
        except Exception as exc:
            summary["rows"].append({"model": name, "failed": True,
                                    "error": "%s: %s" % (type(exc).__name__, str(exc)[:300]),
                                    "cold_acc": None, "cold_auc": None,
                                    "infed_acc": None, "infed_auc": None,
                                    "sec": round(time.time() - t0, 1)})
            atomic_write(out, summary)
            print("  %-18s FAILED (%s) -- recorded and skipped" % (name, type(exc).__name__))
            continue
        row = {"model": name,
               "cold_acc": round(float(cold[:, 0].mean()), 4), "cold_acc_std": round(float(cold[:, 0].std()), 4),
               "cold_auc": round(float(np.nanmean(cold[:, 1])), 4), "cold_auc_std": round(float(np.nanstd(cold[:, 1])), 4),
               "infed_acc": round(float(inf[:, 0].mean()), 4), "infed_acc_std": round(float(inf[:, 0].std()), 4),
               "infed_auc": round(float(np.nanmean(inf[:, 1])), 4), "infed_auc_std": round(float(np.nanstd(inf[:, 1])), 4),
               "sec": round(time.time() - t0, 1)}
        summary["rows"].append(row)
        atomic_write(out, summary)
        pk = row["cold_auc"] if primary == "auc" else row["cold_acc"]
        print("  %-18s cold_acc=%.3f±%.3f cold_auc=%.3f infed_acc=%.3f infed_auc=%.3f  [%.0fs]  primary=%.3f" % (
            name, row["cold_acc"], row["cold_acc_std"], row["cold_auc"], row["infed_acc"], row["infed_auc"],
            row["sec"], pk))

    pk = "cold_auc" if primary == "auc" else "cold_acc"
    # failed rows sort last rather than crashing the key function
    summary["rows"].sort(key=lambda r: -(r[pk] if r.get(pk) is not None else -9e9))
    summary["n_failed"] = sum(1 for r in summary["rows"] if r.get("failed"))
    if summary["n_failed"]:
        print("  (%d/%d models could not fit this representation -- recorded with `failed: true`)"
              % (summary["n_failed"], len(summary["rows"])))
    atomic_write(out, summary)
    print("ranked by %s:" % pk, [(r["model"], r[pk]) for r in summary["rows"][:5]])
    print("JSON ->", out)
    return summary


if __name__ == "__main__":
    a = sys.argv[1:]
    task = a[0] if len(a) > 0 else "tomato"
    rep = a[1] if len(a) > 1 else "bspline"
    which = a[2] if len(a) > 2 else "all"
    ns = int(a[3]) if len(a) > 3 else 5
    main(task=task, rep=rep, which=which, nseeds=ns)
