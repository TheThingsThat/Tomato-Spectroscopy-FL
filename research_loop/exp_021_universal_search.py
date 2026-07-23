"""exp_021 — search for a SINGULAR model/recipe that works well on BOTH milk (AUC) and tomato (acc).

Never averages across tasks: a config "works on both" iff it clears each task's own bar. We report each
task's cold + in-fed, and a universal metric = the MIN gap-vs-classical across tasks (maximize it). A config
is a model factory + a representation; kinds = cnn / mlp / sklearn(+rep). 5 seeds each, incremental save,
every config logged. Classical bars: milk cold AUC 0.769, tomato cold acc 0.889 (in-fed: milk auc ~0.75,
tomato acc 0.929).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_021_universal_search.py [round]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from research_loop.sweep import load_task, feature_sets
from research_loop.models import make_all_models, TorchCNN1D, TorchMLP
from research_loop.exp_020_model_benchmark import fit_score, dual_groups

HERE = os.path.dirname(__file__)
BARS = {"milk": {"cold": 0.769, "infed": 0.750, "metric": "auc"},
        "tomato": {"cold": 0.889, "infed": 0.929, "metric": "acc"}}
_CACHE = {}


def get_task(task):
    if task not in _CACHE:
        X, y, g, wl, primary = load_task(task)
        _CACHE[task] = (np.asarray(X, float), np.asarray(y).astype(int), np.asarray(g), np.asarray(wl, float), primary)
    return _CACHE[task]


def build(spec, seed):
    hp = dict(spec.get("hp", {}))
    if spec["kind"] == "cnn":
        return TorchCNN1D(seed=seed, **hp)
    if spec["kind"] == "mlp":
        return TorchMLP(seed=seed, **hp)
    if spec["kind"] == "plsda":
        from sklearn.cross_decomposition import PLSRegression
        return PLSRegression(n_components=hp.get("n_comp", 8))
    if spec["kind"] == "logl1":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(
            penalty="l1", solver="liblinear", C=hp.get("C", 0.5), max_iter=5000, class_weight=hp.get("cw")))
    if spec["kind"] == "elastic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=hp.get("l1_ratio", 0.5), C=hp.get("C", 0.5),
            max_iter=5000))
    if spec["kind"] == "slda":                     # shrinkage LDA (robust for transfer)
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    if spec["kind"] == "sklearn":
        return make_all_models(seed)[spec["model"]]
    raise ValueError(spec["kind"])


def _apply_prep(X, prep, wl):
    """Row-independent (leakage-free) spectral preprocessing applied before featurization."""
    if not prep or prep == "none":
        return X
    if prep == "snv":
        return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    if prep == "deriv":
        from scipy.signal import savgol_filter
        w = min(15, X.shape[1] - (1 - X.shape[1] % 2)); w += (w % 2 == 0)
        return savgol_filter(X, window_length=max(5, w), polyorder=3, deriv=1, axis=1)
    if prep == "snvderiv":
        from scipy.signal import savgol_filter
        Xs = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
        w = min(15, X.shape[1] - (1 - X.shape[1] % 2)); w += (w % 2 == 0)
        return savgol_filter(Xs, window_length=max(5, w), polyorder=3, deriv=1, axis=1)
    raise ValueError("unknown prep %r" % prep)


def feats(task, rep):
    X, y, g, wl, primary = get_task(task)
    prep = None
    if ":" in rep:
        prep, rep = rep.split(":", 1)
        X = _apply_prep(X, prep, wl)
    F = feature_sets(task, X, wl, [rep])[rep][0]
    return np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0), y, g


def eval_on_task(spec, task, nseeds=5):
    F, y, g = feats(task, spec["rep"])
    metric = BARS[task]["metric"]
    cold_p, inf_p = [], []
    for seed in range(nseeds):
        # cold-LOTO
        accs, aucs = [], []
        for h in dual_groups(y, g):
            tr, te = g != h, g == h
            pred, s = fit_score(build(spec, seed), spec.get("model", spec["kind"]), F[tr], y[tr], F[te])
            accs.append(accuracy_score(y[te], pred))
            aucs.append(roc_auc_score(y[te], s) if len(np.unique(y[te])) == 2 else np.nan)
        cold_p.append(np.nanmean(aucs) if metric == "auc" else np.mean(accs))
        # in-fed
        rng = np.random.default_rng(seed); te = np.zeros(len(y), bool)
        for c in np.unique(g):
            for cls in (0, 1):
                idx = np.where((g == c) & (y == cls))[0]
                if len(idx):
                    te[rng.choice(idx, max(1, int(round(0.3 * len(idx)))), replace=False)] = True
        tr = ~te
        pred, s = fit_score(build(spec, seed), spec.get("model", spec["kind"]), F[tr], y[tr], F[te])
        inf_p.append(roc_auc_score(y[te], s) if metric == "auc" and len(np.unique(y[te])) == 2
                     else accuracy_score(y[te], pred))
    return {"cold": round(float(np.mean(cold_p)), 4), "cold_std": round(float(np.std(cold_p)), 4),
            "infed": round(float(np.mean(inf_p)), 4), "infed_std": round(float(np.std(inf_p)), 4),
            "metric": metric}


def evaluate(spec, nseeds=5):
    t0 = time.time()
    milk = eval_on_task(spec, "milk", nseeds)
    tom = eval_on_task(spec, "tomato", nseeds)
    milk_gap = milk["cold"] - BARS["milk"]["cold"]
    tom_gap = tom["cold"] - BARS["tomato"]["cold"]
    return {"spec": spec, "milk": milk, "tomato": tom,
            "milk_cold_gap": round(milk_gap, 4), "tomato_cold_gap": round(tom_gap, 4),
            "universal_cold_min_gap": round(min(milk_gap, tom_gap), 4),
            "beats_both_cold": bool(milk_gap > 0 and tom_gap > 0), "sec": round(time.time() - t0, 1)}


def run_specs(specs, tag, nseeds=5):
    od = os.path.join(HERE, "experiments", "exp_021_universal_search")
    os.makedirs(od, exist_ok=True)
    out = os.path.join(od, "search_%s.json" % tag)
    res = json.load(open(out)) if os.path.exists(out) else {"exp": "exp_021_universal_search", "tag": tag,
                                                            "bars": BARS, "results": []}
    done = {r["spec"]["name"] for r in res["results"]}
    print("=== exp_021 universal search [%s] — milk AUC & tomato acc, %d seeds ===" % (tag, nseeds))
    print("bars: milk cold AUC 0.769 | tomato cold acc 0.889")
    for spec in specs:
        if spec["name"] in done:
            continue
        r = evaluate(spec, nseeds)
        res["results"].append(r)
        res["results"].sort(key=lambda z: -z["universal_cold_min_gap"])
        with open(out, "w") as f:
            json.dump(res, f, indent=2, default=str)
        print("  %-22s milk cold=%.3f(%+.3f) infed=%.3f | tomato cold=%.3f(%+.3f) infed=%.3f | min-gap=%+.3f %s [%.0fs]" % (
            spec["name"], r["milk"]["cold"], r["milk_cold_gap"], r["milk"]["infed"],
            r["tomato"]["cold"], r["tomato_cold_gap"], r["tomato"]["infed"],
            r["universal_cold_min_gap"], "BEATS BOTH" if r["beats_both_cold"] else "", r["sec"]))
    print("JSON ->", out)
    return res


# ------------------------------------------------------------------ round 1: baseline universal candidates
def round1():
    specs = [
        {"name": "cnn_raw_small", "kind": "cnn", "rep": "raw",
         "hp": {"channels": (16, 32), "kernel": 7, "dropout": 0.3, "lr": 1e-3}},
        {"name": "cnn_raw_deep", "kind": "cnn", "rep": "raw",
         "hp": {"channels": (16, 32, 64), "kernel": 9, "dropout": 0.4, "lr": 1e-3, "epochs": 400}},
        {"name": "cnn_raw_wide", "kind": "cnn", "rep": "raw",
         "hp": {"channels": (32, 64), "kernel": 15, "dropout": 0.5, "lr": 5e-4, "epochs": 400}},
        {"name": "mlp_raw", "kind": "mlp", "rep": "raw", "hp": {"hidden": (256, 128), "dropout": 0.4}},
        {"name": "mlp_bspline", "kind": "mlp", "rep": "bspline", "hp": {"hidden": (64, 32), "dropout": 0.3}},
        {"name": "mlp_smooth", "kind": "mlp", "rep": "smooth", "hp": {"hidden": (128, 64), "dropout": 0.4}},
        {"name": "svm_bspline", "kind": "sklearn", "model": "svm_linear", "rep": "bspline"},
        {"name": "svm_dslbank", "kind": "sklearn", "model": "svm_linear", "rep": "dsl_bank"},
        {"name": "logl1_bspline+dsl", "kind": "sklearn", "model": "logistic_l1", "rep": "bspline+dsl_bank"},
        {"name": "svm_smooth", "kind": "sklearn", "model": "svm_linear", "rep": "smooth"},
    ]
    return run_specs(specs, "round1")


# ------------------------------------------------------------------ round 2: latent-linear × reps (universal core)
def round2():
    reps = ["bspline", "raw", "smooth", "dsl_bank", "bspline+smooth", "bspline+dsl_bank",
            "smooth+dsl_bank", "bspline+smooth+dsl_bank"]
    specs = []
    for rep in reps:
        for k in (4, 8, 12, 16):
            specs.append({"name": "plsda%d_%s" % (k, rep), "kind": "plsda", "model": "plsda",
                          "rep": rep, "hp": {"n_comp": k}})
        for m in ("lda", "ridge", "logistic_l2"):
            specs.append({"name": "%s_%s" % (m, rep), "kind": "sklearn", "model": m, "rep": rep})
    return run_specs(specs, "round2")


# ------------------------------------------------------------------ round 3: deep models + augmentation (make CNN/MLP universal?)
def round3(nseeds=3):
    # deep models are cheap-ified (epochs 150, patience 12, batch 128) and run at 3 seeds — they already
    # fail tomato cold in the benchmark; this is a bounded due-diligence test of whether augmentation rescues.
    fast = {"epochs": 150, "patience": 12, "batch": 128}
    specs = []
    for aug in (0.0, 0.05, 0.1):
        specs.append({"name": "cnn_raw_aug%.2f" % aug, "kind": "cnn", "rep": "raw",
                      "hp": {"channels": (16, 32), "kernel": 9, "dropout": 0.4, "augment": aug, **fast}})
        specs.append({"name": "mlp_bspline_aug%.2f" % aug, "kind": "mlp", "rep": "bspline",
                      "hp": {"hidden": (64, 32), "dropout": 0.4, "augment": aug, **fast}})
    return run_specs(specs, "round3", nseeds=nseeds)


# ------------------------------------------------------------------ round 4: SPARSE-on-rich-union (adaptive) + fine PLS-DA
def round4():
    specs = []
    rich = ["bspline+smooth+dsl_bank", "bspline+dsl_bank", "bspline+smooth", "smooth+dsl_bank"]
    # L1 selects task-relevant features per dataset from the rich union
    for rep in rich:
        for C in (0.1, 0.3, 0.5, 1.0, 2.0):
            specs.append({"name": "logl1C%.1f_%s" % (C, rep), "kind": "logl1", "rep": rep, "hp": {"C": C}})
        for C in (0.3, 1.0):
            specs.append({"name": "logl1bal_C%.1f_%s" % (C, rep), "kind": "logl1", "rep": rep,
                          "hp": {"C": C, "cw": "balanced"}})
    for l1r in (0.3, 0.7):
        specs.append({"name": "elastic_l1r%.1f_rich" % l1r, "kind": "elastic",
                      "rep": "bspline+smooth+dsl_bank", "hp": {"l1_ratio": l1r, "C": 0.5}})
    # fine PLS-DA around the round2 winner
    for k in (14, 16, 18, 20, 24):
        specs.append({"name": "plsda%d_bspline+smooth" % k, "kind": "plsda", "model": "plsda",
                      "rep": "bspline+smooth", "hp": {"n_comp": k}})
    return run_specs(specs, "round4")


# ------------------------------------------------------------------ round 5: preprocessing × latent-linear
def round5():
    specs = []
    for prep in ("snv", "deriv", "snvderiv"):
        for rep in ("bspline+smooth", "bspline", "raw"):
            full = "%s:%s" % (prep, rep)
            specs.append({"name": "plsda16_%s" % full, "kind": "plsda", "model": "plsda", "rep": full,
                          "hp": {"n_comp": 16}})
            specs.append({"name": "lda_%s" % full, "kind": "sklearn", "model": "lda", "rep": full})
            specs.append({"name": "logl1C0.5_%s" % full, "kind": "logl1", "rep": full, "hp": {"C": 0.5}})
    return run_specs(specs, "round5")


# ------------------------------------------------------------------ round 6: Gaussian-smooth rep (exp_009) in the union
def round6():
    specs = []
    # Gaussian-smooth reps, both raw and SNV-preprocessed (SNV was the round-5 winner)
    for rep in ("bspline+gsmooth", "gsmooth", "snv:bspline+gsmooth", "snv:gsmooth",
                "snv:bspline+gsmooth+smooth"):
        for k in (12, 16, 20):
            specs.append({"name": "plsda%d_%s" % (k, rep), "kind": "plsda", "model": "plsda", "rep": rep,
                          "hp": {"n_comp": k}})
        specs.append({"name": "lda_%s" % rep, "kind": "sklearn", "model": "lda", "rep": rep})
    return run_specs(specs, "round6")


# ------------------------------------------------------------------ round 7: converge — fine n_comp on SNV winners
def round7():
    specs = []
    for rep in ("snv:bspline+smooth", "snv:bspline", "snv:bspline+gsmooth", "snv:bspline+smooth+gsmooth"):
        for k in (8, 10, 12, 14, 16, 18, 20, 24, 28):
            specs.append({"name": "plsda%d_%s" % (k, rep), "kind": "plsda", "model": "plsda", "rep": rep,
                          "hp": {"n_comp": k}})
        specs.append({"name": "lda_%s" % rep, "kind": "sklearn", "model": "lda", "rep": rep})
    return run_specs(specs, "round7")


# ------------------------------------------------------------------ round 8: shrinkage-LDA + more preprocessing
def round8():
    specs = []
    for rep in ("snv:bspline+smooth", "snv:bspline", "snv:bspline+gsmooth", "bspline+smooth"):
        specs.append({"name": "slda_%s" % rep, "kind": "slda", "rep": rep})
    for prep in ("snv", "snvderiv"):
        for rep in ("bspline", "bspline+smooth"):
            full = "%s:%s" % (prep, rep)
            specs.append({"name": "slda_%s" % full, "kind": "slda", "rep": full})
            for k in (16, 20):
                specs.append({"name": "plsda%d_%s" % (k, full), "kind": "plsda", "model": "plsda",
                              "rep": full, "hp": {"n_comp": k}})
    return run_specs(specs, "round8")


# ------------------------------------------------------------------ round 9: multiscale WAVELET rep
def round9():
    specs = []
    for rep in ("wavelet", "snv:wavelet", "bspline+wavelet", "snv:bspline+wavelet", "snv:bspline+smooth+wavelet"):
        for k in (12, 16, 20):
            specs.append({"name": "plsda%d_%s" % (k, rep), "kind": "plsda", "model": "plsda", "rep": rep,
                          "hp": {"n_comp": k}})
        specs.append({"name": "lda_%s" % rep, "kind": "sklearn", "model": "lda", "rep": rep})
    return run_specs(specs, "round9")


ROUNDS = {"round1": round1, "round2": round2, "round3": round3, "round4": round4, "round5": round5,
          "round6": round6, "round7": round7, "round8": round8, "round9": round9}

if __name__ == "__main__":
    r = sys.argv[1] if len(sys.argv) > 1 else "round1"
    ROUNDS.get(r, round1)()
