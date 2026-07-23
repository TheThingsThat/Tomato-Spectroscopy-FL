"""Data-robustness stress test — do LLM / LLM-assisted methods degrade more gracefully than classical
ML under few-data, missing bands, spectral noise, and label noise? (plan did-we-ever-try-...)

Base: tomato RANDOM partition (no concept shift). Fixed per-client stratified split -> a FIXED CLEAN
test set; degradation touches TRAIN rows only; every method scores on the same clean test. FIVE axes
(few-data, missing, noise, label, band_drop), each swept vs a clean level-0 baseline. Metric: clean-test accuracy (+F1, +AUC) -> degradation curves
and RETENTION = acc(level)/acc(clean).

Methods (all recompute their representation from the SAME degraded raw spectrum):
  fedavg_logistic  nn_fedprox  rulefit_linear  rulefit_sdaap(LLM-proposed composites)   [0-API]
  rb_showwork      [LLM: propose on degraded train via run_insight_refinement, score on clean test]

    python scripts/run_robustness.py --mock                                  # 0-API smoke
    python scripts/run_robustness.py --methods fedavg_logistic nn_fedprox rulefit_linear rulefit_sdaap
    python scripts/run_robustness.py --methods rb_showwork --seeds 0 1 2 --resume   # live LLM arm
Output: 00_eda/robustness_curves.json  (resumable; atomic write per cell)
"""
import argparse
import json
import os
import sys
import time
from argparse import Namespace

import numpy as np
from sklearn.metrics import roc_auc_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_milk import fit_logistic, fit_nn                            # noqa: E402
from run_rulefit import make_predictor                              # noqa: E402
from run_showwork_eval import METHODS, _sss, atomic_write, propose  # noqa: E402

from tomato_fl import bspline_features, degrade as DG, features      # noqa: E402
from tomato_fl.domain import RandomPartitionDomain, SDAAPDomain      # noqa: E402
from tomato_fl.evaluation import confusion_metrics                  # noqa: E402
from tomato_fl.rules import RuleSet                                 # noqa: E402

CLASSICAL = ["fedavg_logistic", "nn_fedprox", "rulefit_linear", "rulefit_sdaap"]
ALL_METHODS = CLASSICAL + ["rb_showwork"]
AXES = {                                            # index 0 = clean baseline in every axis
    "few_data":  [1.0, 0.5, 0.25, 0.125],          # fraction of train kept
    "missing":   [0.0, 0.2, 0.4, 0.6],             # fraction of band-cells masked MCAR (+mean-impute)
    "noise":     [0.0, 0.05, 0.1, 0.2],            # Gaussian sigma x per-band train std
    "label":     [0.0, 0.1, 0.2, 0.3],             # fraction of train labels flipped
    "band_drop": [0.0, 0.2, 0.4, 0.6],             # fraction of band axis blanked as ONE contiguous region
}
AXIS_ID = {a: i for i, a in enumerate(AXES)}
RF_ARGS = Namespace(C=1.0, threshold_grid=4, mock=False)


def _score(pred, proba, yt):
    conf = confusion_metrics(np.asarray(pred), np.asarray(yt))
    tp, fp, fn = conf["tp"], conf["fp"], conf["fn"]
    f1 = round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0
    auc = None
    if proba is not None and len(set(np.asarray(yt).tolist())) > 1:
        try:
            auc = round(float(roc_auc_score(yt, proba)), 4)
        except Exception:
            auc = None
    return {"acc": conf["accuracy"], "f1": f1, "auc": auc}


# --------------------------------------------------------------------------- per-seed clean context
def build_ctx(seed, K, sdom):
    dom = RandomPartitionDomain(n_clients=K, seed=seed)
    X, y, groups, meta = dom.load()
    wl = meta["wavelengths"]
    F30, names = features.compute_feature_matrix(X, wl)
    core = list(features.CORE_FEATURES); core_idx = [names.index(n) for n in core]
    Fc = F30[:, core_idx]
    Cbs, _ = bspline_features.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    Fs, snames = sdom.compute_features(X, {"wavelengths": wl})
    ssub = sdom.feature_subset(); ssidx = [snames.index(n) for n in ssub]
    Fsc = Fs[:, ssidx]
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    tr, te = {}, {}
    for c in clients:
        tr[c], te[c] = _sss(cidx[c], y, 0.3, seed)
    train_pool = np.concatenate([tr[c] for c in clients])
    test_idx = np.concatenate([te[c] for c in clients])
    assert len(np.intersect1d(train_pool, test_idx)) == 0, "train/test leak"
    return dict(X=X, y=y, wl=wl, groups=groups, core=core, core_idx=core_idx, ssub=ssub, ssidx=ssidx,
                Cbs=Cbs, Fc=Fc, Fsc=Fsc, cidx=cidx, clients=clients, tr=tr, train_pool=train_pool,
                test_idx=test_idx, yte=y[test_idx])


# --------------------------------------------------------------------------- degraded representation for a cell
def degrade_cell(axis, li, level, ctx, sdom, seed):
    """Return (reps, y_fit, tr_by_client, X_rep) for one (axis, level). Only TRAIN rows are degraded."""
    X, y, wl, tp = ctx["X"], ctx["y"], ctx["wl"], ctx["train_pool"]
    rng = np.random.default_rng(seed * 100000 + AXIS_ID[axis] * 1000 + li)
    reps = {"Cbs": ctx["Cbs"], "Fc": ctx["Fc"], "Fsc": ctx["Fsc"]}
    y_fit, tr, X_rep = y, ctx["tr"], X
    if axis == "few_data":
        tr = {c: DG.subsample_balanced(ctx["tr"][c], y, level, rng) for c in ctx["clients"]}
    elif axis == "label":
        y_fit = DG.flip_labels(y, tp, level, rng)
    elif axis in ("missing", "noise", "band_drop"):
        if axis == "missing":
            X_rep = DG.mask_and_impute_bands(X, tp, level, rng)
        elif axis == "noise":
            X_rep = DG.add_spectral_noise(X, tp, level, rng)
        else:
            X_rep = DG.mask_contiguous_bands(X, tp, level, rng)
        Cbs, _ = bspline_features.compute_bspline_matrix(X_rep, wl, n_basis=10, spectrum_norm="mean")
        F30, names = features.compute_feature_matrix(X_rep, wl)
        Fs, snames = sdom.compute_features(X_rep, {"wavelengths": wl})
        reps = {"Cbs": Cbs, "Fc": F30[:, ctx["core_idx"]], "Fsc": Fs[:, ctx["ssidx"]]}
    return reps, y_fit, tr, X_rep


# --------------------------------------------------------------------------- one (method, cell)
def run_method(method, reps, y_fit, tr, ctx, X_rep, sdom, seed, rb_mock, rb_args):
    ti, yt, clients = ctx["test_idx"], ctx["yte"], ctx["clients"]
    if method == "fedavg_logistic":
        pf = fit_logistic(reps["Cbs"], y_fit, tr, clients)
        if pf is None:
            return None
        P = pf(reps["Cbs"][ti]); return _score(P.argmax(1), P[:, 1], yt)
    if method == "nn_fedprox":
        pf = fit_nn(reps["Cbs"], y_fit, tr, clients, seed)
        P = pf(reps["Cbs"][ti]); return _score(P.argmax(1), P[:, 1], yt)
    if method in ("rulefit_linear", "rulefit_sdaap"):
        if method == "rulefit_linear":
            feat = {"Fc": reps["Fc"], "subset": ctx["core"], "Cbs": reps["Cbs"]}
            dm = None
        else:
            feat = {"Fc": reps["Fsc"], "subset": ctx["ssub"], "Cbs": reps["Cbs"]}
            dm = sdom
        head = make_predictor("rulefit_linear", feat, dm, RF_ARGS, seed, y_fit, tr, clients)
        if head is None:
            return None
        P = head.proba(ti); return _score(P.argmax(1), P[:, 1], yt)
    if method == "rb_showwork":
        ddom = DG.DegradedDomain(X_rep, y_fit, ctx["groups"], ctx["wl"])
        rb_args.mock = rb_mock
        pv = propose(ddom, reps["Fc"], ctx["core"], y_fit, tr, clients, METHODS["rb_showwork"], seed, rb_args)
        rs = RuleSet(pv["all"], pv["default"])
        pred = rs.predict(reps["Fc"][ti], ctx["core"])       # score on CLEAN test rows (test never degraded)
        return _score(pred, None, yt)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    ap.add_argument("--axes", nargs="+", default=list(AXES), choices=list(AXES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--rb-seeds", type=int, default=3, help="rb_showwork uses the first N seeds (LLM cost)")
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--rag", default=os.path.join(os.path.dirname(_HERE), "00_eda", "sdaap_rag.json"))
    ap.add_argument("--mock", action="store_true", help="rb_showwork 0-API smoke (classical unaffected)")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "robustness_curves.json")

    if "rb_showwork" in a.methods and not a.mock and not a.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key; use --mock or drop rb_showwork.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model="gpt-oss-120b",
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    sdom = SDAAPDomain(a.rag)                                  # LLM-proposed composites (built offline)
    rb_args = Namespace(client_model="llama-3.1-8b-instruct", aggregator_model="gpt-oss-120b", mock=a.mock,
                        concurrency=8, eval_examples=16, rounds=4, sdaap=False, capture_prompts=0,
                        feat_src="named", hide_values=False, attach_ranges=True)

    state = {"config": vars(a), "axes": AXES, "cells": {}}
    if a.resume and os.path.exists(out):
        state = json.load(open(out)); print(f"[resume] {len(state['cells'])} cells", flush=True)
    cells = state["cells"]

    t0 = time.time()
    for seed in a.seeds:
        ctx = build_ctx(seed, a.n_clients, sdom)
        print(f"[seed {seed}] clients={ctx['clients']} n_train={len(ctx['train_pool'])} "
              f"n_test={len(ctx['test_idx'])}", flush=True)
        for method in a.methods:
            if method == "rb_showwork" and seed >= a.rb_seeds:
                continue
            # clean baseline (shared across axes) — compute once per (method, seed)
            for cellkey, axis, li, level in ([(f"{method}|clean|s{seed}", "few_data", 0, 1.0)]
                                             + [(f"{method}|{ax}|L{li}|s{seed}", ax, li, lv)
                                                for ax in a.axes for li, lv in enumerate(AXES[ax]) if li > 0]):
                if cellkey in cells:
                    continue
                try:
                    reps, y_fit, tr, X_rep = degrade_cell(axis, li, level, ctx, sdom, seed)
                    r = run_method(method, reps, y_fit, tr, ctx, X_rep, sdom, seed, a.mock, rb_args)
                except Exception as e:
                    print(f"[{cellkey}] ERROR {type(e).__name__}: {e}", flush=True)
                    continue
                if r is None:
                    continue
                cells[cellkey] = r
                atomic_write(out, state)
                tag = "clean" if cellkey.endswith(f"clean|s{seed}") else f"{axis}/L{li}({level})"
                print(f"  [{method:<16} {tag:<18}] acc={r['acc']} f1={r['f1']} auc={r['auc']}", flush=True)

    # ---- degradation-curve + retention summary ----
    def cell(m, ax, li, s):
        return cells.get(f"{m}|clean|s{s}") if li == 0 else cells.get(f"{m}|{ax}|L{li}|s{s}")

    print(f"\n===== ROBUSTNESS: clean-test accuracy vs degradation (mean over seeds) =====")
    for ax in a.axes:
        print(f"\n#### axis = {ax}   levels = {AXES[ax]}")
        print(f"{'method':<17}" + "".join(f"L{i:<8}" for i in range(len(AXES[ax]))) + "retention(min/clean)")
        for m in a.methods:
            ns = a.rb_seeds if m == "rb_showwork" else len(a.seeds)
            row, accs = f"{m:<17}", []
            for li in range(len(AXES[ax])):
                vs = [cell(m, ax, li, s)["acc"] for s in a.seeds[:ns] if cell(m, ax, li, s)]
                mean = round(float(np.mean(vs)), 3) if vs else None
                accs.append(mean); row += f"{str(mean):<9}"
            ret = round(accs[-1] / accs[0], 3) if (accs[0] and accs[-1]) else None
            print(row + f"{ret}")
    print(f"\nwrote {out}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
