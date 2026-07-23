"""ORACLE PROBE — invert Tray1's labels and ask whether the wall disappears.

Tray1's P(y|x) is inverted relative to the other trays. If that is a PURE concept inversion, then
flipping Tray1's labels should "un-invert" it and it should behave like an ordinary tray. This script
runs each method under two conditions -- baseline vs Tray1-labels-flipped (flipped EVERYWHERE, train
and test) -- under both protocols.

HOW TO READ THE OUTPUT (important):
  * held-out Tray1, flipped  -> ARITHMETIC, not evidence. Tray1 is not in training, so predictions are
    unchanged and acc becomes exactly 1 - acc(baseline). Reported for completeness only.
  * held-out Tray3/4/5, flipped -> THE REAL SIGNAL. Tray1 is now a de-inverted TRAINING client. If its
    inversion was poisoning the federation, these should IMPROVE.
  * in-fed, flipped -> THE OTHER REAL SIGNAL. All four trays can now be fit with one consistent
    mapping, so Tray1's in-fed accuracy should jump.

This is an ORACLE experiment: flipping requires knowing the tray is inverted, which requires labels --
exactly what is unavailable label-free (the H2 wall). It is a mechanism probe / upper bound, NOT a
deployable method.

    python scripts/run_flip_tray1.py                       # 0-API arms, 3 seeds
    python scripts/run_flip_tray1.py --methods rb_showwork_sdaap   # live LLM arm
Output: 00_eda/flip_tray1.json
"""
import argparse
import json
import os
import sys
import time
from argparse import Namespace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_milk import fit_logistic, fit_nn                        # noqa: E402
from run_rulefit import make_predictor                           # noqa: E402
from run_showwork_eval import METHODS, _sss, atomic_write, propose   # noqa: E402

from tomato_fl import bspline_features, features                 # noqa: E402
from tomato_fl.domain import SDAAPDomain, TomatoSpectraDomain     # noqa: E402
from tomato_fl.evaluation import confusion_metrics               # noqa: E402
from tomato_fl.rules import RuleSet                              # noqa: E402

CLASSICAL = ["fedavg_logistic", "nn_fedprox", "rulefit_linear", "rulefit_sdaap"]
LLM = ["rb_showwork_sdaap"]
ALL = CLASSICAL + LLM
RF_ARGS = Namespace(C=1.0, threshold_grid=4, mock=False)
INVERTED = "Tray1"


def _acc(pred, yt):
    return confusion_metrics(np.asarray(pred), np.asarray(yt))["accuracy"]


def _base(sdom, flip):
    """Load once; optionally flip the inverted tray's labels EVERYWHERE (train and test)."""
    X, y, groups, meta = TomatoSpectraDomain().load()
    wl = meta["wavelengths"]; groups = np.asarray(groups); y = np.array(y, copy=True)
    if flip:
        m = groups == INVERTED
        y[m] = 1 - y[m]                                   # the oracle intervention
    F30, names = features.compute_feature_matrix(X, wl)
    core = list(features.CORE_FEATURES); core_idx = [names.index(n) for n in core]
    Cbs, _ = bspline_features.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    Fs, snames = sdom.compute_features(X, {"wavelengths": wl})
    ssub = sdom.feature_subset(); ssidx = [snames.index(n) for n in ssub]
    dual = [t for t in sorted(set(groups.tolist())) if len(set(y[groups == t].tolist())) == 2]
    return dict(X=X, y=y, wl=wl, groups=groups, core=core, ssub=ssub, dual=dual,
                Fc=F30[:, core_idx], Cbs=Cbs, Fsc=Fs[:, ssidx])


def ctx_cold(B, held):
    """train = every other dual tray (one client each, all rows); test = the ENTIRE held tray."""
    tt = [t for t in B["dual"] if t != held]
    tr = {t: np.where(B["groups"] == t)[0] for t in tt}
    ti = np.where(B["groups"] == held)[0]
    return dict(B, clients=tt, tr=tr, train_pool=np.concatenate([tr[t] for t in tt]),
                test_idx=ti, yte=B["y"][ti])


def ctx_infed(B, seed):
    """per-tray 70/30 (test_size=0.3); all trays seen."""
    tr, te = {}, {}
    for t in B["dual"]:
        idx = np.where(B["groups"] == t)[0]
        tr[t], te[t] = _sss(idx, B["y"], 0.3, seed)
    ti = np.concatenate([te[t] for t in B["dual"]])
    return dict(B, clients=list(B["dual"]), tr=tr,
                train_pool=np.concatenate([tr[t] for t in B["dual"]]), test_idx=ti, yte=B["y"][ti])


def run_method(method, C, sdom, seed, rb_args):
    y, tr, cl, ti, yt = C["y"], C["tr"], C["clients"], C["test_idx"], C["yte"]
    if method == "fedavg_logistic":
        pf = fit_logistic(C["Cbs"], y, tr, cl)
        return None if pf is None else _acc(pf(C["Cbs"][ti]).argmax(1), yt)
    if method == "nn_fedprox":
        pf = fit_nn(C["Cbs"], y, tr, cl, seed)
        return _acc(pf(C["Cbs"][ti]).argmax(1), yt)
    if method in ("rulefit_linear", "rulefit_sdaap"):
        sdaap = method == "rulefit_sdaap"
        feat = {"Fc": C["Fsc"] if sdaap else C["Fc"], "subset": C["ssub"] if sdaap else C["core"],
                "Cbs": C["Cbs"]}
        head = make_predictor("rulefit_linear", feat, sdom if sdaap else None, RF_ARGS, seed, y, tr, cl)
        return None if head is None else _acc(head.proba(ti).argmax(1), yt)
    if method == "rb_showwork_sdaap":                     # live LLM rule reasoner on the SDAAP bank
        pv = propose(sdom, C["Fsc"], C["ssub"], y, tr, cl, METHODS["rb_showwork"], seed, rb_args)
        rs = RuleSet(pv["all"], pv["default"])
        return _acc(rs.predict(C["Fsc"][ti], C["ssub"]), yt)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=CLASSICAL, choices=ALL)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rag", default=os.path.join(os.path.dirname(_HERE), "00_eda", "sdaap_rag.json"))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "flip_tray1.json")
    sdom = SDAAPDomain(a.rag)
    rb_args = Namespace(client_model="llama-3.1-8b-instruct", aggregator_model="gpt-oss-120b",
                        mock=a.mock, concurrency=8, eval_examples=16, rounds=4, sdaap=True,
                        capture_prompts=0, feat_src="named", hide_values=False, attach_ranges=True)

    state = {"config": vars(a), "cells": {}}
    if a.resume and os.path.exists(out):
        state = json.load(open(out))
    cells = state["cells"]

    t0 = time.time()
    for flip in (False, True):
        B = _base(sdom, flip)
        tag = "flip" if flip else "base"
        for seed in a.seeds:
            targets = [("infed", ctx_infed(B, seed))] + [(h, ctx_cold(B, h)) for h in B["dual"]]
            for name, C in targets:
                for m in a.methods:
                    k = f"{tag}|{m}|{name}|s{seed}"
                    if k in cells:
                        continue
                    try:
                        r = run_method(m, C, sdom, seed, rb_args)
                    except Exception as e:
                        print(f"[{k}] ERROR {type(e).__name__}: {e}", flush=True)
                        continue
                    if r is None:
                        continue
                    cells[k] = round(float(r), 4)
                    atomic_write(out, state)
                    print(f"  [{k}] acc={cells[k]}", flush=True)

    # ---------------- report ----------------
    def mu(tag, m, name):
        v = [cells[f"{tag}|{m}|{name}|s{s}"] for s in a.seeds if f"{tag}|{m}|{name}|s{s}" in cells]
        return float(np.mean(v)) if v else None

    dual = _base(sdom, False)["dual"]
    normals = [t for t in dual if t != INVERTED]
    print("\n" + "=" * 92)
    print("ORACLE PROBE — flip Tray1's labels.  base -> flip  (mean over seeds)")
    print("=" * 92)
    hdr = f"{'method':<18}{'in-fed':<20}{'cold ' + INVERTED:<22}{'cold normals (mean)':<24}{'cold ALL'}"
    print(hdr)
    for m in a.methods:
        row = f"{m:<18}"
        for name in ["infed", INVERTED]:
            b, f = mu("base", m, name), mu("flip", m, name)
            row += f"{(f'{b:.3f}->{f:.3f}' if b and f else '--'):<{20 if name=='infed' else 22}}"
        bn = [mu("base", m, t) for t in normals]; fn = [mu("flip", m, t) for t in normals]
        bn = [x for x in bn if x]; fn = [x for x in fn if x]
        nb, nf = (np.mean(bn) if bn else None), (np.mean(fn) if fn else None)
        row += f"{(f'{nb:.3f}->{nf:.3f}' if nb and nf else '--'):<24}"
        ab = [mu("base", m, t) for t in dual]; af = [mu("flip", m, t) for t in dual]
        ab = [x for x in ab if x]; af = [x for x in af if x]
        row += (f"{np.mean(ab):.3f}->{np.mean(af):.3f}" if ab and af else "--")
        print(row)
    print("\nper-held-tray detail (base -> flip):")
    print(f"{'method':<18}" + "".join(f"{t:<18}" for t in dual))
    for m in a.methods:
        row = f"{m:<18}"
        for t in dual:
            b, f = mu("base", m, t), mu("flip", m, t)
            row += f"{(f'{b:.3f}->{f:.3f}' if b and f else '--'):<18}"
        print(row)
    print(f"\n  NOTE  cold-{INVERTED} flip == 1-base by construction (Tray1 not in training) — arithmetic.")
    print(f"  REAL  signals = 'cold normals' (Tray1 de-inverted IN TRAINING) and 'in-fed'.")
    print(f"\nwrote {out}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
