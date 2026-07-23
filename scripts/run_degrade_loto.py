"""B1 — degradation x COLD-TRANSFER grid (the wall x the stressors). 0-API.

The existing robustness test (run_robustness.py) degrades on the RANDOM partition where there is no
concept shift. This runs the SAME degradations under leave-one-tray-out: train on all-but-one tray,
test on the ENTIRE held tray. Hypothesis (the novel bit): on the concept-inverted Tray1 a model
cleanly fits the training P(y|x) which is INVERTED there, so it is confidently WRONG (acc below
chance, esp. the high-capacity nn_fedprox at ~0.22, R45); degrading that fit (few-data / label /
noise) pushes predictions TOWARD chance, so retention goes NON-MONOTONE / >1 on Tray1 while it stays
<1 on the normal trays. i.e. the wall flips the SIGN of robustness, and degradation acts as an
accidental regularizer against the inversion.

Reuses run_robustness.degrade_cell / run_method unchanged (they key off ctx); only the context is
tray-LOTO instead of a random per-client split.

    python scripts/run_degrade_loto.py                       # classical, all held trays, 3 seeds
    python scripts/run_degrade_loto.py --held Tray1 --seeds 0 1 2 --resume
Output: 00_eda/degrade_loto.json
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
from run_robustness import AXES, CLASSICAL, degrade_cell, run_method   # reuse the degradation machinery
from run_showwork_eval import atomic_write                            # noqa: E402

from tomato_fl import bspline_features, features                       # noqa: E402
from tomato_fl.domain import SDAAPDomain, TomatoSpectraDomain          # noqa: E402

AXES_STD = ["few_data", "missing", "noise", "label"]                   # the 4 stressors (band_drop = B2)


def build_ctx_loto(held, sdom):
    """Tray-LOTO context with the same keys run_robustness.degrade_cell / run_method expect:
    train = every OTHER dual-class tray (each tray = one federated client, all its rows), test = the
    ENTIRE held tray."""
    dom = TomatoSpectraDomain()
    X, y, groups, meta = dom.load()
    wl = meta["wavelengths"]; groups = np.asarray(groups)
    F30, names = features.compute_feature_matrix(X, wl)
    core = list(features.CORE_FEATURES); core_idx = [names.index(n) for n in core]
    Cbs, _ = bspline_features.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    Fs, snames = sdom.compute_features(X, {"wavelengths": wl})
    ssub = sdom.feature_subset(); ssidx = [snames.index(n) for n in ssub]
    dual = [t for t in sorted(set(groups.tolist())) if len(set(y[groups == t].tolist())) == 2]
    train_trays = [t for t in dual if t != held]
    tr = {t: np.where(groups == t)[0] for t in train_trays}
    train_pool = np.concatenate([tr[t] for t in train_trays])
    test_idx = np.where(groups == held)[0]
    return dict(X=X, y=y, wl=wl, groups=groups, core=core, core_idx=core_idx, ssub=ssub, ssidx=ssidx,
                Cbs=Cbs, Fc=F30[:, core_idx], Fsc=Fs[:, ssidx], clients=train_trays, tr=tr,
                train_pool=train_pool, test_idx=test_idx, yte=y[test_idx], held=held, dual=dual)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=CLASSICAL, choices=CLASSICAL)   # 0-API only
    ap.add_argument("--held", nargs="+", default=None, help="held trays (default: all dual-class)")
    ap.add_argument("--axes", nargs="+", default=AXES_STD, choices=list(AXES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rag", default=os.path.join(os.path.dirname(_HERE), "00_eda", "sdaap_rag.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "degrade_loto.json")
    sdom = SDAAPDomain(a.rag)
    rb_args = Namespace(mock=True)                                     # unused (classical only)

    state = {"config": vars(a), "axes": {k: AXES[k] for k in a.axes}, "cells": {}}
    if a.resume and os.path.exists(out):
        state = json.load(open(out)); print(f"[resume] {len(state['cells'])} cells", flush=True)
    cells = state["cells"]

    ctx0 = build_ctx_loto("__none__", sdom)                            # to discover the dual-class trays
    held_trays = a.held or ctx0["dual"]
    t0 = time.time()
    for held in held_trays:
        ctx = build_ctx_loto(held, sdom)
        print(f"[held {held}] train_trays={ctx['clients']} n_test={len(ctx['test_idx'])}", flush=True)
        for method in a.methods:
            for seed in a.seeds:
                plan = ([(f"{held}|{method}|clean|s{seed}", "few_data", 0, 1.0)]
                        + [(f"{held}|{method}|{ax}|L{li}|s{seed}", ax, li, lv)
                           for ax in a.axes for li, lv in enumerate(AXES[ax]) if li > 0])
                for cellkey, axis, li, level in plan:
                    if cellkey in cells:
                        continue
                    try:
                        reps, y_fit, tr, X_rep = degrade_cell(axis, li, level, ctx, sdom, seed)
                        r = run_method(method, reps, y_fit, tr, ctx, X_rep, sdom, seed, True, rb_args)
                    except Exception as e:
                        print(f"[{cellkey}] ERROR {type(e).__name__}: {e}", flush=True)
                        continue
                    if r is None:
                        continue
                    cells[cellkey] = r
                    atomic_write(out, state)

    # ---- retention summary: does degradation HELP on the inverted tray and HURT on normal trays? ----
    def acc(held, m, ax, li, s):
        k = f"{held}|{m}|clean|s{s}" if li == 0 else f"{held}|{m}|{ax}|L{li}|s{s}"
        return cells[k]["acc"] if k in cells else None

    def mean_acc(held, m, ax, li):
        vs = [acc(held, m, ax, li, s) for s in a.seeds if acc(held, m, ax, li, s) is not None]
        return float(np.mean(vs)) if vs else None

    print("\n===== B1: clean cold-transfer acc + degradation RETENTION (acc(maxlevel)/acc(clean)) =====")
    print("(retention > 1 means degrading the TRAIN fit IMPROVED held-tray acc — the wall as anti-signal)\n")
    for m in a.methods:
        print(f"#### {m}")
        print(f"{'held':<8}{'clean':<8}" + "".join(f"{ax[:7]:<9}" for ax in a.axes))
        for held in held_trays:
            base = mean_acc(held, m, "few_data", 0)
            row = f"{held:<8}{(round(base,3) if base else None)!s:<8}"
            for ax in a.axes:
                top = mean_acc(held, m, ax, len(AXES[ax]) - 1)
                ret = round(top / base, 2) if (base and top) else None
                row += f"{ret!s:<9}"
            print(row)
        print()
    print(f"wrote {out}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
