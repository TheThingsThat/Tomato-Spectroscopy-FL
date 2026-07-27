"""rulefit_linear for MILK: [standardized B-spline LINEAR terms | tree+grid rules over the NAMED milk
bands] -> federated L1. This is the tomato R31 headline config (which broke 0.90 on tomato) ported to
milk, to see whether the linear-backbone + named-rule-overlay helps where the plain milk `rulefit`
(B-spline linear + opaque B-spline rules) plateaued. Reuses run_rulefit.make_predictor verbatim; only
the domain + feature bases change. Scored on AUC + F1 (accuracy ~0.80 is the all-healthy floor on the
imbalanced mastitis task), 3 seeds, in-fed (per-week 80/20) + cross-week LOTO. Prints the learned named
rules. 0-API.

    python scripts/run_milk_rulefit_linear.py                 # mastitis (SCC>200)
    python scripts/run_milk_rulefit_linear.py --target Fat    # sanity-check on a strong-signal target
Output: 00_eda/milk_rulefit_linear.json
"""
import argparse
import json
import os
import sys
from argparse import Namespace

import numpy as np
from sklearn.metrics import roc_auc_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_rulefit import make_predictor                         # noqa: E402  (domain-agnostic predictor)
from run_showwork_eval import _sss, atomic_write               # noqa: E402

from tomato_fl import bspline_features, milk_features as MF     # noqa: E402
from tomato_fl.domain import MilkNIRDomain                      # noqa: E402
from tomato_fl.evaluation import _core_matrix, confusion_metrics  # noqa: E402
from tomato_fl.paths import MILK_CSV                       # noqa: E402

METHODS = ["rulefit_linear", "rulefit_treeonly", "dense_bspline", "dense_named"]


def _metrics(pred, te_idx, y):
    P = pred.proba(te_idx)
    conf = confusion_metrics(P.argmax(1), y[te_idx])
    tp, fp, fn = conf["tp"], conf["fp"], conf["fn"]
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    try:
        auc = round(float(roc_auc_score(y[te_idx], P[:, 1])), 4) if len(set(y[te_idx].tolist())) > 1 else None
    except Exception:
        auc = None
    return {"acc": conf["accuracy"], "auc": auc, "f1": round(f1, 4),
            "recall": conf["recall"], "precision": conf["precision"],
            "tp": tp, "fp": fp, "tn": conf["tn"], "fn": fn}


def _mk(method, feat, dom, args, seed, y, train_idx, clients):
    # dense_bspline / dense_named -> run_rulefit's dense_logistic with Xf set to the right basis
    m = "dense_logistic" if method.startswith("dense") else method
    return make_predictor(m, feat, dom, args, seed, y, train_idx, clients)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=MILK_CSV)
    ap.add_argument("--target", default="SCC")
    ap.add_argument("--target-thresh", type=float, default=None)   # None -> mastitis 200 (SCC) or median
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--threshold-grid", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "milk_rulefit_linear.json")

    thr = a.target_thresh if a.target_thresh is not None else (200.0 if a.target == "SCC" else None)
    dom = MilkNIRDomain(a.csv, feature_mode="named", target=a.target, target_thresh=thr)
    dom.named_subset = list(MF.FEATURE_NAMES)                       # all 15 named bands as the rule menu
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    Xraw, _y, _g, meta = dom.load()
    Cbs, bn = bspline_features.compute_bspline_matrix(Xraw, meta["wavelengths"], n_basis=10, spectrum_norm="mean")
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    args = Namespace(C=a.C, threshold_grid=a.threshold_grid, mock=False)
    print(f"[milk-rulefit_linear] target={dom.target}>{dom.target_thresh_val:.3g} pos={y.mean():.3f} "
          f"n={len(y)} weeks={len(clients)} named={Fc.shape[1]} bspline={Cbs.shape[1]}", flush=True)

    def feat_for(dense=None):
        d = {"Fc": Fc, "subset": list(subset), "Cbs": Cbs}
        if dense == "bspline":
            d["Xf"], d["xnames"] = Cbs, list(bn)
        else:                                                      # named basis (rulefit_treeonly, dense_named)
            d["Xf"], d["xnames"] = Fc, list(subset)
        return d

    FEAT = {"rulefit_linear": feat_for(), "rulefit_treeonly": feat_for("named"),
            "dense_bspline": feat_for("bspline"), "dense_named": feat_for("named")}

    def in_fed(method, seed):
        tr, te = {}, {}
        for c in clients:
            tr[c], te[c] = _sss(cidx[c], y, 0.2, seed)
        pred = _mk(method, FEAT[method], dom, args, seed, y, tr, clients)
        if pred is None:
            return None, None
        m = _metrics(pred, np.concatenate([te[c] for c in clients]), y)
        return m, pred

    def cross(method, seed):
        Ps, ys = [], []
        for held in clients:
            others = [c for c in clients if c != held]
            tr_g = {c: _sss(cidx[c], y, 0.2, seed)[0] for c in others}
            pred = _mk(method, FEAT[method], dom, args, seed, y, tr_g, others)
            if pred is None:
                continue
            te_h = cidx[held]
            Ps.append(pred.proba(te_h)); ys.append(y[te_h])
        if not Ps:
            return None
        P = np.vstack(Ps); yt = np.concatenate(ys)
        conf = confusion_metrics(P.argmax(1), yt)
        tp, fp, fn = conf["tp"], conf["fp"], conf["fn"]
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        auc = round(float(roc_auc_score(yt, P[:, 1])), 4) if len(set(yt.tolist())) > 1 else None
        return {"acc": conf["accuracy"], "auc": auc, "f1": round(f1, 4),
                "recall": conf["recall"], "precision": conf["precision"],
                "tp": tp, "fp": fp, "tn": conf["tn"], "fn": fn}

    def ms(xs):
        xs = [x for x in xs if x is not None]
        return round(float(np.mean(xs)), 4) if xs else None

    state = {"target": dom.target, "thresh": dom.target_thresh_val, "pos_frac": round(float(y.mean()), 3),
             "cells": {}, "readout": {}}
    for method in METHODS:
        infs, readout = [], None
        for s in a.seeds:
            m, pred = in_fed(method, s)
            infs.append(m)
            if readout is None and getattr(pred, "vocab", None):
                readout = pred.readout(top=8)
        crosses = [cross(method, s) for s in a.seeds]
        agg = {"in_fed": {k: ms([m[k] for m in infs if m]) for k in ("auc", "f1", "recall", "precision", "acc")},
               "cross": {k: ms([c[k] for c in crosses if c]) for k in ("auc", "f1", "recall", "precision", "acc")}}
        cc = [c for c in crosses if c]                              # pooled cross confusion (summed over seeds) for MCC
        for k in ("tp", "fp", "tn", "fn"):
            agg["cross"][k] = int(sum(c[k] for c in cc))
        state["cells"][method] = agg
        if readout:
            state["readout"][method] = readout
        i, c = agg["in_fed"], agg["cross"]
        print(f"[{method:<16}] IN-FED auc={i['auc']} f1={i['f1']} rec={i['recall']} | "
              f"CROSS auc={c['auc']} f1={c['f1']} rec={c['recall']} prec={c['precision']}", flush=True)
    atomic_write(out, state)

    print(f"\n===== MILK rulefit_linear & friends — target {dom.target}>{dom.target_thresh_val:.3g} "
          f"(pos {y.mean():.1%}) =====")
    print(f"{'method':<17}{'in-fed AUC':<12}{'in-fed F1':<11}{'cross AUC':<11}{'cross F1':<10}{'cross rec':<10}{'cross prec':<10}")
    for method in METHODS:
        i, c = state["cells"][method]["in_fed"], state["cells"][method]["cross"]
        print(f"{method:<17}{str(i['auc']):<12}{str(i['f1']):<11}{str(c['auc']):<11}{str(c['f1']):<10}"
              f"{str(c['recall']):<10}{str(c['precision']):<10}")
    if state["readout"].get("rulefit_linear"):
        print("\nrulefit_linear learned NAMED rules (weighted overlay on the B-spline linear backbone):")
        for r in state["readout"]["rulefit_linear"]:
            print("   ", r)
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
