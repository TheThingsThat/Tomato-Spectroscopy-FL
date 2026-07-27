"""Our federated models on a SECOND, unrelated spectroscopy dataset — milk NIR (Data in Brief 2023).

Demonstrates the DataDomain generalization: the tomato classifier stack runs UNCHANGED on milk NIR via
`MilkNIRDomain` (B-spline features; label = subclinical mastitis SCC>200; clients = week SET or cow).
The tomato named indices don't apply (no chlorophyll at 960-1690 nm), so the basis is the domain-agnostic
B-spline functional rep — exactly what our best method (RuleFit-linear / dense-logistic over B-spline) uses.

Methods (all federated, over B-spline coeffs): fedavg_logistic, rulefit (linear+tree rules), nn_fedprox.
Protocols: in_fed (per-client 60/20/20) and cross_client LOTO (leave-one-week/cow-out = the paper's
calibration-monitoring-across-time concern). Mastitis is 20% positive, so we report recall/precision/AUC,
not just accuracy (all-healthy already scores ~0.80). Conformal selective-accuracy per cell. CPU, 0-API.

    python scripts/run_milk.py --csv "<path>/data_table.csv"
    python scripts/run_milk.py --group Cow_ID --methods fedavg_logistic rulefit
Output: 00_eda/milk_nir.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_showwork_eval import atomic_write, _sss           # noqa: E402
from run_rulefit import _fed_l1                            # noqa: E402  (per-client L1 -> consensus)

from tomato_fl import conformal as CF, rulefit as RF       # noqa: E402
from tomato_fl.domain import MilkNIRDomain                 # noqa: E402
from tomato_fl.evaluation import _core_matrix, confusion_metrics  # noqa: E402
from tomato_fl.federated_nn import FedConfig, federated_standardizer, federated_train  # noqa: E402
from tomato_fl.hybrid_coefficients import consensus_coefficients, extract_per_client_coefficients  # noqa: E402
from tomato_fl.paths import MILK_CSV                       # noqa: E402

ALL = ["fedavg_logistic", "rulefit", "nn_fedprox"]


# --------------------------------------------------------------------------- predictors (return proba_fn(F_rows)->(n,2))
def fit_logistic(F, y, tr, clients):
    keys = list(range(F.shape[1]))
    coefs, intr, (gm, gs) = extract_per_client_coefficients(F, y, tr, clients, keys)
    if not coefs:
        return None
    sizes = {c: len(tr[c]) for c in clients}
    coef, used = consensus_coefficients(coefs, keys, sizes)
    b = sum(intr[c] * sizes[c] for c in used) / (sum(sizes[c] for c in used) or 1)
    coef = np.asarray(coef, float)
    def proba(Fr):
        z = ((np.asarray(Fr, float) - gm) / gs) @ coef + b
        p = 1.0 / (1.0 + np.exp(-z))
        return np.stack([1 - p, p], axis=1)
    return proba


def fit_rulefit(F, subset, y, tr, clients, C=1.0):
    """RuleFit-linear analogue: [standardized B-spline linear terms | tree-rule activations over them]."""
    gm, gs = federated_standardizer(F, tr, clients)
    tree = RF.tree_rules_per_client(F, y, subset, tr, clients)
    tr_pool = np.concatenate([tr[c] for c in clients])
    vocab = RF.assemble_vocabulary([], tree_rules=tree, threshold_grid=4, F_train=F[tr_pool], names=subset)
    def M_of(Fr):
        Fr = np.asarray(Fr, float)
        return np.hstack([(Fr - gm) / gs, RF.build_activation_matrix(Fr, subset, vocab)])
    coef, b = _fed_l1(M_of(F), y, tr, clients, C)
    if coef is None:
        return None
    def proba(Fr):
        z = M_of(Fr) @ coef + b
        p = 1.0 / (1.0 + np.exp(-z))
        return np.stack([1 - p, p], axis=1)
    return proba


def fit_nn(F, y, tr, clients, seed):
    fm = federated_train(F, y, tr, clients,
                         FedConfig(strategy="fedprox", model="mlp", rounds=40, local_epochs=4,
                                   mu=0.01, seed=seed))
    return lambda Fr: fm.predict_proba(np.asarray(Fr, float))


def build(method, F, subset, y, tr, clients, seed):
    if method == "fedavg_logistic":
        return fit_logistic(F, y, tr, clients)
    if method == "rulefit":
        return fit_rulefit(F, subset, y, tr, clients)
    return fit_nn(F, y, tr, clients, seed)


# --------------------------------------------------------------------------- scoring (imbalance-aware)
def score(proba_fn, F, cal_idx, te_idx, y):
    if proba_fn is None:
        return None
    P = proba_fn(F[te_idx])
    conf = confusion_metrics(P.argmax(1), y[te_idx])          # acc/recall/specificity/precision
    try:
        auc = round(float(roc_auc_score(y[te_idx], P[:, 1])), 4) if len(set(y[te_idx].tolist())) > 1 else None
    except Exception:
        auc = None
    sel = None
    try:
        cal = CF.calibrate(CF.prob_nonconformity_matrix(proba_fn(F[cal_idx])), y[cal_idx], alpha=0.1, scorer="prob")
        sets = CF.predict_sets(CF.prob_nonconformity_matrix(P), cal)
        sel = round(float(CF.selective_accuracy(sets, y[te_idx])["selective_acc"]), 4)
    except Exception:
        pass
    return {"acc": conf["accuracy"], "recall": conf["recall"], "specificity": conf["specificity"],
            "precision": conf["precision"], "auc": auc, "sel_acc": sel,
            "tp": conf["tp"], "fp": conf["fp"], "tn": conf["tn"], "fn": conf["fn"]}


def in_fed(method, F, subset, y, cidx, clients, seed):
    tr, cal, te = {}, {}, {}
    for c in clients:
        tr80, te20 = _sss(cidx[c], y, 0.2, seed)
        tr60, cal20 = _sss(tr80, y, 0.25, seed)
        tr[c], cal[c], te[c] = tr60, cal20, te20
    pf = build(method, F, subset, y, tr, clients, seed)
    return score(pf, F, np.concatenate([cal[c] for c in clients]),
                 np.concatenate([te[c] for c in clients]), y)


def cross_client(method, F, subset, y, cidx, clients, seed):
    preds, ys, sels = [], [], []
    for held in clients:
        others = [c for c in clients if c != held]
        tr_g = {c: _sss(cidx[c], y, 0.2, seed)[0] for c in others}
        cal_g = np.concatenate([_sss(cidx[c], y, 0.2, seed)[1] for c in others])
        pf = build(method, F, subset, y, tr_g, others, seed)
        if pf is None:
            continue
        te = cidx[held]
        preds.append(pf(F[te])); ys.append(y[te])
        s = score(pf, F, cal_g, te, y)
        if s and s["sel_acc"] is not None:
            sels.append(s["sel_acc"])
    if not preds:
        return None
    P = np.vstack(preds); yt = np.concatenate(ys)
    conf = confusion_metrics(P.argmax(1), yt)
    return {"acc": conf["accuracy"], "recall": conf["recall"], "specificity": conf["specificity"],
            "precision": conf["precision"], "auc": round(float(roc_auc_score(yt, P[:, 1])), 4),
            "sel_acc": round(float(np.mean(sels)), 4) if sels else None,
            "tp": conf["tp"], "fp": conf["fp"], "tn": conf["tn"], "fn": conf["fn"]}


def _ms(xs, k):
    xs = [c[k] for c in xs if c and c.get(k) is not None]
    return {"mean": round(float(np.mean(xs)), 4), "sd": round(float(np.std(xs)), 4)} if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=MILK_CSV)
    ap.add_argument("--group", default="SET", choices=["SET", "Cow_ID"])
    ap.add_argument("--cow-clients", type=int, default=0,
                    help="with --group Cow_ID, bin the 41 cows into this many clients (whole cows, "
                         "sample-count balanced). 0 = one client per cow.")
    ap.add_argument("--scc-thresh", type=float, default=200.0)
    ap.add_argument("--n-basis", type=int, default=10)
    ap.add_argument("--methods", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "00_eda", "milk_nir.json")

    dom = MilkNIRDomain(a.csv, group=a.group, scc_thresh=a.scc_thresh, n_basis=a.n_basis,
                        cow_clients=a.cow_clients)
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)     # F = B-spline coeffs
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    print(f"[milk] n={len(y)} mastitis={y.mean():.3f} clients={len(clients)} ({a.group}) bands={dom.X.shape[1]} "
          f"B-spline={F.shape[1]} coeffs", flush=True)

    state = {"cells": {}, "config": vars(a),
             "meta": {"n": int(len(y)), "mastitis_frac": round(float(y.mean()), 3), "n_clients": len(clients)}}
    for method in a.methods:
        # in-fed: mean over seeds ; cross-client LOTO: 1 seed (already 8-fold)
        infs = [in_fed(method, F, subset, y, cidx, clients, s) for s in a.seeds]
        cross = cross_client(method, F, subset, y, cidx, clients, a.seeds[0])
        state["cells"][method] = {
            "in_fed": {k: _ms(infs, k) for k in ("acc", "recall", "specificity", "precision", "auc", "sel_acc")},
            "in_fed_seeds": infs, "cross_client": cross}
        atomic_write(out, state)
        i = state["cells"][method]["in_fed"]
        cx = cross or {}
        print(f"[{method:16s}] IN-FED auc={i['auc']['mean'] if i['auc'] else None} rec={i['recall']['mean'] if i['recall'] else None} "
              f"prec={i['precision']['mean'] if i['precision'] else None} | CROSS-{a.group} auc={cx.get('auc')} rec={cx.get('recall')} prec={cx.get('precision')}",
              flush=True)

    print("\n===== Milk NIR mastitis (SCC>200) — our federated models over B-spline =====")
    print(f"{'method':<17}{'in-fed AUC':<14}{'in-fed recall':<15}{'cross AUC':<12}{'cross recall':<13}")
    for m in a.methods:
        c = state["cells"][m]; i = c["in_fed"]; x = c["cross_client"] or {}
        ia = i["auc"]["mean"] if i["auc"] else None
        ir = i["recall"]["mean"] if i["recall"] else None
        print(f"{m:<17}{str(ia):<14}{str(ir):<15}{str(x.get('auc')):<12}{str(x.get('recall')):<13}")
    print("\nnote: mastitis is 20% positive -> AUC/recall matter; acc~0.80 = trivial all-healthy.")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
