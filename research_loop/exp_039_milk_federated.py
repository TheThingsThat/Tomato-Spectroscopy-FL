"""exp_039 — FedAvg vs pooled on MILK, so the "federation is nearly free" claim is tested on both tasks.

Adversarial review noted the federation claim was demonstrated only on tomato and asserted for milk. This
runs the milk analogue: identical representation (B-spline coeffs), identical protocol (leave-one-week-out,
predictions pooled across held-out clients), identical head class (logistic, max_iter=5000, globally
standardized). The ONLY difference between arms is the training regime:

  pooled  — one logistic fit on the concatenated training rows of all other clients (centralized ceiling)
  fedavg  — per-client logistics, coefficients averaged by client size (the aggregation run_milk.py uses);
            no raw rows ever leave a client

Reporting AUC (milk is ~20% positive, so accuracy is trivially ~0.80 for all-healthy).

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_039_milk_federated.py [nseeds]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from run_showwork_eval import _sss                                              # noqa: E402
from tomato_fl.domain import MilkNIRDomain                                      # noqa: E402
from tomato_fl.evaluation import _core_matrix                                   # noqa: E402
from tomato_fl.federated_nn import federated_standardizer                       # noqa: E402
from tomato_fl.hybrid_coefficients import (consensus_coefficients,              # noqa: E402
                                           extract_per_client_coefficients)
from tomato_fl.paths import MILK_CSV as CSV                                     # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "experiments", "exp_039_milk_federated")


def _proba(Fr, coef, b, gm, gs):
    z = ((np.asarray(Fr, float) - gm) / gs) @ np.asarray(coef, float) + b
    p = 1.0 / (1.0 + np.exp(-z))
    return np.stack([1 - p, p], axis=1)


def fit_fedavg(F, y, tr, clients):
    """Per-client logistics, coefficients averaged by client size (identical to run_milk.fit_logistic)."""
    keys = list(range(F.shape[1]))
    coefs, intr, (gm, gs) = extract_per_client_coefficients(F, y, tr, clients, keys)
    if not coefs:
        return None
    sizes = {c: len(tr[c]) for c in clients}
    coef, used = consensus_coefficients(coefs, keys, sizes)
    b = sum(intr[c] * sizes[c] for c in used) / (sum(sizes[c] for c in used) or 1)
    return lambda Fr: _proba(Fr, coef, b, gm, gs)


def fit_pooled(F, y, tr, clients):
    """One logistic on the concatenated training rows — same standardizer, same solver settings."""
    gm, gs = federated_standardizer(F, tr, clients)
    idx = np.concatenate([tr[c] for c in clients])
    if len(set(y[idx].tolist())) < 2:
        return None
    lr = LogisticRegression(max_iter=5000).fit((F[idx] - gm) / gs, y[idx])
    return lambda Fr: _proba(Fr, lr.coef_[0], float(lr.intercept_[0]), gm, gs)


def cross_client_auc(fit_fn, F, y, cidx, clients, seed):
    """Leave-one-week-out; pool held-out predictions across clients, then score once."""
    preds, ys = [], []
    for held in clients:
        others = [c for c in clients if c != held]
        tr_g = {c: _sss(cidx[c], y, 0.2, seed)[0] for c in others}
        pf = fit_fn(F, y, tr_g, others)
        if pf is None:
            continue
        te = cidx[held]
        preds.append(pf(F[te])); ys.append(y[te])
    if not preds:
        return None
    P = np.vstack(preds); yt = np.concatenate(ys)
    return float(roc_auc_score(yt, P[:, 1]))


def main(nseeds=5):
    dom = MilkNIRDomain(CSV, group="SET", scc_thresh=200.0, n_basis=10, cow_clients=0)
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    print("[milk] n=%d mastitis=%.3f clients=%d (week) B-spline=%d coeffs" % (
        len(y), y.mean(), len(clients), F.shape[1]))

    res = {}
    for arm, fn in (("pooled", fit_pooled), ("fedavg", fit_fedavg)):
        aucs = [cross_client_auc(fn, F, y, cidx, clients, s) for s in range(nseeds)]
        aucs = [a for a in aucs if a is not None]
        res[arm] = {"auc_mean": round(float(np.mean(aucs)), 4), "auc_sd": round(float(np.std(aucs)), 4),
                    "per_seed": [round(a, 4) for a in aucs]}
        print("  %-7s cold-week AUC = %.4f +/- %.4f  %s" % (
            arm, res[arm]["auc_mean"], res[arm]["auc_sd"], res[arm]["per_seed"]))

    cost = res["pooled"]["auc_mean"] - res["fedavg"]["auc_mean"]
    res["fed_cost_auc"] = round(float(cost), 4)
    res["meta"] = {"task": "milk", "rep": "bspline10", "protocol": "leave-one-week-out (pooled predictions)",
                   "head": "logistic(max_iter=5000), globally standardized", "n_clients": len(clients),
                   "seeds": nseeds, "n": int(len(y))}
    print("  federation cost (pooled - fedavg) = %+.4f AUC" % cost)

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "metrics.json")
    with open(p, "w") as f:
        json.dump(res, f, indent=2)
    print("JSON ->", p)
    return res


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
