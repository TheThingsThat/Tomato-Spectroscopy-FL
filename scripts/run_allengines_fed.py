"""Federate the LUMIR 'all-engines' 28-feature representation on tomato (cross-tray LOTO).

The newest full LUMIR run gave a CENTRALIZED RBF-SVM 97.7% on a 28-D all-engines vector (menu-ext +
synthesized + self-coded features) — but on LUMIR's easy random split. This runs the SAME representation
(reconstructed natively as `Custom28Domain`) through the project's FEDERATED cross-tray protocol to see
how much survives federation + Tray1 concept-inversion.

Per held tray (dual-class Tray1/3/4/5), train on the other trays and predict the whole held tray:
  fedavg_logistic       size-weighted one-shot logistic consensus (FEDERATED, linear)        [0-API]
  nn_fedprox            iterative FedProx MLP (FEDERATED, nonlinear — the RBF-SVM analogue)   [0-API]
  rulefit_linear        federated L1 over [standardized F28 | tree-rule activations]          [0-API]
  fedsvm_svagg          FEDERATED RBF-SVM by NVFlare's support-vector aggregation (per-client [0-API]
                        local SVM -> union support vectors -> global SVM; NVFlare sklearn-svm SVMAssembler)
  centralized_logistic  pooled logistic — the NON-federated linear ceiling                    [0-API]
  centralized_svc_rbf   pooled RBF-SVM — the NON-federated ceiling (reproduces 97.7 recipe)   [0-API]
Reports per-tray accuracy (Tray1 called out), MEAN over the 4 trays, pooled recall/precision/AUC, and a
centralized RANDOM-split RBF-SVM reference (the ~97.7 headline sanity check on identical features).
NOTE: the SVM-specific federation (FedAvg LinearSVC / per-client RFF -> FedAvg-logistic) is deferred;
here nn_fedprox is the realizable nonlinear federated stand-in for the kernel SVM.  All 0-API.

    python scripts/run_allengines_fed.py
Output: 00_eda/allengines_fed.json
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
import run_milk as RM                                            # noqa: E402  (dataset-agnostic fed fit fns)
from run_showwork_eval import atomic_write                       # noqa: E402

from tomato_fl.domain import Custom28Domain                      # noqa: E402
from tomato_fl.evaluation import _core_matrix, confusion_metrics  # noqa: E402

FEDERATED = ["fedavg_logistic", "nn_fedprox", "rulefit_linear", "fedsvm_svagg"]
CENTRALIZED = ["centralized_logistic", "centralized_svc_rbf"]
ALL = FEDERATED + CENTRALIZED


def _proba(method, F, subset, y, tr, others, seed):
    """Fit on the training trays only; return proba(feature_rows)->(n,2), or None if unfittable."""
    if method == "fedavg_logistic":
        return RM.fit_logistic(F, y, tr, others)
    if method == "rulefit_linear":
        return RM.fit_rulefit(F, subset, y, tr, others)
    if method == "nn_fedprox":
        return RM.fit_nn(F, y, tr, others, seed)
    trp = np.concatenate([tr[c] for c in others])
    if len(set(y[trp].tolist())) < 2:
        return None
    sc = StandardScaler().fit(F[trp])
    if method == "fedsvm_svagg":
        # NVFlare sklearn-svm SVMAssembler algorithm (support-vector aggregation), replicated natively:
        # each client fits a LOCAL RBF-SVM on its OWN tray -> its support vectors; the server UNIONS all
        # clients' support vectors and fits ONE global RBF-SVM on them. Shares only boundary samples, not
        # full data. Same C/gamma as centralized_svc_rbf so the federated-vs-centralized gap is isolated.
        sx, sy = [], []
        for c in others:
            idx = tr[c]
            if len(set(y[idx].tolist())) < 2:
                continue
            loc = SVC(kernel="rbf", C=10, gamma="scale").fit(sc.transform(F[idx]), y[idx])
            Xc = sc.transform(F[idx])[loc.support_]
            sx.append(Xc); sy.append(y[idx][loc.support_])
        if not sx:
            return None
        gx, gy = np.vstack(sx), np.concatenate(sy)
        if len(set(gy.tolist())) < 2:
            return None
        glob = SVC(kernel="rbf", C=10, gamma="scale").fit(gx, gy)       # server: global SVM on unioned SVs
        return lambda Fr: (lambda m: np.column_stack([-m, m]))(
            glob.decision_function(sc.transform(np.asarray(Fr, float))))
    if method == "centralized_logistic":
        lr = LogisticRegression(max_iter=3000).fit(sc.transform(F[trp]), y[trp])
        return lambda Fr: lr.predict_proba(sc.transform(np.asarray(Fr, float)))
    if method == "centralized_svc_rbf":
        clf = SVC(kernel="rbf", C=10, gamma="scale").fit(sc.transform(F[trp]), y[trp])
        return lambda Fr: (lambda m: np.column_stack([-m, m]))(
            clf.decision_function(sc.transform(np.asarray(Fr, float))))
    raise ValueError(method)


def cold_loto(method, F, subset, y, cidx, clients, seed):
    """Leave-one-tray-out: per-tray accuracy + MEAN over trays + pooled recall/precision/AUC."""
    per_tray, probs, ys = {}, [], []
    for held in clients:
        others = [c for c in clients if c != held]
        tr = {c: cidx[c] for c in others}                       # train on the WHOLE of every other tray
        proba = _proba(method, F, subset, y, tr, others, seed)
        if proba is None:
            return None
        hi = cidx[held]
        Ph = np.asarray(proba(F[hi]), float)
        per_tray[held] = round(float((Ph.argmax(1) == y[hi]).mean()), 4)
        probs.append(Ph); ys.append(y[hi])
    P = np.vstack(probs); yt = np.concatenate(ys)
    conf = confusion_metrics(P.argmax(1), yt)
    try:
        auc = round(float(roc_auc_score(yt, P[:, 1])), 4) if len(set(yt.tolist())) > 1 else None
    except Exception:
        auc = None
    return {"per_tray": per_tray,
            "MEAN_acc": round(float(np.mean([per_tray[t] for t in clients])), 4),
            "pooled_acc": conf["accuracy"], "recall": conf["recall"],
            "precision": conf["precision"], "auc": auc}


def centralized_random_svm(F, y, seed=3):
    """Reproduce the LUMIR headline: pooled RBF-SVM, class-balanced random 80/20 split (the easy partition)."""
    rng = np.random.RandomState(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    n = min(len(i0), len(i1))
    bal = np.concatenate([rng.choice(i0, n, replace=False), rng.choice(i1, n, replace=False)])
    rng.shuffle(bal)
    cut = int(0.8 * len(bal))
    tr, te = bal[:cut], bal[cut:]
    sc = StandardScaler().fit(F[tr])
    clf = SVC(kernel="rbf", C=10, gamma="scale").fit(sc.transform(F[tr]), y[tr])
    return round(float(clf.score(sc.transform(F[te]), y[te])), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "allengines_fed.json")

    dom = Custom28Domain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)     # F == the 28-feature matrix (identity domain)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    ref_svm = centralized_random_svm(F, y)
    print(f"[allengines-fed] n={len(y)} feat={F.shape[1]} trays={clients} pos={y.mean():.3f} "
          f"| centralized RBF-SVM (random split) = {ref_svm}  (LUMIR reported 0.977)", flush=True)

    state = {"n": int(len(y)), "n_feat": int(F.shape[1]), "trays": clients,
             "pos_frac": round(float(y.mean()), 3), "centralized_svm_random_split": ref_svm, "cells": {}}
    if a.resume and os.path.exists(out):
        state = json.load(open(out))

    def msd(vals, k):
        vs = [v[k] for v in vals if v and v.get(k) is not None]
        return round(float(np.mean(vs)), 4) if vs else None

    for method in a.methods:
        if method in state["cells"]:
            print(f"[{method}] cached, skip", flush=True); continue
        runs = [r for r in (cold_loto(method, F, subset, y, cidx, clients, s) for s in a.seeds) if r]
        if not runs:
            print(f"[{method}] no fittable folds, skip", flush=True); continue
        per_tray = {t: round(float(np.mean([r["per_tray"][t] for r in runs])), 4) for t in clients}
        cell = {"seeds": a.seeds, "per_tray": per_tray,
                "MEAN_acc": msd(runs, "MEAN_acc"), "pooled_acc": msd(runs, "pooled_acc"),
                "recall": msd(runs, "recall"), "precision": msd(runs, "precision"), "auc": msd(runs, "auc")}
        state["cells"][method] = cell
        atomic_write(out, state)
        t1 = per_tray.get("Tray1")
        print(f"[{method:<20}] cross-tray MEAN acc={cell['MEAN_acc']}  Tray1={t1}  "
              f"(T3/4/5={per_tray.get('Tray3')}/{per_tray.get('Tray4')}/{per_tray.get('Tray5')})  "
              f"pooled rec={cell['recall']} prec={cell['precision']} auc={cell['auc']}", flush=True)

    print(f"\n===== ALL-ENGINES 28-FEATURE REP — FEDERATED cross-tray LOTO (tomato bacterial spot) =====")
    print(f"centralized RBF-SVM, easy random split (reproduces LUMIR): {state['centralized_svm_random_split']}  (~0.977)")
    print(f"{'method':<22}{'MEAN acc':<10}{'Tray1':<9}{'Tray3':<9}{'Tray4':<9}{'Tray5':<9}{'pooled AUC':<11}")
    for method in a.methods:
        c = state["cells"].get(method)
        if not c:
            continue
        pt = c["per_tray"]
        print(f"{method:<22}{str(c['MEAN_acc']):<10}{str(pt.get('Tray1')):<9}{str(pt.get('Tray3')):<9}"
              f"{str(pt.get('Tray4')):<9}{str(pt.get('Tray5')):<9}{str(c['auc']):<11}")
    print("\nnote: tomato balanced (~0.54 pos) -> accuracy is meaningful. The gap between the centralized "
          "random-split RBF-SVM and the federated cross-tray MEAN isolates federation + tray transfer; "
          "Tray1 is concept-inverted (representation-invariant per R38/R41/R43). wrote", out, flush=True)


if __name__ == "__main__":
    main()
