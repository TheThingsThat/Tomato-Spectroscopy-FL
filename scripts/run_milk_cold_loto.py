"""COLD-LOTO mastitis comparison across TWO client partitions (by week SET / by cow Cow_ID).

Leave-one-client-out: train on the other clients, predict the whole held-out client, pool over folds.
Methods:
  fedavg_logistic       size-weighted one-shot logistic consensus over B-spline(10)      [0-API]
  centralized_logistic  pooled (NON-federated) logistic over B-spline(10) — the ceiling   [0-API]
  nn_fedprox            iterative FedProx MLP over B-spline(10)                            [0-API]
  rulefit_linear        [B-spline linear | tree+grid rules over 15 named bands] -> fed L1 [0-API]
  rb_showwork           reasoningbank LLM rules over the core4 named bands (attach_ranges) [LLM]
Metrics: AUC + F1 + recall + precision (mastitis ~20% positive; rb_showwork = hard rules -> no AUC).
Seeds: 3 for the classical arms, 1 for rb_showwork (per the request; the LLM arm is expensive).

    python scripts/run_milk_cold_loto.py --group SET
    python scripts/run_milk_cold_loto.py --group Cow_ID --cow-clients 5 --methods rb_showwork --resume
Output: 00_eda/milk_cold_loto_<group>.json
"""
import argparse
import json
import os
import sys
from argparse import Namespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_milk import fit_logistic, fit_nn                      # noqa: E402  (B-spline proba fns)
from run_rulefit import make_predictor                         # noqa: E402  (rulefit_linear Head)
from run_showwork_eval import METHODS, eval_method, _sss, atomic_write  # noqa: E402

from tomato_fl import bspline_features, milk_features as MF     # noqa: E402
from tomato_fl.domain import MilkNIRDomain                      # noqa: E402
from tomato_fl.evaluation import _core_matrix, confusion_metrics  # noqa: E402
from tomato_fl.paths import MILK_CSV                       # noqa: E402

CLASSICAL = ["fedavg_logistic", "centralized_logistic", "nn_fedprox", "rulefit_linear", "fedsvm_svagg"]
ALL = CLASSICAL + ["rb_showwork"]


def _metrics(P, yt):
    conf = confusion_metrics(P.argmax(1), yt)
    tp, fp, fn = conf["tp"], conf["fp"], conf["fn"]
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    try:
        auc = round(float(__import__("sklearn.metrics", fromlist=["roc_auc_score"])
                          .roc_auc_score(yt, P[:, 1])), 4) if len(set(yt.tolist())) > 1 else None
    except Exception:
        auc = None
    return {"auc": auc, "f1": round(f1, 4), "recall": conf["recall"], "precision": conf["precision"],
            "acc": conf["accuracy"], "tp": tp, "fp": fp, "tn": conf["tn"], "fn": fn}


def _from_conf(conf):                                          # for rb_showwork (hard rules; confusion only)
    tp, fp, fn = conf["tp"], conf["fp"], conf["fn"]
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"auc": None, "f1": round(f1, 4), "recall": conf["recall"], "precision": conf["precision"],
            "acc": conf["accuracy"], "tp": tp, "fp": fp, "tn": conf["tn"], "fn": fn}


def _best_f1_threshold(pv, yv):
    """Threshold that maximizes F1 on the VALIDATION probabilities (grid search). Falls back to 0.5
    if validation is single-class. This is the ONLY place the decision threshold is chosen, and it
    sees validation data only (carved from the training clients) — never the held-out test client."""
    yv = np.asarray(yv)
    if len(set(yv.tolist())) < 2:
        return 0.5
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.linspace(0.05, 0.95, 91), 3):
        h = (pv > t).astype(int)
        tp = int(((h == 1) & (yv == 1)).sum()); fp = int(((h == 1) & (yv == 0)).sum()); fn = int(((h == 0) & (yv == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def _proba_fn(method, y, tr, others, seed, Fb, feat, dom, args):
    """Fit the fold's model on the training clients only; return proba(idx)->(n,2), or None."""
    if method == "fedavg_logistic":
        pf = fit_logistic(Fb, y, tr, others)
        return (lambda idx: pf(Fb[idx])) if pf else None
    if method == "centralized_logistic":
        trp = np.concatenate([tr[c] for c in others])
        if len(set(y[trp].tolist())) < 2:
            return None
        sc = StandardScaler().fit(Fb[trp])
        lr = LogisticRegression(max_iter=3000).fit(sc.transform(Fb[trp]), y[trp])
        return lambda idx: lr.predict_proba(sc.transform(Fb[idx]))
    if method == "nn_fedprox":
        pf = fit_nn(Fb, y, tr, others, seed)
        return lambda idx: pf(Fb[idx])
    if method == "rulefit_linear":
        pred = make_predictor("rulefit_linear", feat, dom, args, seed, y, tr, others)
        return (lambda idx: pred.proba(idx)) if pred else None
    if method == "fedsvm_svagg":
        # NVFlare sklearn-svm SVMAssembler (support-vector aggregation): each week-client fits a local
        # RBF-SVM -> its support vectors; server unions them and fits one global RBF-SVM. Over B-spline(10).
        from sklearn.svm import SVC
        trp = np.concatenate([tr[c] for c in others])
        if len(set(y[trp].tolist())) < 2:
            return None
        sc = StandardScaler().fit(Fb[trp])
        sx, sy = [], []
        for c in others:
            idx = tr[c]
            if len(set(y[idx].tolist())) < 2:
                continue
            loc = SVC(kernel="rbf", C=10, gamma="scale").fit(sc.transform(Fb[idx]), y[idx])
            sx.append(sc.transform(Fb[idx])[loc.support_]); sy.append(y[idx][loc.support_])
        if not sx:
            return None
        gx, gy = np.vstack(sx), np.concatenate(sy)
        if len(set(gy.tolist())) < 2:
            return None
        glob = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=0).fit(gx, gy)
        return lambda idx: glob.predict_proba(sc.transform(Fb[idx]))
    return None


def _hard_metrics(P, hard, yt, thr):
    """Metrics from a HARD label vector (F1/recall/precision/acc) + threshold-free AUC from probs."""
    conf = confusion_metrics(hard, yt)
    tp, fp, fn = conf["tp"], conf["fp"], conf["fn"]
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    try:
        auc = round(float(roc_auc_score(yt, P[:, 1])), 4) if len(set(yt.tolist())) > 1 else None
    except Exception:
        auc = None
    return {"auc": auc, "f1": round(f1, 4), "recall": conf["recall"], "precision": conf["precision"],
            "acc": conf["accuracy"], "thr_mean": round(float(np.mean(thr)), 3) if len(thr) else 0.5,
            "tp": tp, "fp": fp, "tn": conf["tn"], "fn": fn}


def cold_classical(method, y, cidx, clients, seed, Fb, feat, dom, args, tune=False):
    """Leave-one-client-out; pool held-client predictions; AUC+F1+recall+precision.

    tune=True: per fold, pick the decision threshold on a VALIDATION slice = the 20% of each TRAINING
    client held back from fitting (`_sss(...)[1]`), then apply it to the held-out client. The test
    client's rows are never used to fit the model OR to pick the threshold (asserted disjoint below).
    Returns {"at_0.5": m, "tuned": m} when tuning, else the flat @0.5 metrics (back-compatible)."""
    probs, ys, hard05, hardT, thrT = [], [], [], [], []
    for held in clients:
        others = [c for c in clients if c != held]
        splits = {c: _sss(cidx[c], y, 0.2, seed) for c in others}   # one split per client -> disjoint 80/20
        tr = {c: splits[c][0] for c in others}
        hi = cidx[held]
        proba = _proba_fn(method, y, tr, others, seed, Fb, feat, dom, args)
        if proba is None:
            continue
        Ph = proba(hi)
        t = 0.5
        if tune:
            val = np.concatenate([splits[c][1] for c in others])
            # LEAKAGE GUARDS: fit / validation / held-out-test are mutually disjoint index sets.
            fit_idx = np.concatenate([tr[c] for c in others])
            assert len(np.intersect1d(val, hi)) == 0, "test client leaked into validation"
            assert len(np.intersect1d(val, fit_idx)) == 0, "validation leaked into fit set"
            assert len(np.intersect1d(fit_idx, hi)) == 0, "test client leaked into fit set"
            t = _best_f1_threshold(proba(val)[:, 1], y[val])
        probs.append(Ph); ys.append(y[hi])
        hard05.append((Ph[:, 1] > 0.5).astype(int))
        hardT.append((Ph[:, 1] > t).astype(int))
        thrT.append(t)
    if not probs:
        return None
    P = np.vstack(probs); yt = np.concatenate(ys)
    m05 = _hard_metrics(P, np.concatenate(hard05), yt, [0.5])
    if not tune:
        return m05
    return {"at_0.5": m05, "tuned": _hard_metrics(P, np.concatenate(hardT), yt, thrT)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=MILK_CSV)
    ap.add_argument("--group", default="SET", choices=["SET", "Cow_ID"])
    ap.add_argument("--cow-clients", type=int, default=5)
    ap.add_argument("--methods", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rb-seed", type=int, default=0)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--threshold-grid", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--tune-threshold", action="store_true",
                    help="pick each fold's decision threshold on a validation slice of the TRAINING clients "
                         "(leakage-clean) instead of the default 0.5; reports @0.5 vs tuned side by side.")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tag = "_tuned" if a.tune_threshold else ""
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", f"milk_cold_loto{tag}_{a.group}.json")

    if "rb_showwork" in a.methods and not a.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key; run classical methods only, or --skip-preflight.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=a.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    dom = MilkNIRDomain(a.csv, group=a.group, cow_clients=a.cow_clients, feature_mode="named", target="SCC")
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)     # F = 15 named bands
    Xraw, _y, _g, meta = dom.load()
    Cbs, bn = bspline_features.compute_bspline_matrix(Xraw, meta["wavelengths"], n_basis=10, spectrum_norm="mean")
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    args = Namespace(C=a.C, threshold_grid=a.threshold_grid, mock=False)
    feat = {"Fc": F, "subset": list(names), "Cbs": Cbs}         # rulefit_linear: named rules (all 15) + B-spline linear
    print(f"[cold-loto] group={a.group} clients={len(clients)} n={len(y)} pos={y.mean():.3f} "
          f"named={F.shape[1]} bspline={Cbs.shape[1]}", flush=True)

    state = {"group": a.group, "n_clients": len(clients), "pos_frac": round(float(y.mean()), 3), "cells": {}}
    if a.resume and os.path.exists(out):
        state = json.load(open(out))

    def msd(vals, k):
        vs = [v[k] for v in vals if v and v.get(k) is not None]
        return round(float(np.mean(vs)), 4) if vs else None

    KEYS = ("auc", "f1", "recall", "precision", "acc")
    for method in a.methods:
        key = method
        if key in state["cells"]:
            print(f"[{key}] cached, skip", flush=True); continue
        if method == "rb_showwork":
            if a.tune_threshold:
                print("[rb_showwork] skipped under --tune-threshold (hard rules, no probability to threshold)", flush=True)
                continue
            dom.named_subset = MF.MILK_SUBSETS["core4"]
            core4 = MF.MILK_SUBSETS["core4"]
            Fc4 = F[:, [names.index(n) for n in core4]]
            argns = Namespace(client_model=a.client_model, aggregator_model=a.aggregator_model, mock=False,
                              concurrency=a.concurrency, eval_examples=a.eval_examples, rounds=a.rounds,
                              sdaap=False, capture_prompts=20, feat_src="named", hide_values=False,
                              attach_ranges=True)
            res = eval_method("rb_showwork", METHODS["rb_showwork"], dom, Fc4, core4, y, cidx, clients, a.rb_seed, argns)
            cell = {"seeds": [a.rb_seed], "cold": _from_conf(res["cold"]["confusion"]),
                    "rules": res["infed"].get("rules", [])}
            c = cell["cold"]
            print(f"[{key:<20}] COLD f1={c['f1']} rec={c['recall']} prec={c['precision']}", flush=True)
        else:
            runs = [r for r in (cold_classical(method, y, cidx, clients, s, Cbs, feat, dom, args,
                                               tune=a.tune_threshold) for s in a.seeds) if r]
            if a.tune_threshold:
                cell = {"seeds": a.seeds, "tuned": True,
                        "at_0.5": {k: msd([r["at_0.5"] for r in runs], k) for k in KEYS},
                        "tuned": {k: msd([r["tuned"] for r in runs], k) for k in KEYS + ("thr_mean",)}}
                b, t = cell["at_0.5"], cell["tuned"]
                print(f"[{key:<20}] @0.5 f1={b['f1']} rec={b['recall']} | tuned(thr~{t['thr_mean']}) "
                      f"f1={t['f1']} rec={t['recall']} prec={t['precision']}", flush=True)
            else:
                cell = {"seeds": a.seeds, "cold": {k: msd(runs, k) for k in KEYS}, "per_seed": runs}
                c = cell["cold"]
                print(f"[{key:<20}] COLD auc={c['auc']} f1={c['f1']} rec={c['recall']} prec={c['precision']}", flush=True)
        state["cells"][key] = cell
        atomic_write(out, state)

    print(f"\n===== MILK MASTITIS COLD-LOTO — partition by {a.group} ({len(clients)} clients, pos {y.mean():.1%}) =====")
    if a.tune_threshold:
        print(f"{'method':<22}{'@0.5 F1':<10}{'tuned F1':<11}{'dF1':<8}{'@0.5 rec':<11}{'tuned rec':<12}{'thr~':<7}")
        for method in a.methods:
            cell = state["cells"].get(method)
            if not cell or "at_0.5" not in cell:
                continue
            b, t = cell["at_0.5"], cell["tuned"]
            d = round((t["f1"] or 0) - (b["f1"] or 0), 3)
            print(f"{method:<22}{str(b['f1']):<10}{str(t['f1']):<11}{('+' if d >= 0 else '') + str(d):<8}"
                  f"{str(b['recall']):<11}{str(t['recall']):<12}{str(t['thr_mean']):<7}")
        print("\nnote: threshold picked on a VALIDATION slice of the TRAINING clients only (leakage-clean, "
              "asserted disjoint from the held-out client); AUC is threshold-free so unchanged. wrote", out, flush=True)
    else:
        print(f"{'method':<22}{'cold AUC':<11}{'cold F1':<10}{'cold recall':<13}{'cold prec':<11}")
        for method in a.methods:
            c = state["cells"].get(method, {}).get("cold", {})
            if c:
                print(f"{method:<22}{str(c.get('auc')):<11}{str(c.get('f1')):<10}{str(c.get('recall')):<13}{str(c.get('precision')):<11}")
        print("\nnote: mastitis 20% positive -> AUC/F1/recall matter (acc~0.80 = all-healthy floor); "
              "rb_showwork = hard rules (no AUC). wrote", out, flush=True)


if __name__ == "__main__":
    main()
