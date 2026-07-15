"""Per-tray ALE on the tomato CORE features — a correlation-robust, coefficient-free view of the
Tray1 concept inversion, and a model-agnostic effect-curve readout for the deployed rule model.

Three arms (all 0-API):
  per-tray LOGISTIC   ALE per tray of a per-tray logistic  -> validation: slope sign should match
                      sign(per_tray_AUC-0.5) and reproduce detect_inverted_clients' Tray1 flips.
  per-tray RULEFIT    ALE per tray of a per-tray FederatedRuleFit -> the NEW, nonlinear inversion
                      evidence (step effects the coefficient/AUC detectors can't show).
  global  RULEFIT     ALE of the all-trays FederatedRuleFit over the full data -> interpretability
                      effect curves complementing readout() (one learned direction, not an inversion view).

    python scripts/run_ale.py [--bins 8]
Output: 00_eda/ale_curves.json  (+ printed per-feature x per-tray slope-sign tables & cross-check)
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_showwork_eval import atomic_write                              # noqa: E402

from tomato_fl import ale as ALE                                        # noqa: E402
from tomato_fl import rulefit as RF                                     # noqa: E402
from tomato_fl.anchors import per_tray_feature_auc                      # noqa: E402
from tomato_fl.domain import TomatoSpectraDomain                        # noqa: E402
from tomato_fl.evaluation import _core_matrix                          # noqa: E402
from tomato_fl.hybrid_coefficients import (detect_inverted_clients,     # noqa: E402
                                           extract_per_client_coefficients)

_SYM = {1: "+", -1: "-", 0: "."}


def _logit_model(Fc, y, idx):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=0))
    pipe.fit(Fc[idx], y[idx])
    return lambda X: pipe.predict_proba(np.asarray(X, float))[:, 1]


def _rulefit_model(Fc, y, subset, train_idx, clients):
    tree = RF.tree_rules_per_client(Fc, y, subset, train_idx, clients)
    tr = np.concatenate([train_idx[c] for c in clients])
    vocab = RF.assemble_vocabulary([], tree_rules=tree, threshold_grid=4,
                                   F_train=Fc[tr], names=subset, cap=400)
    frf = RF.fit_federated_rulefit(Fc, subset, y, train_idx, clients, vocab)
    return (lambda X: frf.predict_proba(np.asarray(X, float))[:, 1]), frf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "ale_curves.json")

    dom = TomatoSpectraDomain(clip_saturation=True)
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)              # subset = CORE_FEATURES (10)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    trays = [t for t in cidx if len(set(y[cidx[t]].tolist())) == 2]
    print(f"[data] trays={trays} n={len(y)} core={len(subset)} bins={a.bins}", flush=True)

    # per-tray models (the inversion-revealing arms) + global model (the readout arm)
    logit_by = {t: _logit_model(Fc, y, cidx[t]) for t in trays}
    rulefit_by = {t: _rulefit_model(Fc, y, subset, {t: cidx[t]}, [t])[0] for t in trays}
    global_pred, _global_frf = _rulefit_model(Fc, y, subset, {t: cidx[t] for t in trays}, trays)

    # existing detectors, for the cross-check
    coefs, _intr, _gs = extract_per_client_coefficients(Fc, y, cidx, trays, subset)
    det = detect_inverted_clients(coefs, subset)                        # {scores, flagged, consensus_sign, flips}
    auc_by = {t: per_tray_feature_auc(Fc[cidx[t]], y[cidx[t]], subset, subset) for t in trays}

    curves, signs = {}, {"logit": {}, "rulefit": {}}
    for j, f in enumerate(subset):
        curves[f] = {"logit": {}, "rulefit": {}, "global_rulefit": {}}
        for arm, pby in (("logit", logit_by), ("rulefit", rulefit_by)):
            per = ALE.ale_per_group(pby, Fc, groups, j, bins=a.bins)
            signs[arm][f] = {}
            for t in trays:
                e, al = per[t]
                s = ALE.ale_slope_sign(e, al)
                signs[arm][f][t] = s
                curves[f][arm][t] = {"edges": [round(float(x), 5) for x in e],
                                     "ale": [round(float(x), 5) for x in al], "sign": s}
        ge, gal = ALE.ale_1d(global_pred, Fc, j, bins=a.bins)           # global model, full data
        curves[f]["global_rulefit"] = {"edges": [round(float(x), 5) for x in ge],
                                       "ale": [round(float(x), 5) for x in gal]}

    # ---- ALE-based inversion flag: Tray1 slope sign opposite the majority of the other trays ----
    ale_inv = {}
    for f in subset:
        s1 = signs["logit"][f].get("Tray1", 0)
        others = [signs["logit"][f][t] for t in trays if t != "Tray1" and signs["logit"][f][t] != 0]
        maj = int(np.sign(sum(others))) if others else 0
        ale_inv[f] = bool(s1 != 0 and maj != 0 and s1 != maj)

    state = {"trays": trays, "subset": subset, "bins": a.bins, "curves": curves,
             "signs": signs, "ale_inverts_on_tray1": ale_inv,
             "detect_inverted": {"scores": det["scores"], "flagged": det["flagged"],
                                 "tray1_flips": det["flips"].get("Tray1", [])}}
    atomic_write(out, state)

    # ---- printed cross-check ----
    def sign_table(arm):
        print(f"\n=== per-tray ALE slope sign of P(diseased) vs feature  [{arm} arm] ===")
        print(f"{'feature':<20}" + "".join(f"{t:<7}" for t in trays) + " inverts_T1?")
        for f in subset:
            row = f"{f:<20}" + "".join(f"{_SYM[signs[arm][f][t]]:<7}" for t in trays)
            print(row + f" {'YES' if ale_inv[f] else '-'}")

    sign_table("logit")
    sign_table("rulefit")

    print("\n=== cross-check: ALE(logit) inversion vs the existing detectors ===")
    det_flips = set(det["flips"].get("Tray1", []))
    ale_flips = {f for f in subset if ale_inv[f]}
    for f in subset:
        auc_sign = int(np.sign(auc_by["Tray1"][f] - 0.5))
        agree = "OK" if ((f in ale_flips) == (f in det_flips)) else "MISMATCH"
        print(f"  {f:<20} ALE_inv={str(f in ale_flips):<5} coef_inv={str(f in det_flips):<5} "
              f"Tray1_AUC={auc_by['Tray1'][f]:.2f}  [{agree}]")
    print(f"\nALE flags inverted-on-Tray1: {sorted(ale_flips)}")
    print(f"coef detector flags        : {sorted(det_flips)}  (Tray1 score={det['scores'].get('Tray1')})")
    print(f"agreement: {len(ale_flips & det_flips)}/{len(ale_flips | det_flips)} of the union")
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
