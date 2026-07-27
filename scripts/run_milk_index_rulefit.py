"""LLM-COMPOSITE-INDICES -> RuleFit on milk: does an LLM-proposed complex-composite basis (ratios / NDs /
continuum-depths a tree can't invent), fed to RuleFit for threshold-fitting, beat (b) the hand-bank named
features and (c) raw B-spline? Compares three bases per target with AUC + F1@0.5 + F1@validation-tuned.

    python scripts/run_milk_index_rulefit.py --mock --target Fat            # 0-API wiring smoke
    python scripts/run_milk_index_rulefit.py --target Fat --seeds 0         # live (LLM proposes indices)
Output: 00_eda/milk_index_rulefit_<target>.json ; proposed indices cached in 00_eda/milk_index_rag.json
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
from run_rulefit import make_predictor                          # noqa: E402
from run_showwork_eval import _sss, atomic_write                # noqa: E402
from run_milk_cold_loto import _best_f1_threshold               # noqa: E402  (leakage-clean val threshold)

from tomato_fl import bspline_features, milk_features as MF, milk_index_proposer as MIP  # noqa: E402
from tomato_fl.domain import MilkNIRDomain                       # noqa: E402
from tomato_fl.evaluation import _core_matrix, confusion_metrics  # noqa: E402
from tomato_fl.paths import MILK_CSV                       # noqa: E402

BASES = ["composite", "bank", "bspline"]
DEFAULT_OBS = {"Fat": "milk_gradient_showwork.json", "Prot": "milk_gradient_showwork.json",
               "Lact": "milk_gradient_showwork.json", "SCC": "milk_showwork_sweep.json"}


def _f1(tp, fp, fn):
    return round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0


def _cross_week(method, feat, dom, args, y, cidx, clients, seed):
    """Leave-one-week-out; pool held probs (AUC) + hard@0.5 + hard@val-tuned. Threshold tuned on a
    validation slice = 20% of each TRAINING week, never the held-out week."""
    probs, ys, h05, hT, thr = [], [], [], [], []
    for held in clients:
        others = [c for c in clients if c != held]
        splits = {c: _sss(cidx[c], y, 0.2, seed) for c in others}
        tr = {c: splits[c][0] for c in others}
        val = np.concatenate([splits[c][1] for c in others])
        hi = cidx[held]
        pred = make_predictor(method, feat, dom, args, seed, y, tr, others)
        if pred is None:
            continue
        Ph = pred.proba(hi)[:, 1]
        t = _best_f1_threshold(pred.proba(val)[:, 1], y[val])
        probs.append(Ph); ys.append(y[hi]); thr.append(t)
        h05.append((Ph > 0.5).astype(int)); hT.append((Ph > t).astype(int))
    if not probs:
        return None
    p = np.concatenate(probs); yt = np.concatenate(ys)
    auc = round(float(roc_auc_score(yt, p)), 4) if len(set(yt.tolist())) > 1 else None
    c05 = confusion_metrics(np.concatenate(h05), yt); cT = confusion_metrics(np.concatenate(hT), yt)
    return {"auc": auc, "f1_0.5": _f1(c05["tp"], c05["fp"], c05["fn"]),
            "recall_0.5": c05["recall"], "f1_tuned": _f1(cT["tp"], cT["fp"], cT["fn"]),
            "recall_tuned": cT["recall"], "precision_tuned": cT["precision"],
            "thr_mean": round(float(np.mean(thr)), 3)}


def _in_fed(method, feat, dom, args, y, cidx, clients, seed):
    tr, te = {}, {}
    for c in clients:
        tr[c], te[c] = _sss(cidx[c], y, 0.2, seed)
    pred = make_predictor(method, feat, dom, args, seed, y, tr, clients)
    if pred is None:
        return None, None
    te_all = np.concatenate([te[c] for c in clients])
    P = pred.proba(te_all)[:, 1]
    conf = confusion_metrics((P > 0.5).astype(int), y[te_all])
    auc = round(float(roc_auc_score(y[te_all], P)), 4) if len(set(y[te_all].tolist())) > 1 else None
    return {"auc": auc, "f1_0.5": _f1(conf["tp"], conf["fp"], conf["fn"]), "recall_0.5": conf["recall"]}, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=MILK_CSV)
    ap.add_argument("--target", default="Fat", choices=["Fat", "Prot", "Lact", "SCC"])
    ap.add_argument("--target-thresh", type=float, default=None)
    ap.add_argument("--bases", nargs="+", default=BASES, choices=BASES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--threshold-grid", type=int, default=4)
    ap.add_argument("--n-max", type=int, default=8)
    ap.add_argument("--mock", action="store_true", help="mock the LLM proposer (deterministic composite set)")
    ap.add_argument("--force-propose", action="store_true")
    ap.add_argument("--obs-json", default=None, help="show_work JSON for the observation seed (default per target)")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ed = os.path.join(os.path.dirname(_HERE), "00_eda")
    out = a.out or os.path.join(ed, f"milk_index_rulefit_{a.target}.json")
    thr = a.target_thresh if a.target_thresh is not None else (200.0 if a.target == "SCC" else None)

    # ---- 1. observation seed + LLM proposal (cached) ----
    obs_path = os.path.join(ed, a.obs_json or DEFAULT_OBS[a.target])
    seed_bands = MIP.observed_bands_from_showwork(obs_path, target=a.target)
    llm = None
    if not a.mock and not a.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key; use --mock.")
        llm = BlackBoxLLM(provider="navigator", model="gpt-oss-120b", max_tokens=4096)
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model="gpt-oss-120b",
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)
    dicts = MIP.load_or_propose(os.path.join(ed, "milk_index_rag.json"), a.target, seed_bands,
                                llm=llm, mock=a.mock, n_max=a.n_max, force=a.force_propose)
    extra = MF.from_bank(dicts)
    comp_names = [s.name for s in extra]
    print(f"[milk-index] target={a.target} obs_seed={seed_bands or '(none)'} "
          f"proposed {len(comp_names)} composites: {comp_names}", flush=True)

    # ---- 2. one domain with the composites appended; slice each basis from the full matrix ----
    dom = MilkNIRDomain(a.csv, group="SET", feature_mode="named", target=a.target, target_thresh=thr,
                        extra_specs=extra)
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    Xraw, _y, _g, meta = dom.load()
    Cbs, bn = bspline_features.compute_bspline_matrix(Xraw, meta["wavelengths"], n_basis=10, spectrum_norm="mean")
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    args = Namespace(C=a.C, threshold_grid=a.threshold_grid, mock=False)
    bank_names = list(MF.FEATURE_NAMES)

    def basis_feat(basis):
        if basis == "bspline":
            return {"Fc": Cbs, "subset": list(bn), "Cbs": Cbs, "Xf": Cbs, "xnames": list(bn)}
        nm = comp_names if basis == "composite" else bank_names
        Fb = F[:, [names.index(n) for n in nm]]
        return {"Fc": Fb, "subset": list(nm), "Cbs": Cbs, "Xf": Fb, "xnames": list(nm)}

    def methods_for(basis):
        return ["dense_bspline"] if basis == "bspline" else ["rulefit_linear", "rulefit_treeonly", "dense_named"]

    print(f"[milk-index] target>{dom.target_thresh_val:.3g} pos={y.mean():.3f} weeks={len(clients)}", flush=True)
    state = {"target": a.target, "thresh": dom.target_thresh_val, "pos_frac": round(float(y.mean()), 3),
             "obs_seed": seed_bands, "composites": dicts, "cells": {}, "readout": {}}

    for basis in a.bases:
        feat = basis_feat(basis)
        for method in methods_for(basis):
            m = "dense_logistic" if method.startswith("dense") else method
            infs, crs, readout = [], [], None
            for s in a.seeds:
                inf, pred = _in_fed(m, feat, dom, args, y, cidx, clients, s)
                infs.append(inf)
                if readout is None and getattr(pred, "vocab", None):
                    readout = pred.readout(top=8)
                crs.append(_cross_week(m, feat, dom, args, y, cidx, clients, s))
            def mean(key, rows):
                v = [r[key] for r in rows if r and r.get(key) is not None]
                return round(float(np.mean(v)), 4) if v else None
            cell = {"basis": basis, "n_feat": len(feat["subset"]),
                    "in_fed": {k: mean(k, infs) for k in ("auc", "f1_0.5", "recall_0.5")},
                    "cross": {k: mean(k, crs) for k in ("auc", "f1_0.5", "recall_0.5", "f1_tuned",
                                                        "recall_tuned", "precision_tuned", "thr_mean")}}
            key = f"{basis}|{method}"
            state["cells"][key] = cell
            if readout:
                state["readout"][key] = readout
            atomic_write(out, state)
            i, c = cell["in_fed"], cell["cross"]
            print(f"[{key:<26}] IN-FED auc={i['auc']} f1={i['f1_0.5']} | CROSS auc={c['auc']} "
                  f"f1@.5={c['f1_0.5']} f1@tuned={c['f1_tuned']} (thr~{c['thr_mean']})", flush=True)

    print(f"\n===== MILK LLM-COMPOSITE RuleFit — target {a.target}>{dom.target_thresh_val:.3g} "
          f"(pos {y.mean():.1%}) =====")
    print(f"{'basis|method':<26}{'#f':<4}{'cross AUC':<11}{'cross F1@.5':<12}{'cross F1@tuned':<15}")
    for key, c in state["cells"].items():
        cc = c["cross"]
        print(f"{key:<26}{c['n_feat']:<4}{str(cc['auc']):<11}{str(cc['f1_0.5']):<12}{str(cc['f1_tuned']):<15}")
    rl = state["readout"].get("composite|rulefit_linear")
    if rl:
        print("\ncomposite rulefit_linear rules (LLM picked the axis, RuleFit set the threshold):")
        for r in rl:
            print("   ", r)
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
