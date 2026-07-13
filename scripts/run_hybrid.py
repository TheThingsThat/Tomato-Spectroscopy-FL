"""Parameter-Space Hybrid (PSH) — LLM + traditional models, in-fed AND cold-tray (R23).

Clients train local logistics and share only coefficients; a coefficient-sign detector (and, with --llm,
the aggregator LLM) flags the concept-inverted client and picks transfer-safe features; a routed ensemble
(consensus dense for normal, the inverted client's own model for in-fed personalization, transfer-safe
discrete rules for cold) predicts, wrapped in conformal. Compares against pure-consensus, FedAvg-all, and
rules-only. API-free by default; --llm adds the LLM coefficient-analysis + agreement ablation.

Usage:  python scripts/run_hybrid.py --seeds 3            (deterministic)
        python scripts/run_hybrid.py --seeds 3 --llm      (adds the LLM detector/synthesis ablation)
Output: 00_eda/hybrid_psh.json
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit

from tomato_fl.anchors import build_anchor_ruleset, consistent_features
from tomato_fl.conformal import (calibrate, conformal_report, prob_nonconformity_matrix)
from tomato_fl.domain import RandomPartitionDomain, TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix
from tomato_fl.hybrid_coefficients import (build_coef_analysis_prompt, consensus_coefficients,
                                          detect_inverted_clients, extract_per_client_coefficients,
                                          parse_coef_analysis)
from tomato_fl.hybrid_ensemble import PSHEnsemble
from scripts.run_arnab_multiseed import split_for_seed


def atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _sss(idx, y, test_size, rs):
    a, b = next(StratifiedShuffleSplit(1, test_size=test_size, random_state=rs).split(idx, y[idx]))
    return idx[a], idx[b]


def _acc(pred, yt):
    return round(float((pred == yt).mean()), 4)


def build_hybrid(Fc, y, train_idx, clients, subset, llm=None):
    """Extract per-client coefs -> detect inverted -> consensus(excl) + per-client + transfer-safe rules."""
    sizes = {c: len(train_idx[c]) for c in clients}
    coefs, intr, (gm, gs) = extract_per_client_coefficients(Fc, y, train_idx, clients, subset)
    present = list(coefs)                                   # dual-class clients that could fit
    det = detect_inverted_clients(coefs, subset) if len(present) >= 2 else {"flagged": [], "scores": {}, "flips": {}}
    flagged = det["flagged"]
    normal = [c for c in present if c not in flagged]
    # SAFE-feature selection must include the inverter: a feature is transfer-safe only if its direction
    # holds even on the inverted regime, so consistency is checked over ALL present clients (incl. flagged).
    dual_all = {c: (Fc[train_idx[c]], y[train_idx[c]]) for c in present}
    safe = consistent_features(dual_all, subset, subset) if len(present) >= 2 else list(subset)
    # rule THRESHOLDS/directions come from NORMAL trays only (the inverter's direction would corrupt them).
    dual_norm = {c: dual_all[c] for c in normal} or dual_all
    tr_all = np.concatenate([train_idx[c] for c in clients])
    default = 1 if (y[tr_all] == 1).mean() >= 0.5 else 0
    rs = build_anchor_ruleset(safe, dual_norm, dual_norm, subset, default)

    # optional LLM coefficient analysis (ablation): does the LLM agree on the inverted client + safe features?
    llm_out = None
    if llm is not None and len(present) >= 2:
        prompt = build_coef_analysis_prompt(coefs, subset, safe)
        try:
            resp = llm.complete(prompt)
            parsed = parse_coef_analysis(resp, present, subset, subset)
            llm_out = {"inverted": parsed["inverted"], "safe": parsed["safe"],
                       "rules": [r.text() for r in parsed["rules"]], "why": parsed["why"],
                       "empty": not bool(resp)}
        except Exception as e:
            llm_out = {"error": f"{type(e).__name__}: {e}"}

    ccoef, used = consensus_coefficients(coefs, subset, sizes, exclude=flagged)
    cb = float(np.average([intr[c] for c in used], weights=[sizes[c] for c in used]))
    per = {c: (np.array([coefs[c][f] for f in subset]), intr[c]) for c in flagged if c in coefs}
    ens = PSHEnsemble(subset=subset, gmean=gm, gstd=gs, consensus_coef=ccoef, consensus_intercept=cb,
                      transfer_safe_rules=rs, per_client_models=per, flagged=flagged, default_cls=default)
    return ens, {"detector": det, "safe_features": safe, "rules": [r.text() for r in rs.rules],
                 "llm": llm_out, "coefs": coefs}


def infed_cell(Fc, y, cidx, clients, subset, seed, llm=None):
    train_idx, test_idx = split_for_seed(cidx, y, clients, seed)
    fit_i, cal_i = {}, {}
    for c in clients:
        fit_i[c], cal_i[c] = _sss(train_idx[c], y, 0.3, seed + 1)
    ens, meta = build_hybrid(Fc, y, fit_i, clients, subset, llm=llm)
    # FedAvg-all reference (consensus INCLUDING the inverted client)
    sizes = {c: len(fit_i[c]) for c in clients}
    coefs = meta["coefs"]; present = list(coefs)
    from tomato_fl.hybrid_coefficients import extract_per_client_coefficients as _e
    _, intr, _ = _e(Fc, y, fit_i, clients, subset, ens.gmean, ens.gstd)
    all_coef, uall = consensus_coefficients(coefs, subset, sizes, exclude=[])
    all_b = float(np.average([intr[c] for c in uall], weights=[sizes[c] for c in uall]))

    def per_method(fn):
        per = {c: _acc(fn(c), y[test_idx[c]]) for c in clients}
        return per, round(float(np.mean([per[c] for c in clients])), 4)

    hyb, hyb_g = per_method(lambda c: ens.predict_proba_infed(Fc[test_idx[c]], [c] * len(test_idx[c])).argmax(1))
    con, con_g = per_method(lambda c: ens.predict_proba_consensus(Fc[test_idx[c]]).argmax(1))
    rul, rul_g = per_method(lambda c: ens.predict_proba_cold_safe(Fc[test_idx[c]]).argmax(1))
    fa, fa_g = per_method(lambda c: (((Fc[test_idx[c]] - ens.gmean) / ens.gstd) @ all_coef + all_b > 0).astype(int))
    # conformal on the routed hybrid (calibrate on cal folds, score pooled test)
    cal_idx = np.concatenate([cal_i[c] for c in clients]); cal_cl = sum([[c] * len(cal_i[c]) for c in clients], [])
    te_idx = np.concatenate([test_idx[c] for c in clients]); te_cl = sum([[c] * len(test_idx[c]) for c in clients], [])
    cal_N = prob_nonconformity_matrix(ens.predict_proba_infed(Fc[cal_idx], cal_cl))
    te_N = prob_nonconformity_matrix(ens.predict_proba_infed(Fc[te_idx], te_cl))
    rep = conformal_report(cal_N, y[cal_idx], te_N, y[te_idx], alpha=0.1, mondrian=True, scorer_name="prob",
                           hard_pred=ens.predict_proba_infed(Fc[te_idx], te_cl).argmax(1))
    return {"flagged": meta["detector"]["flagged"], "det_scores": meta["detector"]["scores"],
            "safe_features": meta["safe_features"], "rules": meta["rules"], "llm": meta["llm"],
            "hybrid": {"per": hyb, "general": hyb_g}, "consensus": {"per": con, "general": con_g},
            "rules_only": {"per": rul, "general": rul_g}, "fedavg_all": {"per": fa, "general": fa_g},
            "conformal": {k: rep.get(k) for k in ("coverage", "abstain_rate", "selective_acc", "hard_accuracy")}}


def cold_cell(Fc, y, cidx, clients, subset, seed, k_label, llm=None):
    out = {"held": {}}
    for held in clients:
        train = [c for c in clients if c != held]
        train_idx = {c: cidx[c] for c in train}
        cal = {c: _sss(cidx[c], y, 0.3, seed)[1] for c in train}
        ens, meta = build_hybrid(Fc, y, train_idx, clients=train, subset=subset, llm=llm)
        te = cidx[held]
        safe = _acc(ens.predict_proba_cold_safe(Fc[te]).argmax(1), y[te])
        dense = _acc(ens.predict_proba_cold_dense(Fc[te]).argmax(1), y[te])
        # few-label escalation: k labels from the held tray
        rng = np.random.default_rng(seed + 7)
        pos, neg = te[y[te] == 1], te[y[te] == 0]
        rng.shuffle(pos); rng.shuffle(neg)
        lab = np.concatenate([pos[:k_label // 2], neg[:k_label - k_label // 2]])
        rest = np.array([i for i in te if i not in set(lab.tolist())])
        fl_p, fl_tel = ens.route_cold_fewlabel(Fc[lab], y[lab], Fc[rest]) if len(rest) else (np.zeros((0, 2)), {})
        few = _acc(fl_p.argmax(1), y[rest]) if len(rest) else None
        # conformal (safe-rule base) calibrated on training cal folds
        cal_idx = np.concatenate([cal[c] for c in train])
        cal_N = prob_nonconformity_matrix(ens.predict_proba_cold_safe(Fc[cal_idx]))
        te_N = prob_nonconformity_matrix(ens.predict_proba_cold_safe(Fc[te]))
        rep = conformal_report(cal_N, y[cal_idx], te_N, y[te], alpha=0.1, mondrian=True, scorer_name="prob",
                               hard_pred=ens.predict_proba_cold_safe(Fc[te]).argmax(1))
        out["held"][held] = {"flagged": meta["detector"]["flagged"], "safe_rules_acc": safe,
                             "dense_acc": dense, "fewlabel_acc": few, "fewlabel_route": fl_tel,
                             "safe_features": meta["safe_features"], "rules": meta["rules"], "llm": meta["llm"],
                             "conformal": {kk: rep.get(kk) for kk in ("coverage", "abstain_rate", "selective_acc", "hard_accuracy")}}
    for m in ("safe_rules_acc", "dense_acc"):
        out[f"MEAN_{m}"] = round(float(np.mean([out["held"][h][m] for h in out["held"]])), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--partitions", nargs="+", default=["tray", "random"], choices=["tray", "random"])
    ap.add_argument("--protocols", nargs="+", default=["infed", "cold_loto"], choices=["infed", "cold_loto"])
    ap.add_argument("--k-label", type=int, default=10)
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--llm", action="store_true", help="also run the aggregator-LLM coefficient analysis (live)")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda", "hybrid_psh.json")

    llm = None
    if args.llm:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key (needed for --llm).")
        llm = BlackBoxLLM(provider="navigator", model=args.aggregator_model, max_tokens=4096)  # gpt-oss reasons a lot
        print("[preflight]", repr(llm.complete("Reply with exactly: ok")), flush=True)

    tray_dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, tray_groups, ci = _core_matrix(tray_dom)

    state = {"cells": {}, "config": vars(args)}
    if args.resume and os.path.exists(out):
        state = json.load(open(out)); print(f"[resume] {len(state['cells'])} cells", flush=True)

    def partition(part, seed):
        groups = tray_groups if part == "tray" else RandomPartitionDomain(n_clients=args.n_clients, seed=seed).load()[2]
        cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
        clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
        return cidx, clients

    for seed in range(args.seeds):
        for part in args.partitions:
            cidx, clients = partition(part, seed)
            for proto in args.protocols:
                key = f"{proto}_{part}_s{seed}"
                if key in state["cells"]:
                    continue
                t0 = time.time()
                if proto == "infed":
                    cell = infed_cell(Fc, y, cidx, clients, subset, seed, llm=llm)
                else:
                    cell = cold_cell(Fc, y, cidx, clients, subset, seed, args.k_label, llm=llm)
                cell["_dur_s"] = round(time.time() - t0, 2)
                state["cells"][key] = cell
                atomic_write(out, state)
                tag = (f"flagged={cell.get('flagged', [h for h in cell.get('held', {})])}" if proto == "infed"
                       else f"safe={cell.get('MEAN_safe_rules_acc')} dense={cell.get('MEAN_dense_acc')}")
                print(f"[{key}] {tag}", flush=True)

    summarize(state, args)
    print("\nwrote", out, flush=True)


def summarize(state, args):
    c = state["cells"]

    def mean(proto, part, path):
        vals = []
        for k, cell in c.items():
            if k.startswith(f"{proto}_{part}_s"):
                v = cell
                for p in path:
                    v = v.get(p) if isinstance(v, dict) else None
                if isinstance(v, (int, float)):
                    vals.append(v)
        return (round(np.mean(vals), 4), round(np.std(vals), 4), len(vals)) if vals else None

    print("\n=== PSH IN-FED (general acc mean+/-SD) ===", flush=True)
    for part in args.partitions:
        row = {m: mean("infed", part, [m, "general"]) for m in ("hybrid", "consensus", "fedavg_all", "rules_only")}
        t1 = {m: mean("infed", part, [m, "per", "Tray1"]) for m in ("hybrid", "consensus", "fedavg_all", "rules_only")}
        if row["hybrid"]:
            print(f"  [{part}] " + " ".join(f"{m}={row[m][0]:.3f}" for m in row if row[m]), flush=True)
            if t1["hybrid"]:
                print(f"        Tray1: " + " ".join(f"{m}={t1[m][0]:.3f}" for m in t1 if t1[m]), flush=True)
    print("\n=== PSH COLD-LOTO (safe-rules vs dense, per held tray) ===", flush=True)
    for part in args.partitions:
        s = mean("cold_loto", part, ["MEAN_safe_rules_acc"]); d = mean("cold_loto", part, ["MEAN_dense_acc"])
        if s and d:
            print(f"  [{part}] safe_rules={s[0]:.3f}  dense={d[0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
