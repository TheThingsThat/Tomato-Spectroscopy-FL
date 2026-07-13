"""E2 — Does the LLM SELECT transferable features better than classical importance?

Isolates the feature-selection JUDGMENT from any downstream learner. Three selectors each RANK
the 30 named bank features WITHOUT seeing the held-out tray; we score each ranking against the
held-out tray's TRUE transfer behavior (out-of-sample, so non-circular):

  ground truth (per fold): transfer_score[f] = train_direction[f] * (AUC_held[f] - 0.5)
      > 0  feature separates the held tray IN THE TRAINING DIRECTION (transfers)
      < 0  feature INVERTS on the held tray (e.g. red-edge on Tray1)  -> the concept wall
  selectors:
      LLM       ranks by expected discriminativeness for bacterial spot from NAME+BIOLOGY alone
                (data-free prior; one gpt-oss-120b call, shared across folds)
      reg       |consensus logistic coefficient| on the training trays
      train_auc mean |single-feature AUC-0.5| over the training trays

  metrics: Spearman(selector importance, transfer_score) + precision@K for non-inverting features.
  hypothesis: reg / train_auc reward IN-SAMPLE-important (often inverting) features; the LLM's
  mechanism-based ranking anticipates cross-tray transfer better — sharpest on the Tray1 fold.

    python scripts/run_selection_quality.py --mock       # 0-API (deterministic mock LLM ranking)
    python scripts/run_selection_quality.py --K 8        # live: one data-free LLM ranking call
Output: 00_eda/selection_quality.json
"""
import argparse
import json
import os
import re
import sys
from argparse import Namespace

import numpy as np
from sklearn.metrics import roc_auc_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_showwork_eval import atomic_write                           # noqa: E402

from tomato_fl import data_spectra, features                         # noqa: E402
from tomato_fl.anchors import per_tray_feature_auc                    # noqa: E402
from tomato_fl.hybrid_coefficients import (consensus_coefficients,    # noqa: E402
                                           extract_per_client_coefficients)
from tomato_fl.sdaap.rag import _extract_json                        # noqa: E402


def _spearman(a, b):
    """Spearman rho via Pearson on ranks (no scipy dependency)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 3)


def llm_rank_features(names, meanings, llm, mock=False):
    """Data-free ranking of features by expected usefulness for bacterial spot. Returns
    {feature: importance} with importance = (N - rank) so higher = more useful (rank 0 best)."""
    if mock or llm is None:
        # deterministic stand-in: disease-specific pigment/water axes first, then the rest
        pref = ["ARI", "NDWI970", "SIPI", "NPCI", "PSSRb", "NPQI", "CRI", "PRI",
                "water970_depth", "WBI", "nir_ratio_930_860", "CTR2", "NDRE"]
        order = [n for n in pref if n in names] + [n for n in names if n not in pref]
        return {n: len(names) - i for i, n in enumerate(order)}, order
    lines = "\n".join(f"- {n}: {meanings.get(n, '')}" for n in names)
    prompt = (
        "You are a plant-spectroscopy expert. The task is detecting BACTERIAL SPOT of tomato "
        "(Xanthomonas perforans) on seedling leaves from 380-1021 nm VIS/NIR reflectance. Below are "
        "candidate spectral features with their meanings. Rank them from MOST to LEAST useful for "
        "distinguishing diseased from healthy leaves, reasoning ONLY from the disease biology "
        "(water-soaking, pheophytin browning, carotenoid/anthocyanin defense pigments) and each "
        "feature's meaning. Do NOT assume any dataset statistics.\n\n"
        f"Features:\n{lines}\n\n"
        'Return ONLY JSON: {"ranking": ["<best feature name>", "<next>", ...]} listing every feature '
        "name exactly once, best first.")
    resp = llm.complete(prompt)
    parsed = _extract_json(resp) or {}
    order = [n for n in parsed.get("ranking", []) if n in names]
    order += [n for n in names if n not in order]                    # append any the LLM omitted
    return {n: len(names) - i for i, n in enumerate(order)}, order


def reg_importance(F, names, y, train_idx, clients):
    coefs, _intr, _gs = extract_per_client_coefficients(F, y, train_idx, clients, names)
    if not coefs:
        return {n: 0.0 for n in names}
    sizes = {c: len(train_idx[c]) for c in clients}
    coef, _used = consensus_coefficients(coefs, names, sizes)
    return {n: abs(float(coef[i])) for i, n in enumerate(names)}


def trainauc_importance(F, names, y, dual_train):
    aucs = {t: per_tray_feature_auc(Ft, yt, names, names) for t, (Ft, yt) in dual_train.items()}
    return {n: float(np.mean([abs(aucs[t][n] - 0.5) for t in aucs])) for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8, help="precision@K")
    ap.add_argument("--margin", type=float, default=0.03, help="|AUC-0.5| to count as separable/non-inverting")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "selection_quality.json")

    llm = None
    if not a.mock:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key (~/.navigator_key). Use --mock for an offline run.")
        llm = BlackBoxLLM(provider="navigator", model=a.aggregator_model, max_tokens=512)
        if not a.skip_preflight:
            print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=a.aggregator_model,
                  max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    ds = data_spectra.load_dataset(clip_saturation=True)
    X, wl, y = ds.X, ds.wavelengths, ds.y
    F, names = features.compute_feature_matrix(X, wl)
    meanings = {f.name: f.meaning for f in features.FEATURE_SPECS}
    cidx = ds.client_indices()
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]

    # data-free LLM ranking (shared across folds)
    llm_imp, llm_order = llm_rank_features(names, meanings, llm, mock=a.mock)
    print(f"[LLM ranking top-8] {llm_order[:8]}", flush=True)

    SELECTORS = ["LLM", "reg", "train_auc"]
    folds = {}
    for held in clients:
        others = [c for c in clients if c != held]
        train_idx = {c: cidx[c] for c in others}
        dual_train = {c: (F[cidx[c]], y[cidx[c]]) for c in others if len(set(y[cidx[c]].tolist())) == 2}
        # ground truth: transfer_score = train_direction * (AUC_held - 0.5)
        held_auc = per_tray_feature_auc(F[cidx[held]], y[cidx[held]], names, names)
        train_auc_by_tray = {t: per_tray_feature_auc(Ft, yt, names, names) for t, (Ft, yt) in dual_train.items()}
        transfer, noninv = {}, {}
        for n in names:
            tsign = np.sign(np.mean([train_auc_by_tray[t][n] - 0.5 for t in train_auc_by_tray]))
            transfer[n] = float(tsign * (held_auc[n] - 0.5))
            noninv[n] = transfer[n] >= a.margin
        imps = {"LLM": llm_imp,
                "reg": reg_importance(F, names, y, train_idx, others),
                "train_auc": trainauc_importance(F, names, y, dual_train)}
        tvec = [transfer[n] for n in names]
        fold = {}
        for sel in SELECTORS:
            ivec = [imps[sel][n] for n in names]
            topK = [n for n in sorted(names, key=lambda k: -imps[sel][k])[:a.K]]
            precK = round(float(np.mean([noninv[n] for n in topK])), 3)
            fold[sel] = {"spearman": _spearman(ivec, tvec), "precision_at_K": precK, "topK": topK}
        fold["_n_noninv"] = int(sum(noninv.values()))
        folds[held] = fold
        print(f"[{held:<6}] " + " | ".join(
            f"{s}: rho={folds[held][s]['spearman']} p@{a.K}={folds[held][s]['precision_at_K']}"
            for s in SELECTORS) + f"  (non-inv feats={fold['_n_noninv']}/{len(names)})", flush=True)

    agg = {s: {"spearman": round(float(np.mean([folds[h][s]["spearman"] for h in folds
                                                if folds[h][s]["spearman"] is not None])), 3),
               "precision_at_K": round(float(np.mean([folds[h][s]["precision_at_K"] for h in folds])), 3)}
           for s in SELECTORS}
    state = {"config": vars(a), "K": a.K, "llm_order": llm_order, "folds": folds, "agg": agg}
    atomic_write(out, state)

    print(f"\n===== E2 SELECTION QUALITY  (mean over {len(clients)} folds; ground truth = held-tray transfer) =====")
    print(f"{'selector':<12}{'mean Spearman':<16}{'mean prec@'+str(a.K):<14}")
    for s in SELECTORS:
        print(f"{s:<12}{str(agg[s]['spearman']):<16}{str(agg[s]['precision_at_K']):<14}")
    t1 = folds.get("Tray1", {})
    if t1:
        print(f"\nTray1 fold (the inversion case): " + " | ".join(
            f"{s} rho={t1[s]['spearman']} p@{a.K}={t1[s]['precision_at_K']}" for s in SELECTORS))
    print("\nhypothesis: LLM Spearman/prec > reg,train_auc (esp. Tray1) => the LLM's biology prior "
          "anticipates transfer better than data-driven weights. wrote", out, flush=True)


if __name__ == "__main__":
    main()
