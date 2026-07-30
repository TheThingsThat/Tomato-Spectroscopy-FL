"""E1 — Does the LLM's CHOICE of complex feature beat other ways of sourcing the same class?

Hold the downstream learner FIXED (RuleFit tree-only and/or dense logistic); vary ONLY the
input feature matrix across a prior-ladder of arms, all matched to K features, same folds/seeds:

  A0_raw    B-spline-10 coefficients (scale-normalized smooth raw)   -> "RuleFit-native" floor
  Rn_random K random pairwise ratios/NDs                              -> null "monkey" floor
  Br_brute  brute-force ~1800 ratios+NDs -> top-K (gate off=naive / on=steelman, transfer-gated)
  L_llm     K LLM-synthesized composites (literature RAG, data-free)  -> literature prior, automated
  E_expert  top-K of the 30 hand-bank indices, re-selected per fold   -> literature prior, human

Every arm re-selects its features per fold on TRAINING trays only (fixes the frozen-CORE Tray1
contamination). The transfer gate (anchors.consistent_features) is an ORTHOGONAL axis: reported
gate off AND on for the AUC arms. Metrics: AUC (RuleFit gives scores) + validation-tuned F1.
Reports in-sample vs cold-LOTO, per-tray (esp. Tray1), the in-sample->cold DROP, and per-arm
diversity (effective rank / mean|corr|) + active-rule count.

    python scripts/run_feature_source_ab.py --mock                    # 0-API smoke (mock LLM composites)
    python scripts/run_feature_source_ab.py --seeds 0 1 2 3 4 --K 6   # full, both learners, gate off+on
    python scripts/run_feature_source_ab.py --llm-artifact 00_eda/sdaap_rag_bactspot.json --seeds 0 1 2 3 4
Output: 00_eda/feature_source_ab.json  (per-cell + mean+/-SD aggregate + printed tables + decision hints)
"""
import argparse
import json
import os
import re
import sys
import time
from argparse import Namespace

import numpy as np
from sklearn.metrics import roc_auc_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_rulefit import make_predictor                               # noqa: E402  (fixed learner)
from run_showwork_eval import _sss, atomic_write                     # noqa: E402

from tomato_fl import bspline_features, data_spectra, features        # noqa: E402
from tomato_fl import pairwise_features as PW                         # noqa: E402
from tomato_fl.evaluation import confusion_metrics                    # noqa: E402
from tomato_fl.sdaap import index_bridge                             # noqa: E402

ARMS = ["A0_raw", "Rn_random", "Br_brute", "L_llm", "L_llm_fair", "E_expert", "E_expert_ablate"]
AUC_ARMS = {"A0_raw", "Br_brute", "L_llm", "L_llm_fair", "E_expert", "E_expert_ablate"}  # gate applies

# the LLM's own disease-specific proposals that exist in the 30-bank — ablated from E_expert to test
# how much of E_expert's edge is INHERITED LLM ideas (fairness panel's paired control)
LLM_PROPOSED_IN_BANK = ["ARI", "CRI", "WBI", "NDWI970"]

# offline stand-in for the fresh bacterial-spot RAG: valid 2-band disease-axis composites
MOCK_LLM_COMPOSITES = [
    {"name": "WaterSoak970", "formula": "(R970-R900)/(R970+R900)"},   # water-soaking
    {"name": "Browning415", "formula": "(R415-R435)/(R415+R435)"},    # pheophytin/browning
    {"name": "PigChlB", "formula": "R800/R635"},                      # pigment ratio (chl-b)
    {"name": "SenescPig", "formula": "(R680-R430)/(R680+R430)"},      # senescence pigment
    {"name": "RedEdgeND", "formula": "(R750-R705)/(R750+R705)"},      # red-edge normalized diff
    {"name": "GreenRed", "formula": "R573/R696"},                     # green/red ratio
    {"name": "BlueGreen", "formula": "R442/R508"},                    # blue/green ratio
    {"name": "CarotBand", "formula": "R510/R550"},                    # carotenoid band ratio
]


def _best_f1_threshold(pv, yv):
    """F1-maximizing threshold on the VALIDATION probabilities (grid). 0.5 if single-class."""
    yv = np.asarray(yv)
    if len(set(yv.tolist())) < 2:
        return 0.5
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.linspace(0.05, 0.95, 91), 3):
        h = (pv > t).astype(int)
        tp = int(((h == 1) & (yv == 1)).sum()); fp = int(((h == 1) & (yv == 0)).sum())
        fn = int(((h == 0) & (yv == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def _auc(y, p):
    try:
        return round(float(roc_auc_score(y, p)), 4) if len(set(np.asarray(y).tolist())) > 1 else None
    except Exception:
        return None


def _f1_at(y, p, t):
    h = (np.asarray(p) > t).astype(int)
    conf = confusion_metrics(h, np.asarray(y))
    tp, fp, fn = conf["tp"], conf["fp"], conf["fn"]
    return round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0


# --------------------------------------------------------------------------- LLM composite compile
def compile_llm_composites(raw_indices, X, wl, F30, names30, new_only=True):
    """LLM formula-string indices -> (M, names, n_dropped).

    new_only=True (default) keeps ONLY the genuinely SYNTHESIZED templated composites (kind='new':
    the 2-band ratios/NDs/differences a tree can't build and that live in the same space brute-force
    enumerates) — the sharpest 'features only the LLM synthesized' arm. It deliberately excludes the
    LLM's picks that merely re-label existing bank features (kind='existing') or the index_bridge
    mechanism-family expansions, which are already represented by E_expert."""
    specs, dropped = index_bridge.finalize_candidates(raw_indices, wl)
    new_specs = [s for s in specs if s.kind == "new"]
    Mnew, new_names, _m = index_bridge.compute_new_columns(new_specs, X, wl)
    cols, names = [], []
    if not new_only:
        for s in specs:
            if s.kind == "existing" and s.feature in names30:
                cols.append(F30[:, names30.index(s.feature)]); names.append(s.name)
    for j, nm in enumerate(new_names):
        cols.append(Mnew[:, j]); names.append(nm)
    M = np.column_stack(cols) if cols else np.zeros((X.shape[0], 0))
    return M, names, len(dropped)


def _slug(name, formula, used):
    m = re.search(r"\(([A-Za-z][A-Za-z0-9_]{1,15})\)", name or "")
    cand = (m.group(1) if m else re.sub(r"[^0-9A-Za-z]+", "_", name or "").strip("_")) or "idx"
    if cand[0].isdigit():
        cand = "L_" + cand
    base = cand
    i = 2
    while cand in used:
        cand = f"{base}{i}"; i += 1
    used.add(cand)
    return cand


def faithful_llm_compile(raw_indices, X, wl):
    """Compute the LLM's proposed formulas FAITHFULLY — including the ratio-of-difference (ARI=
    (R700-R550)/R550), 3-band/coefficient (TCARI) and multiplicative (mrNDVI) forms that the strict
    2-band index_bridge rejects or collapses. SAFE: each formula is charset-whitelisted to arithmetic
    + R<nm> tokens, R<nm> is substituted with the nearest-band value array, and it is evaluated in an
    EMPTY namespace (no builtins) — the whitelist blocks any non-arithmetic content. This is the fair
    L_llm arm: the LLM's actual proposals, correctly computed, as its per-fold candidate bank."""
    wl = np.asarray(wl, float)
    cols, names, bad, used = [], [], 0, set()
    for ri in raw_indices:
        f = str(ri.get("formula") or "")
        for dash in "‐‑‒–—―−":
            f = f.replace(dash, "-")
        f = re.sub(r"\s+", " ", f).strip()
        toks = re.findall(r"R\s*_?\s*(\d{3,4})", f, flags=re.IGNORECASE)
        if not toks:
            bad += 1; continue
        residual = re.sub(r"R\s*_?\s*\d{3,4}", "1", f, flags=re.IGNORECASE)  # R-tokens -> 1
        if not re.match(r"^[0-9+\-*/(). ]+$", residual):                     # residual must be pure arithmetic
            bad += 1; continue
        bands = sorted({float(t) for t in toks})
        ns = {f"b{int(b)}": X[:, features._bi(wl, b)] for b in bands}
        expr = re.sub(r"R\s*_?\s*(\d{3,4})", lambda m: f"b{int(m.group(1))}", f, flags=re.IGNORECASE)
        try:
            col = np.asarray(eval(expr, {"__builtins__": {}}, ns), dtype=float)  # vectorized numpy arithmetic
        except Exception:
            bad += 1; continue
        if col.shape != (X.shape[0],):
            bad += 1; continue
        col = np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0)
        cols.append(col); names.append(_slug(ri.get("name"), f, used))
    M = np.column_stack(cols) if cols else np.zeros((X.shape[0], 0))
    return M, names, bad


# --------------------------------------------------------------------------- per-arm candidate pools
def build_pools(X, wl, y, F30, names30, raw_indices, step, drop=()):
    """Fold-INDEPENDENT candidate materialization (values don't leak; only SELECTION is train-only).

    `drop` removes named candidates from EVERY pool before selection (B7). It generalises the
    hardcoded `E_expert_ablate` arm below into a parameterized ablation, so a single feature can be
    added/removed and re-scored -- e.g. `--drop GreenRed` takes GRR out of the LLM pools.

    Ablate on the DOWNSTREAM feature matrix, holding the novelty gate's candidate set fixed.
    Stage-4 BH-FDR (`discovery/gate.py:209`) runs across the whole candidate set in one shot, so
    adding or removing a candidate there shifts every other candidate's bh_q and can flip
    `promoted` -- that is R92's confirmed bug A, and it is why this drops from the pools rather
    than from the gate.
    """
    Cbs, bn = bspline_features.compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    specs, brute_names = PW.enumerate_pairwise(wl, step=step)
    Mbrute, _ = PW.materialize(specs, X, wl)
    Mllm, llm_names, n_drop = compile_llm_composites(raw_indices, X, wl, F30, names30)     # synth-only (strict)
    Mfair, fair_names, n_bad = faithful_llm_compile(raw_indices, X, wl)                     # faithful full bank
    # E_expert ablated of the LLM's own disease proposals (paired confound control)
    keep_ab = [n for n in names30 if n not in LLM_PROPOSED_IN_BANK]
    Fab = F30[:, [names30.index(n) for n in keep_ab]]
    def _drop(F, names):
        if not drop:
            return F, list(names)
        keep = [i for i, n in enumerate(names) if n not in set(drop)]
        return F[:, keep], [names[i] for i in keep]

    pools = {
        "A0_raw":          (Cbs, list(bn)),
        "Rn_random":       (Mbrute, list(brute_names)),
        "Br_brute":        (Mbrute, list(brute_names)),
        "L_llm":           (Mllm, list(llm_names)),
        "L_llm_fair":      (Mfair, list(fair_names)),
        "E_expert":        (F30, list(names30)),
        "E_expert_ablate": (Fab, list(keep_ab)),
    }
    if drop:
        pools = {k: _drop(F, nm) for k, (F, nm) in pools.items()}
        # record the POST-drop pool contents: an artifact that still advertises an ablated feature
        # misreports the very thing the ablation is measuring.
        llm_names = pools["L_llm"][1]
        fair_names = pools["L_llm_fair"][1]
        brute_names = pools["Br_brute"][1]
    return pools, {"dropped_by_request": list(drop),
                   "pool_widths_after_drop": {k: int(F.shape[1]) for k, (F, _) in pools.items()},
                   "n_brute": len(brute_names), "n_llm": len(llm_names), "llm_dropped": n_drop,
                   "llm_names": list(llm_names), "n_llm_fair": len(fair_names), "llm_fair_names": list(fair_names),
                   "llm_fair_bad": n_bad, "ablated_from_expert": LLM_PROPOSED_IN_BANK}


def select_features(arm, pool_F, pool_names, y, tr_pool, dual_train, K, gate, rng):
    """Return the arm's chosen K feature names, selected on TRAINING rows only."""
    if arm == "Rn_random":
        return PW.select_random(pool_names, K, rng)
    if gate and arm in AUC_ARMS:
        chosen, _n = PW.select_consistent(pool_F, pool_names, y, tr_pool, dual_train, K)
        return chosen
    return PW.select_by_auc(pool_F, pool_names, y, tr_pool, min(K, len(pool_names)))


def _slice(pool_F, pool_names, keep):
    idx = [pool_names.index(n) for n in keep]
    return pool_F[:, idx]


# --------------------------------------------------------------------------- evaluation
def in_sample_auc(learner, pool_F, pool_names, arm, y, cidx, clients, seed, K, gate, args):
    tr = {c: _sss(cidx[c], y, 0.3, seed)[0] for c in clients}
    te = {c: _sss(cidx[c], y, 0.3, seed)[1] for c in clients}
    tr_pool = np.concatenate([tr[c] for c in clients])
    te_pool = np.concatenate([te[c] for c in clients])
    dual = {c: (pool_F[tr[c]], y[tr[c]]) for c in clients if len(set(y[tr[c]].tolist())) == 2}
    keep = select_features(arm, pool_F, pool_names, y, tr_pool, dual, K, gate, np.random.default_rng(seed))
    Xarm = _slice(pool_F, pool_names, keep)
    feat = {"Fc": Xarm, "subset": keep, "Xf": Xarm, "xnames": keep}
    pred = make_predictor(learner, feat, None, args, seed, y, tr, clients)
    if pred is None:
        return None, 0, keep
    return _auc(y[te_pool], pred.proba(te_pool)[:, 1]), int(getattr(pred, "n_active", lambda: 0)()), keep


def cold_loto(learner, pool_F, pool_names, arm, y, cidx, clients, seed, K, gate, args, tune):
    per_tray, probs, ys, n_active = {}, [], [], []
    keep_last = []
    for held in clients:
        others = [c for c in clients if c != held]
        splits = {c: _sss(cidx[c], y, 0.2, seed) for c in others}
        tr = {c: splits[c][0] for c in others}
        val = np.concatenate([splits[c][1] for c in others])
        tr_pool = np.concatenate([tr[c] for c in others])
        hi = cidx[held]
        # leakage guards: fit / validation / held-out test are mutually disjoint
        assert len(np.intersect1d(tr_pool, hi)) == 0 and len(np.intersect1d(val, hi)) == 0
        assert len(np.intersect1d(tr_pool, val)) == 0
        dual = {c: (pool_F[tr[c]], y[tr[c]]) for c in others if len(set(y[tr[c]].tolist())) == 2}
        # deterministic fold offset: hash(str) is per-process salted (audit), so the
        # random null-floor arm was non-reproducible. Index into the sorted client list.
        keep = select_features(arm, pool_F, pool_names, y, tr_pool, dual, K, gate,
                               np.random.default_rng(seed * 100 + sorted(clients).index(held)))
        keep_last = keep
        Xarm = _slice(pool_F, pool_names, keep)
        feat = {"Fc": Xarm, "subset": keep, "Xf": Xarm, "xnames": keep}
        pred = make_predictor(learner, feat, None, args, seed, y, tr, others)
        if pred is None:
            continue
        Ph = pred.proba(hi)
        t = _best_f1_threshold(pred.proba(val)[:, 1], y[val]) if tune else 0.5
        per_tray[held] = {"auc": _auc(y[hi], Ph[:, 1]), "f1": _f1_at(y[hi], Ph[:, 1], t),
                          "acc": round(float((Ph.argmax(1) == y[hi]).mean()), 4), "thr": round(t, 3)}
        probs.append(Ph[:, 1]); ys.append(y[hi]); n_active.append(int(getattr(pred, "n_active", lambda: 0)()))
    if not probs:
        return None
    aucs = [per_tray[t]["auc"] for t in per_tray if per_tray[t]["auc"] is not None]
    ex1 = [per_tray[t]["auc"] for t in per_tray if t != "Tray1" and per_tray[t]["auc"] is not None]
    return {"per_tray": per_tray, "mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "mean_auc_ex_t1": round(float(np.mean(ex1)), 4) if ex1 else None,
            "n_active": round(float(np.mean(n_active)), 1) if n_active else 0.0, "keep": keep_last}


def _msd(xs):
    xs = [x for x in xs if x is not None]
    return {"mean": round(float(np.mean(xs)), 4), "sd": round(float(np.std(xs)), 4), "n": len(xs)} if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--step", type=float, default=18.0, help="brute-force band-grid spacing (nm)")
    ap.add_argument("--learners", nargs="+", default=["rulefit_treeonly", "dense_logistic"],
                    choices=["rulefit_treeonly", "dense_logistic"])
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--gates", nargs="+", type=int, default=[0, 1], choices=[0, 1])
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--threshold-grid", type=int, default=4)
    ap.add_argument("--no-tune", action="store_true", help="score F1 at 0.5 instead of validation-tuned")
    ap.add_argument("--llm-artifact", default=None, help="sdaap_rag JSON with raw_indices for L_llm")
    ap.add_argument("--mock", action="store_true", help="use MOCK_LLM_COMPOSITES for L_llm (0-API)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--drop", nargs="*", default=[],
                    help="feature NAMES to remove from every pool before selection (B7 ablation), "
                         "e.g. --drop GreenRed  (GreenRed == GRR == R573/R696)")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "feature_source_ab.json")
    tune = not a.no_tune
    args = Namespace(C=a.C, threshold_grid=a.threshold_grid, mock=a.mock)

    # --- data + candidate pools ---
    ds = data_spectra.load_dataset(clip_saturation=True)
    X, wl, y = ds.X, ds.wavelengths, ds.y
    F30, names30 = features.compute_feature_matrix(X, wl)
    cidx = ds.client_indices()
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]

    raw_indices = MOCK_LLM_COMPOSITES
    llm_src = "mock"
    if a.llm_artifact and os.path.exists(a.llm_artifact):
        raw_indices = json.load(open(a.llm_artifact, encoding="utf-8")).get("raw_indices", [])
        llm_src = a.llm_artifact
    elif not a.mock:
        print(f"[warn] no --llm-artifact; using MOCK_LLM_COMPOSITES for L_llm (pass --mock to silence)", flush=True)

    pools, pinfo = build_pools(X, wl, y, F30, names30, raw_indices, a.step, drop=tuple(a.drop))
    if a.drop:
        print("ABLATION: dropped %s from every pool" % list(a.drop))
    print(f"[data] clients={clients} n={len(y)} pos={y.mean():.3f} | brute={pinfo['n_brute']} "
          f"L_llm(synth)={pinfo['n_llm']} L_llm_fair={pinfo['n_llm_fair']} (bad {pinfo['llm_fair_bad']}, "
          f"src={llm_src}) K={a.K}", flush=True)
    print(f"[L_llm synth-only] {pinfo['llm_names']}", flush=True)
    print(f"[L_llm_fair full]  {pinfo['llm_fair_names']}  (self-selects {a.K}/fold)", flush=True)
    print(f"[E_expert_ablate removes] {pinfo['ablated_from_expert']}", flush=True)

    state = {"config": vars(a), "pools": pinfo, "cells": {}}
    if a.resume and os.path.exists(out):
        prev = json.load(open(out))
        # A resumed run must not inherit cells computed under a DIFFERENT ablation. `--drop` is not
        # part of the cell key, so without this check `--resume --drop GreenRed` would reuse
        # non-ablated cells inside an artifact claiming the ablation was applied, and the new
        # post-drop `pinfo` would be silently discarded along with the new config.
        prev_drop = list((prev.get("config") or {}).get("drop") or [])
        if prev_drop != list(a.drop):
            raise SystemExit(
                "refusing to resume %s: it was built with --drop %s but this run uses --drop %s. "
                "Resuming would mix ablated and non-ablated cells. Use a different --out."
                % (out, prev_drop or "(none)", list(a.drop) or "(none)"))
        state = prev
        state["config"] = vars(a)          # keep the CURRENT config, not the stale one
        state["pools"] = pinfo             # and the CURRENT post-drop pool contents
        print(f"[resume] {len(state['cells'])} cells", flush=True)

    t0 = time.time()
    for learner in a.learners:
        for gate in a.gates:
            for arm in a.arms:
                if arm == "Rn_random" and gate == 1:
                    continue                                  # null floor has no gated variant
                key = f"{learner}|{arm}|g{gate}"
                if key in state["cells"]:
                    continue
                pool_F, pool_names = pools[arm]
                if pool_F.shape[1] == 0:
                    print(f"[{key}] SKIP (empty pool)", flush=True); continue
                ins, colds, colds_ex1, divs, nacts = [], [], [], [], []
                pt = {c: [] for c in clients}
                for seed in a.seeds:
                    ia, na, ikeep = in_sample_auc(learner, pool_F, pool_names, arm, y, cidx,
                                                  clients, seed, a.K, gate, args)
                    cold = cold_loto(learner, pool_F, pool_names, arm, y, cidx, clients, seed,
                                     a.K, gate, args, tune)
                    ins.append(ia)
                    if cold:
                        colds.append(cold["mean_auc"]); colds_ex1.append(cold["mean_auc_ex_t1"])
                        nacts.append(cold["n_active"])
                        for c in clients:
                            if c in cold["per_tray"]:
                                pt[c].append(cold["per_tray"][c]["auc"])
                        Xk = _slice(pool_F, pool_names, cold["keep"])
                        divs.append((PW.effective_rank(Xk), PW.mean_abs_corr(Xk)))
                cell = {
                    "insample_auc": _msd(ins), "cold_mean_auc": _msd(colds),
                    "cold_mean_ex_t1_auc": _msd(colds_ex1),
                    "cold_per_tray": {c: _msd(pt[c]) for c in clients},
                    "eff_rank": round(float(np.mean([d[0] for d in divs])), 2) if divs else None,
                    "mean_abs_corr": round(float(np.mean([d[1] for d in divs])), 3) if divs else None,
                    "n_active": round(float(np.mean(nacts)), 1) if nacts else None,
                }
                ins_m = cell["insample_auc"]["mean"] if cell["insample_auc"] else None
                cold_m = cell["cold_mean_auc"]["mean"] if cell["cold_mean_auc"] else None
                ex1_m = cell["cold_mean_ex_t1_auc"]["mean"] if cell["cold_mean_ex_t1_auc"] else None
                drop = round(ins_m - cold_m, 3) if (ins_m is not None and cold_m is not None) else None
                cell["drop"] = drop
                t1 = cell["cold_per_tray"].get("Tray1")
                state["cells"][key] = cell
                atomic_write(out, state)
                print(f"[{key:<38}] insample={ins_m} cold(4)={cold_m} cold(ex-T1)={ex1_m} "
                      f"T1={(t1 or {}).get('mean')} effR={cell['eff_rank']} rules={cell['n_active']}", flush=True)

    # --- summary tables ---
    print(f"\n===== E1 FEATURE-SOURCE A/B  (K={a.K}, {len(a.seeds)} seeds, cold=leave-one-tray-out AUC) =====")
    for learner in a.learners:
        print(f"\n#### learner = {learner}")
        print(f"{'arm':<17}{'gate':<6}{'insample':<11}{'cold(4)':<10}{'cold(ex-T1)':<13}{'T1':<9}{'effRank':<9}{'rules':<7}")
        for gate in a.gates:
            for arm in a.arms:
                cell = state["cells"].get(f"{learner}|{arm}|g{gate}")
                if not cell:
                    continue
                im = (cell["insample_auc"] or {}).get("mean")
                cm = (cell["cold_mean_auc"] or {}).get("mean")
                ex = (cell["cold_mean_ex_t1_auc"] or {}).get("mean")
                t1 = (cell["cold_per_tray"].get("Tray1") or {}).get("mean")
                print(f"{arm:<17}{gate:<6}{str(im):<11}{str(cm):<10}{str(ex):<13}"
                      f"{str(t1):<9}{str(cell['eff_rank']):<9}{str(cell['n_active']):<7}")
    print(f"\nwrote {out}  ({time.time()-t0:.0f}s)")
    print("\ndecision hints: L_llm>Br_brute(gate1) esp. Tray1 => LLM prior beats the steelman machine; "
          "L_llm~Br_brute => LLM adds nothing; composites~A0_raw => complex features moot; "
          "Rn_random~others => selection doesn't matter.", flush=True)


if __name__ == "__main__":
    main()
