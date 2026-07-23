"""Few-shot-label recovery CURVE under concept shift (held-out Tray1 inversion).

Feed k labeled examples FROM the held-out concept-inverted tray to each method and measure recovery
on the REMAINING held-tray points. Answers the open question: does in-context few-shot from the TARGET
regime let the LLM override its wrong prior — and does it beat the classical local-logistic router that
already recovers Tray1 to ~0.83 at k=5 (R52: the plain local logistic recovers — 0.754@k2, 0.826@k5,
0.827±0.060@k10; the PSH router is fragile at 0.687±0.159@k10)?

Arms (given the SAME k demos + scored on the SAME remaining held-tray points per (k,seed)):
  global       FedAvg-consensus logistic trained on the OTHER trays (label-free; ~chance on Tray1)   [0-API]
  local_logit  LogisticRegression fit on the k held-tray labels (globally standardized)              [0-API]
  psh_router   local fit -> coefficient-sign inversion vs consensus -> route local if inverted (R23) [0-API]
  llm_icl      gpt-oss-120b in-context: k (features=>label) demos, classify the rest (may be counter-
               intuitive; instructed to TRUST THE EXAMPLES over vegetation-index priors)             [LLM]
k sweep: 0, 2, 5, 10, 20. Classical: all 4 dual-class trays x N seeds. LLM: Tray1 (the wall) x 3 seeds.

    python scripts/run_fewshot_curve.py --mock                     # 0-API smoke (llm_icl -> global stub)
    python scripts/run_fewshot_curve.py --seeds 0 1 2 3 4          # live
Output: 00_eda/fewshot_curve.json
"""
import argparse
import json
import os
import re
import sys
import time
from argparse import Namespace

import numpy as np
from sklearn.linear_model import LogisticRegression

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_showwork_eval import atomic_write                          # noqa: E402

from tomato_fl import data_spectra, features                        # noqa: E402
from tomato_fl.evaluation import confusion_metrics                  # noqa: E402
from tomato_fl.hybrid_coefficients import (consensus_coefficients,  # noqa: E402
                                           extract_per_client_coefficients)

METHODS = ["global", "local_logit", "psh_router", "llm_icl"]
K_VALUES = [0, 2, 5, 10, 20]
VERB = {0: "healthy", 1: "diseased"}


def _msd(xs):
    xs = [x for x in xs if x is not None]
    return {"mean": round(float(np.mean(xs)), 4), "sd": round(float(np.std(xs)), 4), "n": len(xs)} if xs else None


def _acc(pred, yt):
    return round(float((np.asarray(pred) == np.asarray(yt)).mean()), 4)


# --------------------------------------------------------------------------- consensus (global) model
def build_consensus(Fc, y, cidx, train_trays, subset):
    train_idx = {t: cidx[t] for t in train_trays}
    coefs, intr, (gm, gs) = extract_per_client_coefficients(Fc, y, train_idx, train_trays, subset)
    sizes = {t: len(cidx[t]) for t in train_trays}
    cons_coef, used = consensus_coefficients(coefs, subset, sizes)
    cons_b = sum(intr[t] * sizes[t] for t in used) / (sum(sizes[t] for t in used) or 1)
    return gm, gs, np.asarray(cons_coef, float), float(cons_b)


def _dense_pred(Fc_rows, gm, gs, coef, b):
    return (((np.asarray(Fc_rows, float) - gm) / gs) @ coef + b > 0).astype(int)


def _inversion_score(local_coef, cons_coef):
    """Magnitude-weighted coefficient-sign disagreement vs consensus (== PSHEnsemble._is_inverted_vs_consensus)."""
    num = den = 0.0
    for i in range(len(cons_coef)):
        w = abs(cons_coef[i]) * abs(local_coef[i])
        den += w
        if w > 0 and np.sign(local_coef[i]) != np.sign(cons_coef[i]):
            num += w
    return (num / den) if den > 0 else 0.0


# --------------------------------------------------------------------------- LLM in-context classifier
def _row_str(Fc_row, subset):
    return features.render_features({n: float(v) for n, v in zip(subset, Fc_row)}, sigfigs=3, only=subset)


def _icl_prompt(demo_rows, demo_y, chunk_rows, subset):
    head = ("You classify tomato seedling leaves as healthy or diseased from named spectral index values. "
            "For THIS batch of plants the healthy/diseased pattern may be COUNTERINTUITIVE and even opposite "
            "to textbook vegetation indices, so infer the rule ONLY from the labeled examples below and TRUST "
            "THE EXAMPLES over general knowledge.\n\n")
    if len(demo_rows):
        head += "LABELED EXAMPLES:\n" + "\n".join(
            f"- {_row_str(r, subset)} => {VERB[int(l)]}" for r, l in zip(demo_rows, demo_y)) + "\n\n"
    else:
        head += "(no labeled examples — classify from the values.)\n\n"
    body = ("Classify each sample. Output EXACTLY one line per sample as '<number>: healthy' or "
            "'<number>: diseased', nothing else.\n"
            + "\n".join(f"{i + 1}. {_row_str(r, subset)}" for i, r in enumerate(chunk_rows)))
    return head + body


def _parse_labels(text, n):
    out = {}
    for m in re.finditer(r"(\d+)\s*[:.)-]\s*(healthy|diseased)", str(text or ""), flags=re.IGNORECASE):
        j = int(m.group(1)) - 1
        if 0 <= j < n:
            out[j] = 1 if m.group(2).lower() == "diseased" else 0
    return out


def llm_icl_predict(Fc, subset, demo_idx, test_idx, y, llm, chunk=12):
    demo_rows, demo_y = Fc[demo_idx], y[demo_idx]
    preds = np.zeros(len(test_idx), dtype=int)
    for s in range(0, len(test_idx), chunk):
        sub = test_idx[s:s + chunk]
        prompt = _icl_prompt(demo_rows, demo_y, Fc[sub], subset)
        got = _parse_labels(llm.complete(prompt), len(sub))
        for j in range(len(sub)):
            preds[s + j] = got.get(j, 0)          # default healthy (majority-safe) if unparsed
    return preds


# --------------------------------------------------------------------------- one (method, tray, k, seed) cell
def eval_cell(method, Fc, y, cidx, held, train_trays, subset, k, seed, cons, llm, mock):
    gm, gs, cons_coef, cons_b = cons
    held_idx = cidx[held]
    rng = np.random.default_rng(seed * 1000 + k)
    demo = data_spectra.balanced_sample(held_idx, y, k, rng) if k > 0 else np.array([], int)
    test = np.array([i for i in held_idx if i not in set(demo.tolist())], int)
    if len(test) == 0:
        return None
    if method == "global" or (k == 0 and method in ("local_logit", "psh_router")):
        pred = _dense_pred(Fc[test], gm, gs, cons_coef, cons_b)
    elif method in ("local_logit", "psh_router"):
        if len(set(y[demo].tolist())) < 2:
            pred = _dense_pred(Fc[test], gm, gs, cons_coef, cons_b)          # can't fit local -> global
        else:
            lr = LogisticRegression(max_iter=5000).fit((Fc[demo] - gm) / gs, y[demo])
            local_pred = lr.predict((Fc[test] - gm) / gs).astype(int)
            if method == "local_logit":
                pred = local_pred
            else:                                                            # psh_router: gate on inversion
                inverted = _inversion_score(lr.coef_[0], cons_coef) > 0.35
                pred = local_pred if inverted else _dense_pred(Fc[test], gm, gs, cons_coef, cons_b)
    elif method == "llm_icl":
        if mock:
            pred = _dense_pred(Fc[test], gm, gs, cons_coef, cons_b)          # smoke stub (0-API)
        else:
            pred = llm_icl_predict(Fc, subset, demo, test, y, llm)
    else:
        return None
    conf = confusion_metrics(pred, y[test])
    return {"acc": _acc(pred, y[test]), "n_test": len(test), "k_actual": len(demo),
            "recall": conf["recall"], "specificity": conf["specificity"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--llm-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ks", type=int, nargs="+", default=K_VALUES)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--llm-trays", nargs="+", default=["Tray1"])
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "fewshot_curve.json")

    llm = None
    if "llm_icl" in a.methods and not a.mock:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key (~/.navigator_key). Use --mock or drop llm_icl.")
        llm = BlackBoxLLM(provider="navigator", model=a.aggregator_model, max_tokens=2048)
        if not a.skip_preflight:
            print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=a.aggregator_model,
                  max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    ds = data_spectra.load_dataset(clip_saturation=True)
    Fc_all, names = features.compute_feature_matrix(ds.X, ds.wavelengths)
    subset = list(features.CORE_FEATURES)
    ci = [names.index(n) for n in subset]
    Fc, y = Fc_all[:, ci], ds.y
    cidx = ds.client_indices()
    trays = [t for t in sorted(cidx) if len(set(y[cidx[t]].tolist())) == 2]
    print(f"[data] trays={trays} n={len(y)} core={len(subset)} ks={a.ks}", flush=True)

    state = {"config": vars(a), "subset": subset, "cells": {}}
    if a.resume and os.path.exists(out):
        state = json.load(open(out)); print(f"[resume] {len(state['cells'])} cells", flush=True)

    t0 = time.time()
    for held in trays:
        train_trays = [t for t in trays if t != held]
        cons = build_consensus(Fc, y, cidx, train_trays, subset)
        for method in a.methods:
            seeds = a.llm_seeds if method == "llm_icl" else a.seeds
            tray_ok = (held in a.llm_trays) if method == "llm_icl" else True   # LLM: only requested trays
            if not tray_ok:
                continue
            for k in a.ks:
                key = f"{method}|{held}|k{k}"
                if key in state["cells"]:
                    continue
                runs = []
                for seed in seeds:
                    r = eval_cell(method, Fc, y, cidx, held, train_trays, subset, k, seed, cons, llm, a.mock)
                    if r:
                        runs.append(r)
                if not runs:
                    continue
                cell = {"acc": _msd([r["acc"] for r in runs]), "recall": _msd([r["recall"] for r in runs]),
                        "specificity": _msd([r["specificity"] for r in runs]),
                        "n_test": runs[0]["n_test"], "seeds": seeds, "per_seed_acc": [r["acc"] for r in runs]}
                state["cells"][key] = cell
                atomic_write(out, state)
                m = cell["acc"]
                print(f"[{key:<26}] acc={m['mean']}±{m['sd']} (rec={cell['recall']['mean']} "
                      f"spec={cell['specificity']['mean']}, n_test={cell['n_test']})", flush=True)

    # ---- curve tables ----
    def curve(tray, methods):
        print(f"\n===== FEW-SHOT RECOVERY CURVE — held {tray} (acc, mean over seeds) =====")
        print(f"{'k':<5}" + "".join(f"{mm:<14}" for mm in methods))
        for k in a.ks:
            row = f"{k:<5}"
            for mm in methods:
                c = state["cells"].get(f"{mm}|{tray}|k{k}")
                row += f"{(c['acc']['mean'] if c else '—'):<14}" if c else f"{'—':<14}"
            print(row)

    curve("Tray1", [m for m in a.methods])
    for t in [t for t in trays if t != "Tray1"]:
        curve(t, [m for m in a.methods if m != "llm_icl"])
    print(f"\nAnchor (R52): local_logit few-label RECOVERS Tray1 → 0.754 (k=2), 0.826 (k=5), 0.827±0.060 (k=10); "
          f"PSH router FRAGILE (0.687±0.159 @k=10); llm_icl NEVER recovers (~0.48-0.57, 0.500±0.000 all-healthy @k=20). "
          f"Old PSH 0.785 (R23) STALE. Label-free floor ≈ 0.51–0.54.")
    print(f"wrote {out}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
