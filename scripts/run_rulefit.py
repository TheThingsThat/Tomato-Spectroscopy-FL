"""Federated RuleFit vs LLM-vote baseline vs dense ceiling, on the RANDOM partition.

Finding (see plan tidy-singing-sun): the LLM-rule method is stuck ~0.81 because its hypothesis class
is an unweighted vote of a few single-predicate stumps. A federated L1 head over rule ACTIVATIONS
(RuleFit) closes that expressiveness gap to the SAME-feature ceiling — but on named indices even the
dense model caps ~0.85; the ~0.93 signal is LINEAR in the B-spline curve-shape coefficients, which
discretizing into rules destroys. The classical RuleFit form (LINEAR B-spline terms + interpretable
named RULES) recovers it: ~0.93 in-sample, above the 0.90 target, staying interpretable.

Protocols (Zhou homogeneous split, re-drawn per seed):
  in_sample      = 60/20/20 train/cal/test within each random client (Zhou in-sample = our in-fed)
  generalization = leave-one-random-client-out (Zhou held-out client = our cold-LOTO)

Methods:
  rulefit_treeonly  tree(depth-3)+grid rule activations -> federated L1                 [0-API]
  dense_logistic    FedAvg-logistic over the chosen feature basis (same-feature ceiling) [0-API]
  rulefit_linear    [B-spline linear terms | core index tree+grid rules] -> federated L1 [0-API]  (headline)
  rulefit_llm_tree  vocab adds the LLM grounded pool                                     [LLM]
  rulefit_oracle    pooled (non-federated) L1 over the activations (vocab-reachability)   [LLM if pool has LLM]
  baseline_vote     today's minimized RuleSet vote (via eval_method / llm_showwork)      [LLM]

--features {core|all|bspline} sets the basis for the tree/dense/llm arms (rulefit_linear always uses
B-spline linear + core rules). Every cell stores confusion + conformal selective-accuracy.

    python scripts/run_rulefit.py --mock
    python scripts/run_rulefit.py --methods rulefit_treeonly dense_logistic rulefit_linear   # 0-API
    python scripts/run_rulefit.py --seeds 0 1 2 --methods rulefit_linear baseline_vote        # + LLM ref
Output: 00_eda/rulefit_random.json
"""
import argparse
import json
import os
import sys
import time
from argparse import Namespace
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                    # scripts/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (tomato_fl)
from run_showwork_eval import METHODS, atomic_write, eval_method, _sss  # noqa: E402

from tomato_fl import anchors                                          # noqa: E402  (cross-tray transfer gate)
from tomato_fl import bspline_features, conformal as CF, rulefit as RF  # noqa: E402
from tomato_fl.domain import RandomPartitionDomain, SDAAPDomain, TomatoSpectraDomain  # noqa: E402
from tomato_fl.evaluation import _core_matrix, confusion_metrics        # noqa: E402
from tomato_fl.federated_nn import federated_standardizer               # noqa: E402
from tomato_fl.hybrid_coefficients import (consensus_coefficients,      # noqa: E402
                                           extract_per_client_coefficients)
from tomato_fl.hybrid_ensemble import _sigmoid_proba                    # noqa: E402
from tomato_fl.round_loop import RoundConfig                            # noqa: E402

ALL = ["baseline_vote", "rulefit_treeonly", "dense_logistic", "rulefit_linear",
       "rulefit_llm_tree", "rulefit_oracle"]
LLM_METHODS = {"baseline_vote", "rulefit_llm_tree", "rulefit_oracle"}
VOCAB_CAP = 400
EPS = 1e-9


# --------------------------------------------------------------------------- index-based head
@dataclass
class Head:
    """Linear head over a PRECOMPUTED full-dataset matrix M: proba(idx)=sigmoid(M[idx]@coef+b).
    For rulefit_linear the columns are [linear terms | rule activations]; `vocab` aligns to the LAST
    len(vocab) columns so readout() reports the weighted named rules."""
    M: np.ndarray
    coef: np.ndarray
    b: float
    default_cls: int
    vocab: list = None

    def proba(self, idx):
        idx = np.asarray(idx, int)
        if not len(self.coef) or not np.any(np.abs(self.coef) > EPS):
            p = float(self.default_cls)
            return np.tile([1.0 - p, p], (len(idx), 1))
        return _sigmoid_proba(self.M[idx] @ self.coef + self.b)

    def predict(self, idx):
        return self.proba(idx).argmax(axis=1).astype(int)

    def n_active(self):
        return int(np.sum(np.abs(self.coef) > EPS))

    def readout(self, top=10):
        if not self.vocab:
            return []
        rc = self.coef[len(self.coef) - len(self.vocab):]
        out = []
        for j in np.argsort(-np.abs(rc)):
            w = float(rc[j])
            if abs(w) <= EPS:
                break
            cond = " AND ".join(p.text() for p in self.vocab[j].predicates)
            out.append(f"IF {cond} THEN {'diseased' if w > 0 else 'healthy'} (w={w:+.3f})")
            if len(out) >= top:
                break
        return out


def _fed_l1(M, y, train_idx, clients, C):
    """Per-client L1 over the (common-scale) columns of M -> size-weighted consensus (coef, intercept)."""
    keys = list(range(M.shape[1]))
    coefs, intr = {}, {}
    for c in clients:
        idx = train_idx[c]
        if len(idx) == 0 or len(set(y[idx].tolist())) < 2:
            continue
        lr = LogisticRegression(penalty="l1", solver="liblinear", C=C, random_state=0,
                                max_iter=5000).fit(M[idx], y[idx])
        coefs[c] = {k: float(lr.coef_[0][k]) for k in keys}
        intr[c] = float(lr.intercept_[0])
    if not coefs:
        return None, None
    sizes = {c: len(train_idx[c]) for c in clients}
    coef, used = consensus_coefficients(coefs, keys, sizes)
    b = sum(intr[c] * sizes[c] for c in used) / (sum(sizes[c] for c in used) or 1)
    return np.asarray(coef, float), float(b)


def _harvest_cfg(args, seed):
    return RoundConfig(strategy="llm", client_provider="navigator", client_model=args.client_model,
                       aggregator_provider="navigator", aggregator_model=args.aggregator_model,
                       mock=args.mock, concurrency=args.concurrency,
                       eval_examples_per_client=args.eval_examples, seed=seed, show_work=True,
                       client_max_tokens=512, val_frac=0.3, restrict_whitelist=True)


def _index_vocab(method, feat, dom, args, seed, y, train_idx, clients):
    """Vocabulary of rules over the CORE index features (Fc/subset). LLM pool added for llm/oracle."""
    tr_pool = np.concatenate([train_idx[c] for c in clients])
    rule_lists = []
    if method in ("rulefit_llm_tree", "rulefit_oracle"):
        llm = RF.harvest_candidate_rules(dom, _harvest_cfg(args, seed),
                                         include_groups=clients, include_indices=tr_pool)
        rule_lists = list(llm.values())
    tree = RF.tree_rules_per_client(feat["Fc"], y, feat["subset"], train_idx, clients)
    return RF.assemble_vocabulary(rule_lists, tree_rules=tree, threshold_grid=args.threshold_grid,
                                  F_train=feat["Fc"][tr_pool], names=feat["subset"], cap=VOCAB_CAP)


def make_predictor(method, feat, dom, args, seed, y, train_idx, clients):
    tr_pool = np.concatenate([train_idx[c] for c in clients])
    default = 1 if (len(tr_pool) and (y[tr_pool] == 1).mean() >= 0.5) else 0

    if method == "dense_logistic":
        Xf, xnames = feat["Xf"], feat["xnames"]
        coefs, intercepts, (gm, gs) = extract_per_client_coefficients(Xf, y, train_idx, clients, xnames)
        if not coefs:
            return None
        sizes = {c: len(train_idx[c]) for c in clients}
        coef, used = consensus_coefficients(coefs, xnames, sizes)
        b = sum(intercepts[c] * sizes[c] for c in used) / (sum(sizes[c] for c in used) or 1)
        return Head((np.asarray(Xf, float) - gm) / gs, np.asarray(coef, float), float(b), default)

    if method == "rulefit_linear":
        # [ standardized B-spline linear terms | core-index tree+grid rule activations ]
        gm, gs = federated_standardizer(feat["Cbs"], train_idx, clients)
        L = (feat["Cbs"] - gm) / gs
        vocab = _index_vocab("rulefit_treeonly", feat, dom, args, seed, y, train_idx, clients)
        A = RF.build_activation_matrix(feat["Fc"], feat["subset"], vocab)
        M = np.hstack([L, A])
        coef, b = _fed_l1(M, y, train_idx, clients, args.C)
        if coef is None:
            return None
        return Head(M, coef, b, default, vocab=vocab)

    # rule-activation arms over the chosen basis
    vocab = _index_vocab(method, feat, dom, args, seed, y, train_idx, clients)
    A = RF.build_activation_matrix(feat["Xf"], feat["xnames"], vocab)
    if method == "rulefit_oracle":                       # pooled (non-federated) diagnostic
        if len(set(y[tr_pool].tolist())) < 2 or not vocab:
            return Head(A, np.zeros(A.shape[1]), 0.0, default, vocab=vocab)
        lr = LogisticRegression(penalty="l1", solver="liblinear", C=args.C, random_state=0,
                                max_iter=5000).fit(A[tr_pool], y[tr_pool])
        return Head(A, lr.coef_[0], float(lr.intercept_[0]), default, vocab=vocab)
    coef, b = _fed_l1(A, y, train_idx, clients, args.C)
    if coef is None:
        return Head(A, np.zeros(A.shape[1]), 0.0, default, vocab=vocab)
    return Head(A, coef, b, default, vocab=vocab)


# --------------------------------------------------------------------------- scoring
def _conformal(pred, cal_idx, te_idx, y):
    try:
        cal = CF.calibrate(CF.prob_nonconformity_matrix(pred.proba(cal_idx)), y[cal_idx],
                           alpha=0.1, scorer="prob")
        sets = CF.predict_sets(CF.prob_nonconformity_matrix(pred.proba(te_idx)), cal)
        sel = CF.selective_accuracy(sets, y[te_idx])
        return {"selective_acc": sel["selective_acc"], "accept_rate": sel["accept_rate"],
                "abstain_rate": CF.set_size_distribution(sets)["abstain_rate"]}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _score(pred, cal_idx, te_idx, y):
    conf = confusion_metrics(pred.predict(te_idx), y[te_idx])
    out = {"general": conf["accuracy"], "confusion": conf,
           "conformal": _conformal(pred, cal_idx, te_idx, y)}
    if getattr(pred, "vocab", None):
        out["readout"], out["n_active"] = pred.readout(), pred.n_active()
    return out


def _apply_gate(feat, y, train_by_client, args):
    """Restrict the candidate basis (Fc/subset, and Xf/xnames when it tracks it) to cross-tray
    transfer-SAFE survivors — features whose single-feature AUC-sign agrees across the TRAINING trays
    only (leakage-clean; the held-out tray is never in `train_by_client`). Cbs linear backbone unchanged."""
    y = np.asarray(y)
    F, names, subset = feat["F"], feat["names"], feat["subset"]
    dual = {c: (F[idx], y[idx]) for c, idx in train_by_client.items()
            if len(set(y[idx].tolist())) == 2}
    keep = anchors.consistent_features(dual, names, subset, min_margin=args.min_margin,
                                       min_agree=(args.min_agree or None)) if dual else []
    if not keep:
        keep = list(subset)                              # gate kept nothing -> fall back to full candidate set
    Fk = F[:, [names.index(n) for n in keep]]
    g = dict(feat); g["Fc"] = Fk; g["subset"] = keep
    if feat.get("xnames") == subset:                     # Xf tracks the candidate basis (--features core)
        g["Xf"] = Fk; g["xnames"] = keep
    return g


def in_sample_cell(method, feat, dom, args, seed, y, cidx, clients):
    tr, cal, te = {}, {}, {}
    for c in clients:
        tr80, te20 = _sss(cidx[c], y, 0.2, seed)
        tr60, cal20 = _sss(tr80, y, 0.25, seed)          # -> 60/20/20
        tr[c], cal[c], te[c] = tr60, cal20, te20
    if getattr(args, "gate", False):
        feat = _apply_gate(feat, y, tr, args)
    pred = make_predictor(method, feat, dom, args, seed, y, tr, clients)
    if pred is None:
        return {"general": None, "confusion": None}
    return _score(pred, np.concatenate([cal[c] for c in clients]),
                  np.concatenate([te[c] for c in clients]), y)


def generalization_cell(method, feat, dom, args, seed, y, cidx, clients):
    per_held, held_pred, held_y, sels = {}, [], [], []
    for held in clients:
        others = [c for c in clients if c != held]
        tr_g = {c: _sss(cidx[c], y, 0.2, seed)[0] for c in others}
        cal_g = np.concatenate([_sss(cidx[c], y, 0.2, seed)[1] for c in others])
        fold_feat = _apply_gate(feat, y, tr_g, args) if getattr(args, "gate", False) else feat
        pred = make_predictor(method, fold_feat, dom, args, seed, y, tr_g, others)
        if pred is None:
            continue
        te_h = cidx[held]
        per_held[held] = confusion_metrics(pred.predict(te_h), y[te_h])
        held_pred.append(pred.predict(te_h)); held_y.append(y[te_h])
        cf = _conformal(pred, cal_g, te_h, y)
        if cf.get("selective_acc") is not None:
            sels.append(cf["selective_acc"])
    if not per_held:
        return {"general": None, "MEAN_all": None, "confusion": None}
    mean_acc = round(float(np.mean([per_held[h]["accuracy"] for h in per_held])), 4)
    return {"general": mean_acc, "MEAN_all": mean_acc, "held": per_held,
            "confusion": confusion_metrics(np.concatenate(held_pred), np.concatenate(held_y)),
            "conformal": {"selective_acc_mean": round(float(np.mean(sels)), 4) if sels else None}}


# --------------------------------------------------------------------------- driver
def _mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"mean": round(float(np.mean(xs)), 4), "sd": round(float(np.std(xs)), 4),
            "n": len(xs), "seeds": [round(float(x), 4) for x in xs]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+",
                    default=["rulefit_treeonly", "dense_logistic", "rulefit_linear"], choices=ALL)
    ap.add_argument("--features", choices=["core", "all", "bspline"], default="core",
                    help="basis for tree/dense/llm arms (rulefit_linear always uses B-spline linear + core rules)")
    ap.add_argument("--threshold-grid", type=int, default=4)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--domain", choices=["random", "sdaap", "tomato"], default="random",
                    help="'sdaap' = tomato TRAY partition + LLM-proposed SDAAP composite indices; "
                         "'tomato' = same tray partition + base features (the fair base-feature comparison)")
    ap.add_argument("--rag-artifact", default=None, help="SDAAP RAG JSON (default 00_eda/sdaap_rag.json)")
    ap.add_argument("--gate", action="store_true",
                    help="per-fold cross-tray transfer gate on the candidate features (train-trays only, leakage-clean)")
    ap.add_argument("--min-margin", type=float, default=0.05)
    ap.add_argument("--min-agree", type=int, default=0, help="0 = unanimous across the training trays")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    _ed = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "00_eda")
    _tag = {"sdaap": "rulefit_sdaap" + ("_gated" if args.gate else ""),
            "tomato": "rulefit_tomato", "random": "rulefit_random"}[args.domain]
    out = args.out or os.path.join(_ed, _tag + ".json")

    if not args.mock and not args.skip_preflight and any(m in LLM_METHODS for m in args.methods):
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key. Use --mock or run only the 0-API methods.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=args.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    state = {"cells": {}, "config": vars(args)}
    if args.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] {len(state['cells'])} cells done", flush=True)

    for seed in args.seeds:
        if args.domain == "sdaap":
            dom = SDAAPDomain(args.rag_artifact or os.path.join(_ed, "sdaap_rag.json"))
        elif args.domain == "tomato":
            dom = TomatoSpectraDomain()                  # tray partition + base features (fair base comparison)
        else:
            dom = RandomPartitionDomain(n_clients=args.n_clients, seed=seed)
        F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
        Xraw, _yy, _gg, meta = dom.load()
        Cbs, _bn = bspline_features.compute_bspline_matrix(Xraw, meta["wavelengths"], n_basis=10,
                                                           spectrum_norm="mean")
        if args.features == "core":
            Xf, xnames = Fc, list(subset)
        elif args.features == "all":
            Xf, xnames = F, list(names)
        else:
            Xf, xnames = Cbs, list(_bn)
        feat = {"Fc": Fc, "subset": list(subset), "Cbs": Cbs, "Xf": Xf, "xnames": xnames,
                "F": F, "names": list(names)}                   # F/names let the transfer gate see all columns
        cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
        clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]

        for method in args.methods:
            key = f"{method}|{seed}"
            if key in state["cells"]:
                continue
            t0 = time.time()
            try:
                if method == "baseline_vote":
                    argns = Namespace(client_model=args.client_model, aggregator_model=args.aggregator_model,
                                      mock=args.mock, concurrency=args.concurrency,
                                      eval_examples=args.eval_examples, rounds=args.rounds,
                                      sdaap=False, capture_prompts=0, feat_src="indices")
                    res = eval_method("llm_showwork", METHODS["llm_showwork"], dom, Fc, subset,
                                      y, cidx, clients, seed, argns)
                    cell = {"in_sample": {"general": res["infed"]["general"],
                                          "confusion": res["infed"].get("confusion")},
                            "generalization": {"general": res["cold"]["MEAN_all"],
                                               "MEAN_all": res["cold"]["MEAN_all"],
                                               "confusion": res["cold"].get("confusion")}}
                else:
                    cell = {"in_sample": in_sample_cell(method, feat, dom, args, seed, y, cidx, clients),
                            "generalization": generalization_cell(method, feat, dom, args, seed, y, cidx, clients)}
            except Exception as e:
                print(f"[{key}] ERROR {type(e).__name__}: {e} -- leaving for --resume", flush=True)
                continue
            cell["_dur_s"] = round(time.time() - t0, 1)
            state["cells"][key] = cell
            atomic_write(out, state)
            print(f"[{key}] in-sample={cell['in_sample'].get('general')} | "
                  f"generalization={cell['generalization'].get('general')}", flush=True)

    agg = {}
    for method in args.methods:
        cells = [state["cells"].get(f"{method}|{s}") for s in args.seeds]
        cells = [c for c in cells if c]
        if cells:
            agg[method] = {"in_sample": _mean_sd([c["in_sample"].get("general") for c in cells]),
                           "generalization": _mean_sd([c["generalization"].get("general") for c in cells])}
    state["agg"] = agg
    atomic_write(out, state)

    _part = {"random": "RANDOM partition (in-sample / leave-one-random-client-out)",
             "sdaap": f"TRAY partition, SDAAP composite basis{' + gate' if args.gate else ''} (in-fed / cold-LOTO)",
             "tomato": "TRAY partition, base features (in-fed / cold-LOTO)"}[args.domain]
    print(f"\n============ RuleFit — {_part}; mean +/- SD over seeds ============")
    print(f"{'method':<20}{'in-sample':<22}{'generalization':<22}")
    for method in args.methods:
        r = agg.get(method)
        if r and r["in_sample"] and r["generalization"]:
            i, g = r["in_sample"], r["generalization"]
            print(f"{method:<20}{i['mean']:.3f}+/-{i['sd']:.3f}       {g['mean']:.3f}+/-{g['sd']:.3f}")
    print("\nbaseline LLM-vote ~0.81 | dense/rules on indices ~0.85 | dense B-spline ~0.93")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
