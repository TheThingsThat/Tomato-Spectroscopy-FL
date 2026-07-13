"""Single-seed eval of the newly-changed aggregators, cold-LOTO (mean of 4 trays) + in-fed, tray partition.

Three methods:
  1. verification  — baseline reasoningbank PROPOSES -> logistic coefficients VERIFY (cold uses transfer_safe
     rules; in-fed uses the accuracy+consistent 'infed' set). Reports unverified vs verified.
  2. llm_showwork  — the pure `llm` aggregator with the SHOW-YOUR-WORK client prompt (512 tok).
  3. rb_showwork   — reasoningbank with the SHOW-YOUR-WORK client prompt (512 tok).

Metrics: general accuracy (in-fed = mean per-tray test; cold = MEAN over the 4 held trays) + Tray1.

Usage:  python scripts/run_showwork_eval.py            (live)
        python scripts/run_showwork_eval.py --mock     (0-API smoke)
Output: 00_eda/showwork_eval.json
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from tomato_fl.domain import SDAAPDomain, TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix, confusion_metrics
from tomato_fl.hybrid_coefficients import extract_per_client_coefficients
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rule_verification import verify_rules
from tomato_fl.rules import RuleSet

METHODS = {
    "verification": {"strategy": "reasoningbank", "show_work": False, "verify": True, "ctok": 128},
    "llm_showwork": {"strategy": "llm", "show_work": True, "verify": False, "ctok": 512},
    "rb_showwork": {"strategy": "reasoningbank", "show_work": True, "verify": False, "ctok": 512},
    # SDAAP central-server bootstrap: literature-grounded, transfer-gated CoT anchors.
    # Needs --rag-artifact (produced by scripts/run_sdaap_bootstrap.py) -> SDAAPDomain.
    "sdaap": {"strategy": "reasoningbank", "show_work": True, "verify": False, "ctok": 512, "sdaap": True},
    # PLACEBO control: strip ALL feature info from the client prompt (no leaf values, no feature menu) —
    # ask only for reasoning + a diagnosis. Measures the "no-data floor" vs llm_showwork.
    "llm_nofeat": {"strategy": "llm", "show_work": True, "verify": False, "ctok": 512, "mask": True},
}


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


def propose(dom, Fc, subset, y, train_idx, clients, mcfg, seed, args):
    fit_pool = np.concatenate([train_idx[c] for c in clients])
    default = 1 if (y[fit_pool] == 1).mean() >= 0.5 else 0
    cfg = RoundConfig(strategy=mcfg["strategy"], client_provider="navigator", client_model=args.client_model,
                      aggregator_provider="navigator", aggregator_model=args.aggregator_model, mock=args.mock,
                      concurrency=args.concurrency, eval_examples_per_client=args.eval_examples,
                      max_rounds=args.rounds, seed=seed, fed_mode="mean",
                      show_work=mcfg["show_work"], client_max_tokens=mcfg["ctok"],
                      sdaap_bootstrap=(mcfg.get("sdaap", False) or args.sdaap),
                      capture_prompts=getattr(args, "capture_prompts", 0),
                      mask_features=mcfg.get("mask", False),
                      restrict_whitelist=(getattr(args, "feat_src", "indices") != "indices"),
                      hide_values=getattr(args, "hide_values", False),
                      attach_ranges=getattr(args, "attach_ranges", False))
    res = run_insight_refinement(dom, cfg, include_groups=clients, include_indices=fit_pool)
    rules = [i.rule for i in res.best_selected]
    out = {"all": rules, "default": default, "prompts": list(getattr(res, "prompts", []) or [])}
    if mcfg["verify"]:
        coefs, _b, _s = extract_per_client_coefficients(Fc, y, train_idx, clients, subset)
        out["ver"] = verify_rules(rules, coefs, subset) if coefs else {"transfer_safe": [], "infed": rules, "reports": []}
    return out


def eval_method(name, mcfg, dom, Fc, subset, y, cidx, clients, seed, args):
    # ---- IN-FED: 80/20 per tray, fit on pooled train, score each tray's test ----
    tr, te = {}, {}
    for c in clients:
        tr[c], te[c] = _sss(cidx[c], y, 0.2, seed)
    pv = propose(dom, Fc, subset, y, tr, clients, mcfg, seed, args)
    rs_all = RuleSet(pv["all"], pv["default"])
    rs_infed = RuleSet(pv["ver"]["infed"], pv["default"]) if mcfg["verify"] else rs_all
    def per(rs):
        p = {c: _acc(rs.predict(Fc[te[c]], subset), y[te[c]]) for c in clients}
        return p, round(float(np.mean(list(p.values()))), 4)
    def conf(rs):
        # TP/FP/TN/FN from the SAME predictions scored above -> pooled + per-tray (positive=diseased)
        preds = {c: rs.predict(Fc[te[c]], subset) for c in clients}
        pooled = confusion_metrics(np.concatenate([preds[c] for c in clients]),
                                   np.concatenate([y[te[c]] for c in clients]))
        pooled["per_tray"] = {c: confusion_metrics(preds[c], y[te[c]]) for c in clients}
        return pooled
    infed = {}
    if mcfg["verify"]:
        up, ug = per(rs_all); vp, vg = per(rs_infed)
        infed = {"unverified": {"per": up, "general": ug, "confusion": conf(rs_all)},
                 "verified": {"per": vp, "general": vg, "confusion": conf(rs_infed)},
                 "verdicts": pv["ver"]["reports"], "n_all": len(pv["all"]), "n_infed": len(pv["ver"]["infed"])}
    else:
        p, g = per(rs_all)
        infed = {"per": p, "general": g, "rules": [r.text() for r in pv["all"]], "confusion": conf(rs_all)}

    # ---- COLD-LOTO: hold each tray out, train on the others, score the whole held tray. MEAN over 4. ----
    cold = {"held": {}}
    cold_pred, cold_y, safe_pred, safe_y = [], [], [], []
    for held in clients:
        others = [c for c in clients if c != held]
        pv2 = propose(dom, Fc, subset, y, {c: cidx[c] for c in others}, others, mcfg, seed, args)
        rs_a = RuleSet(pv2["all"], pv2["default"])
        te_h = cidx[held]
        pred_h = rs_a.predict(Fc[te_h], subset)
        rec = {"all_acc": _acc(pred_h, y[te_h]), "n_all": len(pv2["all"]),
               "confusion": confusion_metrics(pred_h, y[te_h])}
        cold_pred.append(pred_h); cold_y.append(y[te_h])
        if mcfg["verify"]:
            rs_safe = RuleSet(pv2["ver"]["transfer_safe"], pv2["default"])   # COLD -> transfer_safe only
            pred_s = rs_safe.predict(Fc[te_h], subset)
            rec["verified_safe_acc"] = _acc(pred_s, y[te_h])
            rec["n_safe"] = len(pv2["ver"]["transfer_safe"])
            rec["verdicts"] = pv2["ver"]["reports"]
            rec["confusion_safe"] = confusion_metrics(pred_s, y[te_h])
            safe_pred.append(pred_s); safe_y.append(y[te_h])
        cold["held"][held] = rec
    cold["MEAN_all"] = round(float(np.mean([cold["held"][h]["all_acc"] for h in clients])), 4)
    cold["confusion"] = confusion_metrics(np.concatenate(cold_pred), np.concatenate(cold_y))   # pooled over held trays
    if mcfg["verify"]:
        cold["MEAN_verified_safe"] = round(float(np.mean([cold["held"][h]["verified_safe_acc"] for h in clients])), 4)
        cold["confusion_safe"] = confusion_metrics(np.concatenate(safe_pred), np.concatenate(safe_y))
    return {"infed": infed, "cold": cold, "_prompts": pv.get("prompts", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--rag-artifact", default=None,
                    help="path to sdaap_rag.json (for the 'sdaap' method); defaults to <out-dir>/sdaap_rag.json")
    ap.add_argument("--need", default=None,
                    help="recorded for provenance only; the 'sdaap' method consumes the prebuilt "
                         "RAG artifact (run scripts/run_sdaap_bootstrap.py to produce it)")
    ap.add_argument("--sdaap", action="store_true",
                    help="run the SELECTED methods on the SDAAPDomain with sdaap_bootstrap=True "
                         "(literature-gated CoT anchors) instead of their static-PRI worked example "
                         "— the A/B 'B' arm; reuses the RAG artifact from --rag-artifact")
    ap.add_argument("--capture-prompts", type=int, default=20,
                    help="record up to N client prompt/response samples per cell to <out>.prompts.json. "
                         "ON by default (20) — always keep the prompt record; pass 0 to disable.")
    ap.add_argument("--feat-src", choices=["indices", "bspline", "both"], default="indices",
                    help="feature basis SHOWN to the LLM (A/B axis): 'indices' = the CORE index subset "
                         "(default, = the existing arm); 'bspline' = the B-spline coefficients; 'both' = "
                         "indices + B-spline. Non-'indices' arms run on a FeatureSourceDomain and gate the "
                         "cited-rule whitelist to the shown subset. Not compatible with --sdaap.")
    ap.add_argument("--bspline-n", type=int, default=12,
                    help="number of B-spline coefficients for --feat-src bspline/both (default 12)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.feat_src != "indices":
        # the SDAAP path selects its OWN (index) feature basis, incompatible with a feature-source arm.
        if args.sdaap:
            sys.exit("--feat-src (bspline/both) and --sdaap select different feature bases; pick one.")
        if "sdaap" in args.methods:      # the 'sdaap' METHOD (in the default set) would route to SDAAPDomain
            args.methods = [m for m in args.methods if m != "sdaap"]
            if not args.methods:
                sys.exit("--feat-src (bspline/both) is incompatible with the sdaap method; "
                         "select --methods from {llm_showwork, rb_showwork}.")
            print("[note] --feat-src != indices: excluding the 'sdaap' method (its SDAAPDomain uses the "
                  "index basis, incompatible with this feature source).", flush=True)
    # disambiguate the default output by feature source so two arms don't collide in one file on --resume
    _tag = "" if args.feat_src == "indices" else f"_{args.feat_src}"
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda", f"showwork_eval{_tag}.json")

    if not args.mock and not args.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=args.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    base_dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(base_dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]

    # 'sdaap' method -> SDAAPDomain; --feat-src bspline/both -> FeatureSourceDomain; else base domain.
    sdaap_ctx = {}
    featsrc_ctx = {}
    def _ctx(mcfg):
        if not (mcfg.get("sdaap") or args.sdaap):
            if args.feat_src != "indices":
                if "d" not in featsrc_ctx:
                    from tomato_fl.domain import FeatureSourceDomain
                    fdom = FeatureSourceDomain(source=args.feat_src, n_basis=args.bspline_n)
                    m = _core_matrix(fdom)          # (F, names, subset, Fc, y, groups, ci)
                    featsrc_ctx["d"] = (fdom, m[3], m[2])
                return featsrc_ctx["d"]
            return base_dom, Fc, subset
        if "d" not in sdaap_ctx:
            rag_art = args.rag_artifact or os.path.join(os.path.dirname(out), "sdaap_rag.json")
            if not os.path.exists(rag_art):
                sys.exit(f"'sdaap' method needs a RAG artifact; run scripts/run_sdaap_bootstrap.py first "
                         f"(looked for {rag_art}; pass --rag-artifact to override).")
            sdom = SDAAPDomain(rag_art)
            m = _core_matrix(sdom)          # (F, names, subset, Fc, y, groups, ci)
            sdaap_ctx["d"] = (sdom, m[3], m[2])
        return sdaap_ctx["d"]

    state = {"cells": {}, "config": vars(args)}
    if args.resume and os.path.exists(out):
        state = json.load(open(out)); print(f"[resume] {len(state['cells'])} cells", flush=True)

    for name, mcfg in METHODS.items():
        if name not in args.methods or name in state["cells"]:
            continue
        dom_m, Fc_m, subset_m = _ctx(mcfg)
        t0 = time.time()
        try:
            res = eval_method(name, mcfg, dom_m, Fc_m, subset_m, y, cidx, clients, args.seed, args)
        except Exception as e:
            print(f"[{name}] ERROR {type(e).__name__}: {e} -- leaving for --resume", flush=True)
            continue
        res["_dur_s"] = round(time.time() - t0, 1)
        pr = res.pop("_prompts", [])                     # keep prompts OUT of the main json (bloat)
        state["cells"][name] = res
        atomic_write(out, state)
        if args.capture_prompts and pr:
            side_path = out + ".prompts.json"
            side = json.load(open(side_path)) if os.path.exists(side_path) else {}
            side[name] = pr
            atomic_write(side_path, side)
        inf = res["infed"]; cold = res["cold"]
        if mcfg["verify"]:
            print(f"[{name}] IN-FED unver g={inf['unverified']['general']}(T1={inf['unverified']['per'].get('Tray1')}) "
                  f"ver g={inf['verified']['general']}(T1={inf['verified']['per'].get('Tray1')}) | "
                  f"COLD(mean4) unver={cold['MEAN_all']}(T1={cold['held']['Tray1']['all_acc']}) "
                  f"ver_safe={cold['MEAN_verified_safe']}(T1={cold['held']['Tray1']['verified_safe_acc']})", flush=True)
        else:
            print(f"[{name}] IN-FED g={inf['general']}(T1={inf['per'].get('Tray1')}) | "
                  f"COLD(mean4) g={cold['MEAN_all']}(T1={cold['held']['Tray1']['all_acc']})", flush=True)

    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
