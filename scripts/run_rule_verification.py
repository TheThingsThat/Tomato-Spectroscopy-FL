"""Rule VERIFICATION (R25) — reasoningbank PROPOSES rules; per-client logistic coefficients VERIFY them
for transfer-safety; measure whether verification improves cold transfer vs UNVERIFIED reasoningbank.

Generator -> verifier: the LLM proposes (and the loop's grounding gate already checks accuracy); we add the
coefficient sign-consistency gate. COLD uses only transfer_safe rules; IN-FED uses accuracy+consistent
(drops only directionally-'rejected'). The per-rule verdict report (SAFE / INFED / REJECT) is persisted as
the interpretable output.

Usage:  python scripts/run_rule_verification.py --seeds 3            (live reasoningbank)
        python scripts/run_rule_verification.py --seeds 1 --mock     (0-API smoke)
Output: 00_eda/rule_verification.json
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np

from tomato_fl.conformal import calibrate, conformal_report, rule_nonconformity_matrix
from tomato_fl.domain import TomatoSpectraDomain
from tomato_fl.evaluation import _core_matrix
from tomato_fl.hybrid_coefficients import extract_per_client_coefficients
from tomato_fl.round_loop import RoundConfig, run_insight_refinement
from tomato_fl.rule_verification import render_verdicts, verify_rules
from tomato_fl.rules import RuleSet
from scripts.run_arnab_multiseed import split_for_seed


def atomic_write(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _acc(pred, yt):
    return round(float((pred == yt).mean()), 4)


def propose_and_verify(dom, Fc, subset, y, train_idx, clients, seed, args):
    """Run reasoningbank on the pooled train (accuracy-grounded rules), then coefficient-verify them."""
    fit_pool = np.concatenate([train_idx[c] for c in clients])
    default = 1 if (y[fit_pool] == 1).mean() >= 0.5 else 0
    cfg = RoundConfig(strategy="reasoningbank", client_provider="navigator", client_model=args.client_model,
                      aggregator_provider="navigator", aggregator_model=args.aggregator_model,
                      mock=args.mock, concurrency=args.concurrency, eval_examples_per_client=args.eval_examples,
                      max_rounds=args.rounds, seed=seed, fed_mode="mean")
    res = run_insight_refinement(dom, cfg, include_groups=clients, include_indices=fit_pool)
    rules = [i.rule for i in res.best_selected]
    coefs, _b, _s = extract_per_client_coefficients(Fc, y, train_idx, clients, subset)
    ver = verify_rules(rules, coefs, subset) if coefs else {"transfer_safe": [], "infed": rules, "reports": []}
    return {"default": default, "all": rules, "ver": ver}


def _conf_rule(rs, subset, Fc, cal_idx_by_client, clients, te_idx, y):
    if not rs.rules:
        return {"coverage": None, "abstain_rate": None, "selective_acc": None}
    cal_S = np.concatenate([rs.predict_scores_batch(Fc[cal_idx_by_client[c]], subset) for c in clients])
    cal_y = np.concatenate([y[cal_idx_by_client[c]] for c in clients])
    te_S = rs.predict_scores_batch(Fc[te_idx], subset)
    rep = conformal_report(rule_nonconformity_matrix(cal_S), cal_y, rule_nonconformity_matrix(te_S),
                           y[te_idx], alpha=0.1, mondrian=True, scorer_name="rule",
                           hard_pred=rs.predict(Fc[te_idx], subset))
    return {k: rep.get(k) for k in ("coverage", "abstain_rate", "selective_acc")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--protocols", nargs="+", default=["infed", "cold_loto"], choices=["infed", "cold_loto"])
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(__file__)), "00_eda", "rule_verification.json")

    if not args.mock and not args.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=args.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]

    state = {"cells": {}, "config": vars(args)}
    if args.resume and os.path.exists(out):
        state = json.load(open(out)); print(f"[resume] {len(state['cells'])} cells", flush=True)

    def save(key, cell):
        state["cells"][key] = cell
        atomic_write(out, state)
        print(f"[{key}] {cell.get('_summary','')}", flush=True)

    for seed in range(args.seeds):
        if "infed" in args.protocols and f"infed_s{seed}" not in state["cells"]:
            tr, te = split_for_seed(cidx, y, clients, seed)
            fit = {c: split_for_seed({c: tr[c]}, y, [c], seed + 1)[0][c] for c in clients}
            cal = {c: split_for_seed({c: tr[c]}, y, [c], seed + 1)[1][c] for c in clients}
            pv = propose_and_verify(dom, Fc, subset, y, fit, clients, seed, args)
            rs_un = RuleSet(pv["all"], pv["default"]); rs_ver = RuleSet(pv["ver"]["infed"], pv["default"])
            def per(rs):
                p = {c: _acc(rs.predict(Fc[te[c]], subset), y[te[c]]) for c in clients}
                return p, round(float(np.mean(list(p.values()))), 4)
            un_p, un_g = per(rs_un); ve_p, ve_g = per(rs_ver)
            te_pool = np.concatenate([te[c] for c in clients])
            save(f"infed_s{seed}", {"protocol": "infed", "seed": seed,
                "unverified": {"per": un_p, "general": un_g, "n_rules": len(pv["all"])},
                "verified": {"per": ve_p, "general": ve_g, "n_rules": len(pv["ver"]["infed"])},
                "verdicts": pv["ver"]["reports"],
                "conformal_verified": _conf_rule(rs_ver, subset, Fc, cal, clients, te_pool, y),
                "_summary": f"infed unver={un_g}(T1={un_p.get('Tray1')}) ver={ve_g}(T1={ve_p.get('Tray1')})"})

        if "cold_loto" in args.protocols and f"cold_s{seed}" not in state["cells"]:
            held_out = {}
            for held in clients:
                others = [c for c in clients if c != held]
                fit = {c: split_for_seed({c: cidx[c]}, y, [c], seed)[0][c] for c in others}
                cal = {c: split_for_seed({c: cidx[c]}, y, [c], seed)[1][c] for c in others}
                pv = propose_and_verify(dom, Fc, subset, y, fit, others, seed, args)
                rs_un = RuleSet(pv["all"], pv["default"])
                rs_ver = RuleSet(pv["ver"]["transfer_safe"], pv["default"])   # COLD: transfer-safe only
                te = cidx[held]
                held_out[held] = {"unverified": _acc(rs_un.predict(Fc[te], subset), y[te]),
                                  "verified_safe": _acc(rs_ver.predict(Fc[te], subset), y[te]),
                                  "n_all": len(pv["all"]), "n_safe": len(pv["ver"]["transfer_safe"]),
                                  "verdicts": pv["ver"]["reports"],
                                  "conformal_safe": _conf_rule(rs_ver, subset, Fc, cal, others, te, y)}
            un_m = round(float(np.mean([v["unverified"] for v in held_out.values()])), 4)
            ve_m = round(float(np.mean([v["verified_safe"] for v in held_out.values()])), 4)
            save(f"cold_s{seed}", {"protocol": "cold_loto", "seed": seed, "held": held_out,
                "MEAN_unverified": un_m, "MEAN_verified_safe": ve_m,
                "_summary": f"cold unver={un_m}(T1={held_out['Tray1']['unverified']}) "
                            f"ver_safe={ve_m}(T1={held_out['Tray1']['verified_safe']})"})

    # summary
    c = state["cells"]
    print("\n=== RULE VERIFICATION: unverified reasoningbank vs coefficient-verified ===", flush=True)
    for p in args.protocols:
        if p == "infed":
            un = [c[k]["unverified"]["general"] for k in c if k.startswith("infed_s")]
            ve = [c[k]["verified"]["general"] for k in c if k.startswith("infed_s")]
            unt = [c[k]["unverified"]["per"].get("Tray1") for k in c if k.startswith("infed_s")]
            vet = [c[k]["verified"]["per"].get("Tray1") for k in c if k.startswith("infed_s")]
            if un:
                print(f"  IN-FED   general: unver {np.mean(un):.3f} -> ver {np.mean(ve):.3f} | "
                      f"Tray1: unver {np.mean(unt):.3f} -> ver {np.mean(vet):.3f}", flush=True)
        else:
            un = [c[k]["MEAN_unverified"] for k in c if k.startswith("cold_s")]
            ve = [c[k]["MEAN_verified_safe"] for k in c if k.startswith("cold_s")]
            unt = [c[k]["held"]["Tray1"]["unverified"] for k in c if k.startswith("cold_s")]
            vet = [c[k]["held"]["Tray1"]["verified_safe"] for k in c if k.startswith("cold_s")]
            if un:
                print(f"  COLD-LOTO general: unver {np.mean(un):.3f} -> ver_safe {np.mean(ve):.3f} | "
                      f"heldTray1: unver {np.mean(unt):.3f} -> ver_safe {np.mean(vet):.3f}", flush=True)
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
