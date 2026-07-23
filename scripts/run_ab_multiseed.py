"""Multiseed A/B: static-PRI CoT (arm 'static') vs SDAAP-gated CoT (arm 'sdaap'), on the two
show_work methods (llm_showwork, rb_showwork), with the corrected parsers applied to BOTH arms.

Reuses eval_method from run_showwork_eval. Grid = methods x arms x seeds (default 2x2x3 = 12 cells);
each cell = in-fed (per-tray) + cold-LOTO (mean of 4). Resumable (atomic write after every cell);
--mock for a 0-API smoke. Reuses the RAG artifact 00_eda/sdaap_rag.json for the sdaap arm.

    python scripts/run_ab_multiseed.py                 # live, seeds 0 1 2
    python scripts/run_ab_multiseed.py --mock          # 0-API smoke
    python scripts/run_ab_multiseed.py --resume        # continue an interrupted run
Output: 00_eda/sdaap_ab_multiseed.json  (per-seed cells + mean±SD aggregate + printed table)
"""
import argparse
import json
import os
import sys
import time
from argparse import Namespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                    # scripts/ (sibling runner)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (tomato_fl)
from run_showwork_eval import METHODS, atomic_write, eval_method  # noqa: E402

from tomato_fl.domain import SDAAPDomain, TomatoSpectraDomain     # noqa: E402
from tomato_fl.evaluation import _core_matrix                     # noqa: E402

TRAYS = ["Tray1", "Tray3", "Tray4", "Tray5"]
METHOD_NAMES = ["llm_showwork", "rb_showwork"]
ARM_NAMES = ["static", "sdaap"]


def _mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"mean": round(float(np.mean(xs)), 4), "sd": round(float(np.std(xs)), 4),
            "n": len(xs), "seeds": [round(float(x), 4) for x in xs]}


def _permute(subset, mode, order_seed, pivot="PRI"):
    """Reorder the SDAAP feature menu (feature-ordering confound test). The menu is shown to the LLM in
    feature_subset() order (insight_prompt.py), so permuting here moves the pivot's position in the prompt."""
    sub = list(subset)
    if mode in ("pri-first", "pri-last") and pivot in sub:
        rest = [f for f in sub if f != pivot]
        return [pivot] + rest if mode == "pri-first" else rest + [pivot]
    if mode == "reverse":
        return sub[::-1]
    if mode == "random":
        rng = np.random.RandomState(order_seed)
        return [sub[i] for i in rng.permutation(len(sub))]
    return sub  # original


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=METHOD_NAMES, choices=METHOD_NAMES)
    ap.add_argument("--arms", nargs="+", default=ARM_NAMES, choices=ARM_NAMES)
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--rag-artifact", default=None)
    ap.add_argument("--novel-only", action="store_true",
                    help="SDAAP arm: show the LLM ONLY the genuinely-new literature-synthesized indices "
                         "(drop the canonical/pre-existing indices the retrieval surfaced, e.g. NDVI/PRI/CTR2).")
    ap.add_argument("--feature-order", default="original",
                    choices=["original", "pri-first", "pri-last", "reverse", "random"],
                    help="SDAAP arm: permute the feature-menu ORDER shown to the LLM (ordering-confound test). "
                         "pri-first/pri-last move PRI to the extreme positions; random uses --order-seed.")
    ap.add_argument("--order-seed", type=int, default=42, help="seed for --feature-order random")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = a.out or os.path.join(root, "00_eda", "sdaap_ab_multiseed.json")
    rag = a.rag_artifact or os.path.join(root, "00_eda", "sdaap_rag.json")

    if not a.mock and not a.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key (~/.navigator_key). Use --mock for an offline smoke.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=a.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    # base + sdaap domains share the same dedup row order -> one cidx/clients/y for both arms
    base_dom = TomatoSpectraDomain()
    F, names, subset, Fc, y, groups, ci = _core_matrix(base_dom)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    ctx = {"static": (base_dom, Fc, subset)}
    if "sdaap" in a.arms:
        if not os.path.exists(rag):
            sys.exit(f"'sdaap' arm needs a RAG artifact ({rag}); run scripts/run_sdaap_bootstrap.py first.")
        sdom = SDAAPDomain(rag, novel_only=a.novel_only)
        sdom.candidate_subset = _permute(sdom.candidate_subset, a.feature_order, a.order_seed)
        m = _core_matrix(sdom)
        ctx["sdaap"] = (sdom, m[3], m[2])
        sdaap_menu_order = list(m[2])
        print(f"[sdaap menu] order={a.feature_order} ({len(sdaap_menu_order)} feats) "
              f"PRI@{sdaap_menu_order.index('PRI') if 'PRI' in sdaap_menu_order else 'n/a'}: {sdaap_menu_order}", flush=True)

    state = {"cells": {}, "config": vars(a)}
    if "sdaap" in a.arms:                                   # audit trail: the exact menu order the LLM saw
        state["config"]["sdaap_menu_order"] = sdaap_menu_order
        state["config"]["pri_index"] = sdaap_menu_order.index("PRI") if "PRI" in sdaap_menu_order else None
    if a.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] {len(state['cells'])} cells already done", flush=True)

    for name in a.methods:
        mcfg = METHODS[name]
        for arm in a.arms:
            dom_m, Fc_m, subset_m = ctx[arm]
            for seed in a.seeds:
                key = f"{name}|{arm}|{seed}"
                if key in state["cells"]:
                    continue
                argns = Namespace(client_model=a.client_model, aggregator_model=a.aggregator_model,
                                  mock=a.mock, concurrency=a.concurrency, eval_examples=a.eval_examples,
                                  rounds=a.rounds, sdaap=(arm == "sdaap"), capture_prompts=0)
                t0 = time.time()
                try:
                    res = eval_method(name, mcfg, dom_m, Fc_m, subset_m, y, cidx, clients, seed, argns)
                except Exception as e:
                    print(f"[{key}] ERROR {type(e).__name__}: {e} -- leaving for --resume", flush=True)
                    continue
                res.pop("_prompts", None)
                res["_dur_s"] = round(time.time() - t0, 1)
                state["cells"][key] = res
                atomic_write(out, state)
                inf, cold = res["infed"], res["cold"]
                print(f"[{key}] IN-FED g={inf['general']}(T1={inf['per'].get('Tray1')}) | "
                      f"COLD(mean4)={cold['MEAN_all']}(T1={cold['held']['Tray1']['all_acc']})", flush=True)

    # ---- aggregate mean±SD per (method, arm) ----
    agg = {}
    for name in a.methods:
        for arm in a.arms:
            cells = [state["cells"].get(f"{name}|{arm}|{s}") for s in a.seeds]
            cells = [c for c in cells if c]
            if not cells:
                continue
            agg[f"{name}|{arm}"] = {
                "infed_general": _mean_sd([c["infed"]["general"] for c in cells]),
                "cold_mean": _mean_sd([c["cold"]["MEAN_all"] for c in cells]),
                "infed_per": {t: _mean_sd([c["infed"]["per"].get(t) for c in cells]) for t in TRAYS},
                "cold_per": {t: _mean_sd([c["cold"]["held"][t]["all_acc"] for c in cells]) for t in TRAYS},
            }
    state["agg"] = agg
    atomic_write(out, state)

    # ---- print the A/B table ----
    print("\n==================== A/B  (mean +/- SD over seeds) ====================")
    for name in a.methods:
        print(f"\n#### {name}")
        for arm in a.arms:
            r = agg.get(f"{name}|{arm}")
            if not r:
                continue
            ig, cm = r["infed_general"], r["cold_mean"]
            it1, ct1 = r["infed_per"]["Tray1"], r["cold_per"]["Tray1"]
            print(f"  {arm:7s} in-fed g={ig['mean']:.3f}+/-{ig['sd']:.3f} (T1={it1['mean']:.3f}) | "
                  f"cold mean={cm['mean']:.3f}+/-{cm['sd']:.3f} (T1={ct1['mean']:.3f})")
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
