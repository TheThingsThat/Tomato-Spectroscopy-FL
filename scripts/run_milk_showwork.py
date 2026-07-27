"""Port the LLM interpretable-rule method (rb_showwork / llm_showwork) to MILK NIR mastitis.

Uses MilkNIRDomain(feature_mode='named') so the show_work client is shown LITERATURE-GROUNDED milk NIR
features (fat/protein/lactose/water bands + mastitis ratios from tomato_fl/milk_features.py) with a
dairy-scientist persona (the generalized instruction()/meanings()/worked_example() domain hooks). The
reasoningbank aggregator + grounding + eval_method run UNCHANGED — the whole interpretable stack ports.

Protocols: in-fed (per-week 80/20) + cross-week LOTO. Label = subclinical mastitis (SCC>200), 20% positive,
so read recall/precision (accuracy ~0.80 is trivial all-healthy). Prompts captured per the standing rule.

    python scripts/run_milk_showwork.py --mock                 # 0-API wiring smoke
    python scripts/run_milk_showwork.py --methods rb_showwork --seeds 0   # live single seed
Output: 00_eda/milk_showwork.json  (+ .prompts.json)
"""
import argparse
import json
import os
import sys
import time
from argparse import Namespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_showwork_eval import METHODS, atomic_write, eval_method  # noqa: E402

from tomato_fl.domain import MilkNIRDomain                        # noqa: E402
from tomato_fl.evaluation import _core_matrix                     # noqa: E402
from tomato_fl.paths import MILK_CSV                       # noqa: E402

METHOD_NAMES = ["rb_showwork", "llm_showwork"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=MILK_CSV)
    ap.add_argument("--group", default="SET", choices=["SET", "Cow_ID"])
    ap.add_argument("--cow-clients", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=["rb_showwork"], choices=METHOD_NAMES)
    ap.add_argument("--subsets", nargs="+", default=["core8"],
                    choices=["core4", "core8", "core12", "all15"],
                    help="[core source] which named-feature subset(s) to SHOW (nested: core4 < core8 < core12 < all15)")
    ap.add_argument("--feature-source", default="core", choices=["core", "sdaap"],
                    help="core = hand-curated MILK_SUBSETS; sdaap = literature-discovered bank "
                         "(milk_index_proposer synthesizing over the retrieved SDAAP milk-NIR corpus)")
    ap.add_argument("--target", default="SCC", choices=["Fat", "Prot", "Lact", "SCC"],
                    help="prediction target; SCC=subclinical mastitis. Composition (Fat/Prot) is where the "
                         "milk-NIR literature is strong and the SDAAP bank is expected to help.")
    ap.add_argument("--target-thresh", type=float, default=None,
                    help="class threshold (default: SCC>200 for mastitis, or the median for composition targets)")
    ap.add_argument("--n-max", type=int, default=8, help="[sdaap] max features the synthesizer proposes")
    ap.add_argument("--k-retrieve", type=int, default=10, help="[sdaap] milk papers retrieved as synthesis context")
    ap.add_argument("--force-propose", action="store_true", help="[sdaap] re-run synthesis (ignore cache) for --target")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--capture-prompts", type=int, default=20)
    ap.add_argument("--hide-values", action="store_true",
                    help="feature-menu-only: show feature names/formulas/meanings but NOT the per-sample "
                         "values; the LLM proposes threshold rules from the meanings alone.")
    ap.add_argument("--attach-ranges", action="store_true",
                    help="append each shown feature's training range + healthy/diseased class medians to its "
                         "meaning, so the LLM picks in-scale thresholds (train-only, leakage-clean).")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "00_eda", "milk_showwork.json")

    if not a.mock and not a.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key (~/.navigator_key). Use --mock for an offline smoke.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=a.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    from tomato_fl import milk_features as MF
    if a.feature_source == "sdaap":
        # --- literature synthesis (once, cached): retrieve milk-NIR papers -> propose named bank ---
        import tomato_fl.milk_index_proposer as MIP
        llm = None
        if not a.mock:
            from tomato_fl.black_box_llm import BlackBoxLLM
            llm = BlackBoxLLM(provider="navigator", model=a.aggregator_model, max_tokens=4096)
        ctx = MIP.retrieve_milk_context(a.target, k=a.k_retrieve)
        bank_path = os.path.join(os.path.dirname(out), "milk_sdaap_bank.json")
        dicts = MIP.load_or_propose(bank_path, a.target, observed_seed=[], llm=llm, mock=a.mock,
                                    n_max=a.n_max, force=a.force_propose, context="\n".join(ctx), allow_bands=True)
        extra = MF.from_bank(dicts)
        disc = [s.name for s in extra]
        print(f"[milk-showwork] SDAAP-discovered {a.target} bank ({len(disc)}): {disc}", flush=True)
        dom = MilkNIRDomain(a.csv, group=a.group, cow_clients=a.cow_clients, feature_mode="named",
                            extra_specs=extra, target=a.target, target_thresh=a.target_thresh)
        subset_plan = [("sdaap", disc)]
        sdaap_flag = True
    else:
        dom = MilkNIRDomain(a.csv, group=a.group, cow_clients=a.cow_clients, feature_mode="named",
                            target=a.target, target_thresh=a.target_thresh)
        subset_plan = [(sn, MF.MILK_SUBSETS[sn]) for sn in a.subsets]
        sdaap_flag = False

    F, names, _s, _Fc, y, groups, ci = _core_matrix(dom)     # F = all named features (base 15 + any SDAAP extra)
    cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
    clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
    print(f"[milk-showwork] target={a.target} n={len(y)} pos={y.mean():.3f} clients={len(clients)} "
          f"({a.group}) source={a.feature_source} attach_ranges={a.attach_ranges}", flush=True)

    state = {"cells": {}, "config": vars(a)}
    if a.resume and os.path.exists(out):
        state = json.load(open(out))

    for sub_name, sub in subset_plan:
        dom.named_subset = sub                              # what run_insight_refinement shows the LLM
        Fc = F[:, [names.index(n) for n in sub]]
        for method in a.methods:
            for seed in a.seeds:
                key = f"{method}|{a.target}|{sub_name}|{seed}"
                if key in state["cells"]:
                    continue
                argns = Namespace(client_model=a.client_model, aggregator_model=a.aggregator_model,
                                  mock=a.mock, concurrency=a.concurrency, eval_examples=a.eval_examples,
                                  rounds=a.rounds, sdaap=sdaap_flag, capture_prompts=a.capture_prompts,
                                  feat_src="named", hide_values=a.hide_values, attach_ranges=a.attach_ranges)
                t0 = time.time()
                try:
                    res = eval_method(method, METHODS[method], dom, Fc, sub, y, cidx, clients, seed, argns)
                except Exception as e:
                    print(f"[{key}] ERROR {type(e).__name__}: {e} -- leaving for --resume", flush=True)
                    continue
                pr = res.pop("_prompts", [])
                res["_dur_s"] = round(time.time() - t0, 1)
                state["cells"][key] = res
                atomic_write(out, state)
                if a.capture_prompts and pr:
                    side = out + ".prompts.json"
                    s = json.load(open(side)) if os.path.exists(side) else {}
                    s[key] = pr
                    atomic_write(side, s)
                inf, cold = res["infed"], res["cold"]
                cc = cold.get("confusion", {}) or {}
                print(f"[{key}] IN-FED acc={inf['general']} | CROSS-{a.group} acc={cold['MEAN_all']} "
                      f"rec={cc.get('recall')} prec={cc.get('precision')}", flush=True)

    # ---- aggregate mean over seeds per (method, subset): cross-week recall/precision (the informative metric) ----
    def ms(vals):
        vals = [v for v in vals if v is not None]
        return round(float(np.mean(vals)), 4) if vals else None
    agg = {}
    for method in a.methods:
        for sub_name, sub in subset_plan:
            cells = [state["cells"].get(f"{method}|{a.target}|{sub_name}|{s}") for s in a.seeds]
            cells = [c for c in cells if c]
            if not cells:
                continue
            agg[f"{method}|{sub_name}"] = {
                "n_shown": len(sub),
                "infed_acc": ms([c["infed"]["general"] for c in cells]),
                "cross_acc": ms([c["cold"]["MEAN_all"] for c in cells]),
                "cross_recall": ms([(c["cold"].get("confusion") or {}).get("recall") for c in cells]),
                "cross_precision": ms([(c["cold"].get("confusion") or {}).get("precision") for c in cells]),
            }
    state["agg"] = agg
    atomic_write(out, state)

    print("\n===== milk mastitis show_work sweep (mean over seeds; cross-week = the informative protocol) =====")
    print(f"{'method':<13}{'subset':<8}{'#feat':<6}{'cross acc':<11}{'cross recall':<14}{'cross prec':<11}")
    for method in a.methods:
        for sub_name, _sub in subset_plan:
            r = agg.get(f"{method}|{sub_name}")
            if r:
                print(f"{method:<13}{sub_name:<8}{r['n_shown']:<6}{str(r['cross_acc']):<11}"
                      f"{str(r['cross_recall']):<14}{str(r['cross_precision']):<11}")
    print("\nnote: mastitis 20% positive -> recall/precision matter (acc~0.80 is trivial all-healthy); "
          "attach_ranges on so thresholds are in-scale; signal caps ~0.65 AUC.")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
