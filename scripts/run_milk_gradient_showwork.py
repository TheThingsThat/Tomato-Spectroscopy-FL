"""LAYER 2 — INTERPRETABILITY of the milk composition gradient.

For each composition target (Fat / Protein / Lactose) we show the show_work LLM the SAME neutral menu of
single-band NIR features (fat / protein / lactose / water-reference bands) + each band's per-class training
medians (attach_ranges), with NATURAL class labels (low_fat/high_fat, not healthy/diseased — so the weak 8B
reasons about the COMPOUND, not 'disease'). Headline question: **does the LLM cite the physically-correct
band for each target?** (fat -> C-H 1210/1150 ; protein -> N-H 1500/1020 ; lactose -> O-H 1060). We also get
a classification accuracy per target to tie back to the R32 gradient. Prompts captured per the standing rule.

    python scripts/run_milk_gradient_showwork.py --mock                       # 0-API wiring smoke
    python scripts/run_milk_gradient_showwork.py --methods rb_showwork --seeds 0
Output: 00_eda/milk_gradient_showwork.json (+ .prompts.json)
"""
import argparse
import json
import os
import sys
import time
from argparse import Namespace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
from run_showwork_eval import METHODS, atomic_write, eval_method  # noqa: E402

from tomato_fl.domain import MilkNIRDomain                        # noqa: E402
from tomato_fl.evaluation import _core_matrix                     # noqa: E402
from tomato_fl.paths import MILK_CSV                       # noqa: E402

# Neutral SHARED menu: single-band features for each compound + water/scatter references (distractors).
# Same menu for every target, so "which band does it pick?" is a fair test. (Mastitis ratios excluded —
# we want clean single-band attribution.)
COMPOSITION_MENU = ["fat_ch2_1210", "fat_ch_1150", "protein_nh_1500", "protein_nh2ot_1020",
                    "lactose_oh_1060", "water_oh_1450", "water_oh_970", "scatter_baseline_1300"]

# physically-correct band(s) per target (what a right answer cites)
EXPECT = {"Fat": {"fat_ch2_1210", "fat_ch_1150"},
          "Prot": {"protein_nh_1500", "protein_nh2ot_1020"},
          "Lact": {"lactose_oh_1060"}}
TARGET_COMPOUND = {"Fat": "fat", "Prot": "protein", "Lact": "lactose"}


def feat_compound(fname):
    for c in ("fat", "protein", "lactose"):
        if fname.startswith(c):
            return c
    if fname.startswith(("water", "scatter")):
        return "reference"
    return "other"


def rule_feature(rule_text):
    """'fat_ch2_1210 > 0.35 -> high_fat' -> 'fat_ch2_1210' (first token)."""
    parts = str(rule_text).split()
    return parts[0] if parts else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=MILK_CSV)
    ap.add_argument("--group", default="SET", choices=["SET", "Cow_ID"])
    ap.add_argument("--targets", nargs="+", default=["Fat", "Prot", "Lact"], choices=["Fat", "Prot", "Lact"])
    ap.add_argument("--methods", nargs="+", default=["rb_showwork", "llm_showwork"],
                    choices=["rb_showwork", "llm_showwork"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--capture-prompts", type=int, default=20)
    ap.add_argument("--no-attach-ranges", action="store_true", help="disable per-class median hints (default ON)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(_HERE), "00_eda", "milk_gradient_showwork.json")
    attach_ranges = not a.no_attach_ranges

    if not a.mock and not a.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key (~/.navigator_key). Use --mock for an offline smoke.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=a.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    state = {"cells": {}, "config": vars(a), "menu": COMPOSITION_MENU}
    if a.resume and os.path.exists(out):
        state = json.load(open(out))

    for target in a.targets:
        dom = MilkNIRDomain(a.csv, group=a.group, feature_mode="named", target=target)
        dom.named_subset = COMPOSITION_MENU
        F, names, _s, _Fc, y, groups, ci = _core_matrix(dom)
        Fc = F[:, [names.index(n) for n in COMPOSITION_MENU]]
        cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
        clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
        print(f"\n=== target {target}: {dom.target}>{dom.target_thresh_val:.3g} "
              f"labels={dom.client_labels()} pos={y.mean():.3f} clients={len(clients)} ===", flush=True)
        for method in a.methods:
            for seed in a.seeds:
                key = f"{method}|{target}|{seed}"
                if key in state["cells"]:
                    continue
                argns = Namespace(client_model=a.client_model, aggregator_model=a.aggregator_model,
                                  mock=a.mock, concurrency=a.concurrency, eval_examples=a.eval_examples,
                                  rounds=a.rounds, sdaap=False, capture_prompts=a.capture_prompts,
                                  feat_src="named", hide_values=False, attach_ranges=attach_ranges)
                t0 = time.time()
                try:
                    res = eval_method(method, METHODS[method], dom, Fc, COMPOSITION_MENU, y, cidx, clients, seed, argns)
                except Exception as e:
                    print(f"[{key}] ERROR {type(e).__name__}: {e} -- leaving for --resume", flush=True)
                    continue
                pr = res.pop("_prompts", [])
                rules = res["infed"].get("rules", [])
                # scan each grounded rule text for any menu feature (robust to the "IF <feat> <op> <thr>
                # THEN <cls>" render of Rule.text() — splitting on whitespace would grab "IF").
                cited = sorted({f for r in rules for f in COMPOSITION_MENU if f in str(r)})
                compounds = [feat_compound(f) for f in cited]
                want = TARGET_COMPOUND[target]
                hit = any(f in EXPECT[target] for f in cited)          # cites the RIGHT band?
                res["interp"] = {"rules": rules, "cited": cited, "compounds": compounds,
                                 "want_compound": want, "cites_correct_band": bool(hit),
                                 "n_rules": len(rules)}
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
                print(f"[{key}] IN-FED acc={inf['general']} cited={cited} correct_band={hit} | "
                      f"CROSS acc={cold['MEAN_all']} rec={cc.get('recall')}", flush=True)

    # ---- interpretability summary: for each (method,target), fraction of seeds citing the correct band ----
    print("\n===== MILK COMPOSITION INTERPRETABILITY (does the show_work LLM cite the correct band?) =====")
    print(f"{'method':<13}{'target':<7}{'want band':<26}{'in-fed acc':<12}{'correct-band seeds':<20}{'features cited'}")
    for method in a.methods:
        for target in a.targets:
            cells = [state["cells"].get(f"{method}|{target}|{s}") for s in a.seeds]
            cells = [c for c in cells if c]
            if not cells:
                continue
            accs = [c["infed"]["general"] for c in cells]
            def _cited(c):    # recompute from saved rule texts (robust to stale per-cell interp)
                return {f for r in c["infed"].get("rules", []) for f in COMPOSITION_MENU if f in str(r)}
            hits = sum(int(bool(_cited(c) & EXPECT[target])) for c in cells)
            allcited = sorted({f for c in cells for f in _cited(c)})
            want = "/".join(sorted(EXPECT[target]))
            print(f"{method:<13}{target:<7}{want:<26}{round(float(np.mean(accs)),3):<12}"
                  f"{f'{hits}/{len(cells)}':<20}{','.join(allcited) or '(none)'}")
    print("\nnote: correct band = fat->C-H 1210/1150, protein->N-H 1500/1020, lactose->O-H 1060; "
          "natural labels (low_x/high_x) so the 8B reasons about the compound, not disease.")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
