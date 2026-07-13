"""Zhou-style RANDOM-PARTITION eval of the static-PRI show_work methods (llm_showwork, rb_showwork).

Reproduces Zhou et al.'s two protocols on the homogeneous (class-stratified random) partition
(see [[prior-lab-paper-zhou2025]] / R21 RandomPartitionDomain):
  * in-sample      = our in-fed (80/20 within each random client)   -> Zhou 'in-sample'
  * generalization = our cold-LOTO (leave-one-random-client-out)    -> Zhou 'held-out client'

Static-PRI arm only (CORE-8 features + hard-coded PRI worked example; NO SDAAP). Each seed re-draws
the random partition AND the splits, so 3 seeds = 3 independent random-partition replicates. The
per-client breakdown is meaningless here (R0..R3 are arbitrary per seed), so only the two headline
numbers (in-sample general, generalization mean) are aggregated.

    python scripts/run_zhou_showwork.py            # live, seeds 0 1 2
    python scripts/run_zhou_showwork.py --mock     # 0-API smoke
Output: 00_eda/zhou_showwork.json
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

from tomato_fl.domain import RandomPartitionDomain                # noqa: E402
from tomato_fl.evaluation import _core_matrix                    # noqa: E402

METHOD_NAMES = ["llm_showwork", "rb_showwork"]


def _mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"mean": round(float(np.mean(xs)), 4), "sd": round(float(np.std(xs)), 4),
            "n": len(xs), "seeds": [round(float(x), 4) for x in xs]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=METHOD_NAMES, choices=METHOD_NAMES)
    ap.add_argument("--n-clients", type=int, default=4)
    ap.add_argument("--eval-examples", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--client-model", default="llama-3.1-8b-instruct")
    ap.add_argument("--aggregator-model", default="gpt-oss-120b")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = a.out or os.path.join(root, "00_eda", "zhou_showwork.json")

    if not a.mock and not a.skip_preflight:
        from tomato_fl.black_box_llm import BlackBoxLLM, resolve_api_key
        if not resolve_api_key():
            sys.exit("No NaviGator key (~/.navigator_key). Use --mock for an offline smoke.")
        print("[preflight]", repr(BlackBoxLLM(provider="navigator", model=a.aggregator_model,
              max_tokens=256).complete("Reply with exactly: ok")), flush=True)

    state = {"cells": {}, "config": vars(a)}
    if a.resume and os.path.exists(out):
        state = json.load(open(out))
        print(f"[resume] {len(state['cells'])} cells done", flush=True)

    for seed in a.seeds:
        # re-draw the random partition for this seed (Zhou's homogeneous split; no inverted client)
        dom = RandomPartitionDomain(n_clients=a.n_clients, seed=seed)
        F, names, subset, Fc, y, groups, ci = _core_matrix(dom)
        cidx = {g: np.where(groups == g)[0] for g in sorted(set(groups.tolist()))}
        clients = [c for c in sorted(cidx) if len(set(y[cidx[c]].tolist())) == 2]
        for name in a.methods:
            key = f"{name}|{seed}"
            if key in state["cells"]:
                continue
            argns = Namespace(client_model=a.client_model, aggregator_model=a.aggregator_model,
                              mock=a.mock, concurrency=a.concurrency, eval_examples=a.eval_examples,
                              rounds=a.rounds, sdaap=False, capture_prompts=0)
            t0 = time.time()
            try:
                res = eval_method(name, METHODS[name], dom, Fc, subset, y, cidx, clients, seed, argns)
            except Exception as e:
                print(f"[{key}] ERROR {type(e).__name__}: {e} -- leaving for --resume", flush=True)
                continue
            res.pop("_prompts", None)
            res["_dur_s"] = round(time.time() - t0, 1)
            res["_clients"] = clients
            state["cells"][key] = res
            atomic_write(out, state)
            inf, cold = res["infed"], res["cold"]
            print(f"[{key}] IN-SAMPLE g={inf['general']} | GENERALIZATION(mean)={cold['MEAN_all']}", flush=True)

    # ---- aggregate mean±SD per method ----
    agg = {}
    for name in a.methods:
        cells = [state["cells"].get(f"{name}|{s}") for s in a.seeds]
        cells = [c for c in cells if c]
        if not cells:
            continue
        agg[name] = {
            "in_sample": _mean_sd([c["infed"]["general"] for c in cells]),
            "generalization": _mean_sd([c["cold"]["MEAN_all"] for c in cells]),
        }
    state["agg"] = agg
    atomic_write(out, state)

    print("\n============ Zhou random-partition (static-PRI, mean +/- SD over seeds) ============")
    print(f"{'method':<14}{'in-sample':<22}{'generalization':<22}")
    for name in a.methods:
        r = agg.get(name)
        if not r:
            continue
        ins, gen = r["in_sample"], r["generalization"]
        print(f"{name:<14}{ins['mean']:.3f}+/-{ins['sd']:.3f}       {gen['mean']:.3f}+/-{gen['sd']:.3f}")
    print("\nwrote", out, flush=True)


if __name__ == "__main__":
    main()
