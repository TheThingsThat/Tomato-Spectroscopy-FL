"""exp_042 - does the physics block in the prompt actually do any work?

The paper's defensible LLM claim is that a physics-grounded prompt makes the model emit programs on
real chromophores. That claim is only interesting if removing the physics changes something. This
strips it and re-generates the tomato band-math bank from scratch.

Arms (all gpt-oss-120b, T=0.8, 6 calls x 16 asked, identical grammar and filters):
  physics    the shipped prompt: BST mechanism + named chromophore bands   (exp_005 bank, reused)
  no_physics physics block removed. The "avoid these known indices" list REMAINS, and that list
             names indices like NDWI970 / PRI, so some band information survives.
  bare       physics block AND the known-index list both removed: task + instrument window + grammar.

Scored the same way for every arm: cold leave-one-tray-out, calibrated SVM, single seed (seed 0),
so the arms differ only in what the prompt said.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/exp_042_prompt_ablation.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from research_loop.exp_003_milk_llm import llm_generate_bank                     # noqa: E402
from research_loop.exp_006_classifiers_on_llm_feats import reconstruct_bank      # noqa: E402
from research_loop.exp_020_model_benchmark import cold_loto                      # noqa: E402
from research_loop.sweep import load_task                                        # noqa: E402
from tomato_fl.discovery.ledger import RunLedger                                 # noqa: E402
from tomato_fl.discovery.llm_operator import LLMOperator                         # noqa: E402
from tomato_fl.discovery.program import column                                   # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "experiments", "exp_042_prompt_ablation")
HEAD, SEED, NCALLS, NPER = "calibrated_svm", 0, 6, 16


def matrix(progs, X, wl):
    if not progs:
        return np.zeros((X.shape[0], 0))
    F = np.column_stack([column(p, X, wl) for p in progs])
    return np.nan_to_num(np.asarray(F, float), nan=0.0, posinf=0.0, neginf=0.0)


def score(F, y, g):
    """Cold leave-one-tray-out with the calibrated SVM, one seed."""
    if F.shape[1] == 0:
        return None, None
    acc, auc = cold_loto(F, y, g, HEAD, SEED)
    return round(float(acc), 4), round(float(auc), 4)


def main():
    os.makedirs(OUT, exist_ok=True)
    X, y, g, wl, primary = load_task("tomato")
    from tomato_fl.black_box_llm import BlackBoxLLM

    res = {"head": HEAD, "seed": SEED, "protocol": "cold leave-one-tray-out, single seed",
           "n_calls": NCALLS, "n_per": NPER, "arms": {}}

    # ---- arm 1: the shipped physics prompt (reuse exp_005's bank, 0-API)
    progs = reconstruct_bank("tomato", X, wl)
    acc, auc = score(matrix(progs, X, wl), y, g)
    res["arms"]["physics"] = {"n_features": len(progs), "cold_acc": acc, "cold_auc": auc,
                              "source": "exp_005 ledger (shipped prompt)"}
    print("[physics   ] %4d feats  acc=%.4f auc=%.4f" % (len(progs), acc, auc))

    # ---- arms 2 and 3: regenerate live with pieces of the prompt removed
    for arm, kw in (("no_physics", dict(physics="")),
                    ("bare", dict(physics="", avoid_names="(none)"))):
        llm = BlackBoxLLM(mock=False, model="gpt-oss-120b", temperature=0.8,
                          max_tokens=6000, timeout=150)
        ledger = RunLedger(os.path.join(OUT, "ledger_%s.jsonl" % arm),
                           meta={"arm": arm, "model": llm.model, "seed": SEED})
        op = LLMOperator(llm, ledger=ledger, **kw)
        p = llm_generate_bank(op, X, wl, n_calls=NCALLS, n_per=NPER)
        a, u = score(matrix(p, X, wl), y, g)
        res["arms"][arm] = {"n_features": len(p), "cold_acc": a, "cold_auc": u,
                            "llm_calls": int(llm.n_calls),
                            "programs": [q.describe() for q in p]}
        print("[%-10s] %4d feats  acc=%s auc=%s  (%d calls)"
              % (arm, len(p), a, u, llm.n_calls))

    base = res["arms"]["physics"]["cold_acc"]
    for arm in ("no_physics", "bare"):
        a = res["arms"][arm]["cold_acc"]
        if a is not None:
            res["arms"][arm]["delta_vs_physics"] = round(a - base, 4)
            print("  %s - physics = %+.4f" % (arm, a - base))

    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("JSON ->", os.path.join(OUT, "metrics.json"))
    return res


if __name__ == "__main__":
    main()
