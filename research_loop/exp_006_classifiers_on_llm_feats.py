"""exp_006 — keep the LLM feature generation, sweep DOWNSTREAM CLASSIFIERS on it (classical + LLM).

Reuses the SAME LLM-generated band-math bank from the wins/losses (exp_003 milk, exp_005 tomato),
reconstructed 0-API from the run ledgers/metrics, and evaluates a sweep of downstream heads on it under
the frozen cold-LOTO protocol. Classical heads are 0-API (free). The LLM-as-classifier (few-shot ICL on
the feature values) is bounded and optional (`--llm-clf`), since it costs one API call per prediction
batch; it is the md's "LLM-based classifier" arm.

Run (classical, 0-API):  PYTHONPATH=. python research_loop/exp_006_classifiers_on_llm_feats.py <milk|tomato>
Run (+ LLM classifier):  ... <task> --llm-clf gpt-oss-120b
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from research_loop import feature_banks as FB
from research_loop.sweep import cold_loto, infed, load_task, make_classifiers
from tomato_fl.discovery.program import column, is_row_independent

HERE = os.path.dirname(__file__)


def reconstruct_bank(task, X, wl, bank=None):
    """The LLM band-math bank, 0-API from the run artifacts.

    P0.3: this used to read whichever mutable artifact happened to be on disk, so the same code
    silently produced a 90- and then a 476-feature tomato bank -- and the ICL verdict flipped with
    it (0.719 rank-1 -> 0.578 rank-9), because `llm_icl_cold` only ever sees the top-10 columns by
    train AUC. Banks are now NAMED and CONTENT-HASHED; see `research_loop/feature_banks.py`, which
    also records which historical banks are unrecoverable.

    Default resolves to the same bank the published numbers used, so callers are unaffected.
    Use `bank_meta()` to get the provenance dict for the artifact.
    """
    progs, _ = FB.load_bank(bank or FB.default_bank_name(task), X, wl)
    return progs


def bank_meta(task, X, wl, bank=None):
    """`{bank, bank_task, bank_size, bank_hash, bank_provenance}` -- drop into the artifact."""
    _, meta = FB.load_bank(bank or FB.default_bank_name(task), X, wl)
    return meta


def main(task="milk", seeds=(0, 1, 2), llm_clf_model=None, bank=None, force=False):
    X, y, g, wl, primary = load_task(task)
    bname = bank or FB.default_bank_name(task)
    progs, bmeta = FB.load_bank(bname, X, wl)
    F = np.column_stack([column(p, X, wl) for p in progs])
    print("=== exp_006 classifiers on the LLM feature bank (%s, %d LLM features, primary=%s cold) ===" % (
        task, F.shape[1], primary))
    print("    bank=%s size=%d hash=%s" % (bmeta["bank"], bmeta["bank_size"], bmeta["bank_hash"]))

    rows = []
    for cname in make_classifiers(0).keys():
        cold = np.array([cold_loto(F, y, g, cname, s) for s in seeds])   # (seeds,2)=[acc,auc]
        inf = np.array([infed(F, y, g, cname, s) for s in seeds])
        rows.append({"classifier": cname, "family": "classical",
                     "cold_acc": round(float(cold[:, 0].mean()), 4), "cold_auc": round(float(cold[:, 1].mean()), 4),
                     "infed_acc": round(float(inf[:, 0].mean()), 4), "infed_auc": round(float(inf[:, 1].mean()), 4)})

    llm_row = None
    if llm_clf_model:
        from research_loop.llm_classifier import llm_icl_cold  # bounded few-shot ICL head
        # A1: the LLM row used to be a SINGLE unseeded call (always seed 0) while this artifact
        # advertised `seeds: [0..4]` -- true only of the classical rows above. It now runs the same
        # seeds and reports mean +/- SD, so the two families are finally comparable on seed count.
        per_seed = [llm_icl_cold(task, F, y, g, [p.describe() for p in progs],
                                 model=llm_clf_model, seed=s) for s in seeds]

        def _m(k):
            v = [r[k] for r in per_seed if r.get(k) is not None]
            return (round(float(np.mean(v)), 4), round(float(np.std(v)), 4)) if v else (None, None)

        acc_m, acc_s = _m("cold_acc")
        auc_m, auc_s = _m("cold_auc")
        ph_acc, _ = _m("paired_head_acc")
        ph_auc, _ = _m("paired_head_auc")
        pr_m, _ = _m("parse_rate")
        llm_row = {"classifier": "llm_icl_fewshot", "family": "LLM",
                   "cold_acc": acc_m, "cold_acc_std": acc_s,
                   "cold_auc": auc_m, "cold_auc_std": auc_s,
                   "infed_acc": None, "infed_auc": None,
                   "model": str(llm_clf_model), "seeds": list(seeds),
                   "parse_rate_mean": pr_m,
                   "paired_head": per_seed[0].get("paired_head"),
                   "paired_head_acc_mean": ph_acc, "paired_head_auc_mean": ph_auc,
                   "llm_calls": int(sum(r["llm_calls"] for r in per_seed)),
                   "per_seed": per_seed}
        rows.append(llm_row)
        if pr_m is not None and pr_m < 0.9:
            print("  !! parse_rate mean %.3f -- a low rate means unparsed rows fell back to p=0.5 "
                  "(scored class 0). This number describes the PARSER, not the model." % pr_m)

    pkey = "cold_acc" if primary == "acc" else "cold_auc"
    rows.sort(key=lambda r: -(r[pkey] if r[pkey] is not None else -1))
    # `seeds` applies to the CLASSICAL rows only -- the LLM row carries its own `seed` field.
    # Recording that explicitly because the old artifact advertised seeds [0..4] for every row,
    # which was false for the LLM row (it was always seed 0, unseeded from here).
    summary = {"exp": "exp_006", "task": task, "primary": primary, "n_llm_features": F.shape[1],
               "seeds": list(seeds), "seeds_apply_to": "classical rows only", **bmeta,
               "rows": rows}
    od = os.path.join(HERE, "experiments", "exp_006_classifiers_on_llm_feats")
    os.makedirs(od, exist_ok=True)
    fn = "metrics_%s.json" % task if bname == FB.default_bank_name(task) \
        else "metrics_%s__%s.json" % (task, bname)
    path = os.path.join(od, fn)

    # Refuse to downgrade a published artifact. The default CLI seeds are (0,1,2) while the paper
    # run used (0,1,2,3,4), so a casual smoke test silently replaced 5-seed numbers with 3-seed
    # ones -- I did exactly that once. Fewer seeds never overwrites more without --force.
    if os.path.exists(path) and not force:
        try:
            prev = json.load(open(path))
            if len(prev.get("seeds", [])) > len(seeds):
                raise SystemExit(
                    "refusing to overwrite %s: it has %d seeds, this run has %d. "
                    "Re-run with --nseeds %d, or pass --force if the downgrade is intended."
                    % (path, len(prev["seeds"]), len(seeds), len(prev["seeds"])))
        except (ValueError, OSError):
            pass                                    # unreadable prior artifact: fall through

    with open(path, "w") as f:
        json.dump(summary, f, indent=2)

    print("classifier      family     cold_acc  cold_auc  infed_acc infed_auc")
    for r in rows:
        print("  %-13s %-9s %-9s %-9s %-9s %s" % (
            r["classifier"], r["family"],
            "%.3f" % r["cold_acc"] if r["cold_acc"] is not None else "n/a",
            "%.3f" % r["cold_auc"] if r["cold_auc"] is not None else "n/a",
            "%.3f" % r["infed_acc"] if r.get("infed_acc") is not None else "n/a",
            "%.3f" % r["infed_auc"] if r.get("infed_auc") is not None else "n/a"))
    print("JSON ->", os.path.join(od, fn))
    return summary


if __name__ == "__main__":
    args = sys.argv[1:]
    task = next((a for a in args if a in ("milk", "tomato")), "milk")
    llm = args[args.index("--llm-clf") + 1] if "--llm-clf" in args else None
    bank = args[args.index("--bank") + 1] if "--bank" in args else None
    seeds = tuple(range(int(args[args.index("--nseeds") + 1]))) if "--nseeds" in args else (0, 1, 2)
    main(task=task, seeds=seeds, llm_clf_model=llm, bank=bank, force="--force" in args)
