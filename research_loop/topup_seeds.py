"""Close final-gate point 3: accumulate >=5 CLEAN seeds for every LLM number. LIVE, RESUMABLE.

Gate 3 of TODO_CLAIMS_PROGRAM.md: "No LLM number in the paper lacks a non-null `parse_rate` AND
>=5 seeds." Nine groups are under the bar.

WHY THIS IS A DRIVER AND NOT A ONE-SHOT RE-RUN. Over this session the NaviGator proxy has killed or
degraded long runs five separate times (B8 mid-run, B9 twice, an a3 cell downgraded by a transient
400, plus scattered 400s inside otherwise-good runs). A single 300-call job would almost certainly
die partway. So progress is made MONOTONIC instead:

  * every seed writes its own artifact, so a death costs at most one seed;
  * a seed already CLEAN (parse_rate >= 0.95) is never re-run;
  * the underlying runners refuse to overwrite a cleaner artifact with a dirtier one, so a
    transient failure cannot undo earned progress.

Re-invoke until `final_gate.py` reports point 3 PASS. Each invocation only does what is left.

Run:  PYTHONPATH=. .venv/bin/python research_loop/topup_seeds.py [--target 5] [--max-seeds 12]
Then: PYTHONPATH=. .venv/bin/python research_loop/final_gate.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDA = os.path.join(REPO, "00_eda")
CLEAN = 0.95


def clean_seeds(pattern):
    """Seeds whose artifact matching `pattern` has parse_rate >= CLEAN."""
    out = set()
    for p in glob.glob(os.path.join(EDA, pattern)):
        if ".PRE-GUARD." in p or ".DEGRADED-" in p or ".LOWER-PARSE-RATE." in p:
            continue
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if (d.get("parse_rate") or 0) >= CLEAN and d.get("seed") is not None:
            out.add(int(d["seed"]))
    return out


def report():
    rows = []
    for task in ("tomato", "milk"):
        rows.append(("a3:%s" % task, clean_seeds("a3_infed_icl_%s_*_s*.json" % task)))
    for bank in ("tomato_persisted", "tomato_union"):
        rows.append(("a5:%s" % bank,
                     clean_seeds("a5_bank_reconcile_*_%s_s*.json" % bank)))
    for m in ("gpt-oss-20b", "gemma-4-31b-it", "llama-3.3-70b-instruct",
              "gpt-oss-120b", "nemotron-3-super-120b-a12b"):
        rows.append(("a6:%s" % m, clean_seeds("a6_ladder_%s_s*.json" % m)))
    return rows


def main(target=5, max_seeds=12):
    print("=== gate-3 top-up (target %d clean seeds/group) ===" % target, flush=True)
    for name, have in report():
        print("  %-40s %d clean %s" % (name, len(have), sorted(have)), flush=True)
    print(flush=True)

    from research_loop.run_a3_infed_icl import run as a3_run
    from research_loop.run_a5_bank_reconcile import run as a5_run
    from research_loop.run_a6_model_ladder import LADDER
    from research_loop import feature_banks as FB
    from research_loop.llm_classifier import llm_icl_cold
    from research_loop.sweep import load_task
    from tomato_fl.discovery.program import column
    from tomato_fl.run_io import atomic_write, resolve_out, run_tag
    import numpy as np

    # ---- A3: in-fed, both tasks ----
    for task in ("tomato", "milk"):
        have = clean_seeds("a3_infed_icl_%s_*_s*.json" % task)
        need = [s for s in range(max_seeds) if s not in have][:max(0, target - len(have))]
        for s in need:
            print("[a3:%s] seed %d" % (task, s), flush=True)
            try:
                a3_run(task, seeds=(s,))
            except Exception:
                print("  FAILED:\n%s" % traceback.format_exc()[-400:], flush=True)

    # ---- A5: both banks ----
    for bank in ("tomato_persisted", "tomato_union"):
        have = clean_seeds("a5_bank_reconcile_*_%s_s*.json" % bank)
        need = [s for s in range(max_seeds) if s not in have][:max(0, target - len(have))]
        if not need:
            continue
        import research_loop.run_a5_bank_reconcile as A5
        saved, A5.BANKS = A5.BANKS, [bank]
        for s in need:
            print("[a5:%s] seed %d" % (bank, s), flush=True)
            try:
                a5_run(seeds=(s,))
            except Exception:
                print("  FAILED:\n%s" % traceback.format_exc()[-400:], flush=True)
        A5.BANKS = saved

    # ---- A6: the ladder, per model ----
    X, y, g, wl, _ = load_task("tomato")
    progs, bmeta = FB.load_bank("tomato_union", X, wl)
    F = np.column_stack([column(p, X, wl) for p in progs])
    for model, family, size_b in LADDER:
        have = clean_seeds("a6_ladder_%s_s*.json" % model)
        need = [s for s in range(max_seeds) if s not in have][:max(0, target - len(have))]
        for s in need:
            print("[a6:%s] seed %d" % (model, s), flush=True)
            try:
                r = llm_icl_cold("tomato", F, y, g, None, model=model, seed=s, n_per_fold=16)
            except Exception:
                print("  FAILED:\n%s" % traceback.format_exc()[-300:], flush=True)
                continue
            r.update(bmeta)
            r.update({"family": family, "size_b": size_b})
            path = resolve_out("a6_ladder", run_tag(model=model, seed=s))
            # never downgrade an existing cleaner cell
            if os.path.exists(path):
                try:
                    if (json.load(open(path)).get("parse_rate") or 0) > r["parse_rate"]:
                        print("  kept cleaner existing cell", flush=True)
                        continue
                except (ValueError, OSError):
                    pass
            atomic_write(path, r)
            print("  acc=%.4f head=%s parse=%.3f" % (
                r["cold_acc"], r.get("paired_head_acc"), r["parse_rate"]), flush=True)

    print("\n=== after this pass ===", flush=True)
    done = True
    for name, have in report():
        ok = len(have) >= target
        done &= ok
        print("  %-40s %d clean %s" % (name, len(have), "OK" if ok else "<-- still short"), flush=True)
    print("\n%s" % ("ALL GROUPS AT TARGET." if done else
                    "Re-invoke to continue; progress is monotonic."), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    t = int(a[a.index("--target") + 1]) if "--target" in a else 5
    m = int(a[a.index("--max-seeds") + 1]) if "--max-seeds" in a else 12
    main(target=t, max_seeds=m)
