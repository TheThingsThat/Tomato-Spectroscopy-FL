"""B1 driver: benchmark the FULL representation panel, 23 heads x 5 seeds x both protocols.

0-API. Runs every registered representation through `exp_020_model_benchmark`, smallest first so
results accumulate early and a long tail cannot starve the cheap cells. `exp_020` resumes per
model, so an interrupted run picks up where it stopped.

The panel is the evidence for Claim B: LLM band-math features must be read against the standard
chemometric alternatives (SNV, SG derivatives, continuum removal, wavelets, the hand-built expert
index bank) and against brute-force enumeration -- not just against B-splines and raw.

Run:  PYTHONPATH=. .venv/bin/python research_loop/run_b1_panel.py [task ...]
"""
from __future__ import annotations

import sys
import time
import traceback

from research_loop.exp_020_model_benchmark import main as bench

# smallest first; the two "free" arms (known, wavelet) were implemented long ago and never run.
PANEL = [
    "bspline",          # 10   (already published -- reproduce as the panel's control)
    "known",            # 30   expert hand-built index bank      [never benchmarked]
    "gsmooth",          # 20                                     [never benchmarked]
    "smooth",           # 31                                     [never benchmarked]
    "raw",              # 256/300 (already published)
    "snv",              # 256/300  NEW
    "contrem",          # 256/300  NEW
    "sg1",              # 256/300  NEW
    "sg2",              # 256/300  NEW
    "wavelet",          # ~256/298                               [never benchmarked]
    "dsl_bank",         # 486/576 (already published)
    "pairwise_brute",   # 1890/2460 NEW -- the R41/R43 control, the long pole
]


def run(tasks=("tomato", "milk"), nseeds=5):
    t_all = time.time()
    for task in tasks:
        for rep in PANEL:
            t0 = time.time()
            print("\n" + "=" * 78, flush=True)
            print("B1 PANEL  task=%s  rep=%s" % (task, rep), flush=True)
            print("=" * 78, flush=True)
            try:
                bench(task=task, rep=rep, which="all", nseeds=nseeds)
                print("[B1] %s/%s done in %.0fs" % (task, rep, time.time() - t0), flush=True)
            except Exception:
                # One bad cell must not abort the panel -- record and continue.
                print("[B1] %s/%s FAILED:\n%s" % (task, rep, traceback.format_exc()), flush=True)
    print("\n[B1] panel finished in %.0fs" % (time.time() - t_all), flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a in ("tomato", "milk")]
    run(tuple(args) if args else ("tomato", "milk"))
