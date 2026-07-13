"""Detached: four CLIENT x AGGREGATOR prompting combos, in-fed, single seed, hybrid+llm only.

Aggregator prompting applies only to hybrid/llm, so we restrict to those two (+ FedAvg ref); the
other aggregators under client-only prompting are already covered by the earlier fewshot/cot runs.
CoT-on-the-client configs get a 512-token client budget so reasoning+answer fit. Each config runs
--resume with a multi-pass self-heal. Launched via a console-less pythonw Scheduled Task.
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "00_eda", "prompting_combo.log")
EXPECTED = 3            # fedavg_logistic + hybrid + llm
MAX_PASSES = 3
RUNS = [
    ("fewshot+aggfewshot", "arnab_multiseed_fewshot_aggfewshot.json", ["--fewshot", "--agg-fewshot"]),
    ("cot+aggcot",         "arnab_multiseed_cot_aggcot.json",
     ["--cot", "--agg-cot", "--client-max-tokens", "512"]),
    ("fewshot+aggcot",     "arnab_multiseed_fewshot_aggcot.json",     ["--fewshot", "--agg-cot"]),
    ("cot+aggfewshot",     "arnab_multiseed_cot_aggfewshot.json",
     ["--cot", "--agg-fewshot", "--client-max-tokens", "512"]),
]


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(m + "\n")


def done(fname):
    try:
        with open(os.path.join(ROOT, "00_eda", fname), encoding="utf-8") as f:
            return len(json.load(f).get("cells", {}))
    except Exception:
        return 0


log(f"==== combo start {time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} exe={sys.executable} ====")
env = dict(os.environ)
env["PYTHONPATH"] = ROOT
for label, fname, extra in RUNS:
    for attempt in range(MAX_PASSES):
        if done(fname) >= EXPECTED:
            log(f"==== {label}: {EXPECTED} cells present before pass {attempt} ====")
            break
        with open(LOG, "a", encoding="utf-8") as f:
            rc = subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "run_arnab_multiseed.py"),
                 "--seeds", "1", "--aggregators", "hybrid", "llm", "--resume", "--skip-preflight"] + extra,
                stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
        log(f"==== {label} pass {attempt} rc={rc} done={done(fname)}/{EXPECTED} "
            f"at {time.strftime('%H:%M:%S')} ====")
log(f"==== combo ALL DONE at {time.strftime('%H:%M:%S')} ====")
