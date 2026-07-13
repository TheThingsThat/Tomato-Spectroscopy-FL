"""Detached runner: few-shot vs Auto-CoT IN-FEDERATION A/B (single seed, 6 aggregators + FedAvg).

Runs run_arnab_multiseed.py --seeds 1 twice — once --fewshot (label-only exemplars), once --cot
(Auto-CoT demos, with a larger client token budget so the reasoning+answer both fit) — each with
--resume and a multi-pass self-heal for transient per-cell errors. Launched via a console-less
pythonw Scheduled Task so it survives Claude Code session teardown.
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "00_eda", "prompting_ab.log")
EXPECTED = 7            # fedavg_logistic + 6 aggregators, single seed
MAX_PASSES = 3
RUNS = [
    ("fewshot", "arnab_multiseed_fewshot.json", ["--fewshot"]),
    ("cot",     "arnab_multiseed_cot.json",     ["--cot", "--client-max-tokens", "512"]),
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


log(f"==== prompting A/B start {time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} exe={sys.executable} ====")
env = dict(os.environ)
env["PYTHONPATH"] = ROOT
for label, fname, extra in RUNS:
    for attempt in range(MAX_PASSES):
        if done(fname) >= EXPECTED:
            log(f"==== {label}: all {EXPECTED} cells present before pass {attempt} ====")
            break
        with open(LOG, "a", encoding="utf-8") as f:
            rc = subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "run_arnab_multiseed.py"),
                 "--seeds", "1", "--resume", "--skip-preflight"] + extra,
                stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
        log(f"==== {label} pass {attempt} rc={rc} done={done(fname)}/{EXPECTED} "
            f"at {time.strftime('%H:%M:%S')} ====")
log(f"==== prompting A/B ALL DONE fewshot={done(RUNS[0][1])}/{EXPECTED} "
    f"cot={done(RUNS[1][1])}/{EXPECTED} at {time.strftime('%H:%M:%S')} ====")
