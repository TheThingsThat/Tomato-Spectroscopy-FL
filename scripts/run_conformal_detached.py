"""Detached: conformal cold + in-fed, single seed, rule base for llm/reasoningbank/expel/expelbank
(+ FedAvg-logistic reference). Console-less pythonw via a Windows Scheduled Task; multi-pass
--resume self-heal. Writes 00_eda/conformal_full.json."""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "00_eda", "conformal_full.log")
FULL = os.path.join(ROOT, "00_eda", "conformal_full.json")
EXPECTED = 120         # (4 aggregators + logistic) x 4 trays x 2 protocols x 3 seeds
MAX_PASSES = 5


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(m + "\n")


def done():
    try:
        with open(FULL, encoding="utf-8") as f:
            return len(json.load(f).get("cells", {}))
    except Exception:
        return 0


log(f"==== conformal start {time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} exe={sys.executable} ====")
env = dict(os.environ)
env["PYTHONPATH"] = ROOT
for attempt in range(MAX_PASSES):
    if done() >= EXPECTED:
        log(f"==== all {EXPECTED} cells present before pass {attempt} ====")
        break
    with open(LOG, "a", encoding="utf-8") as f:
        rc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "run_conformal.py"),
             "--seeds", "3", "--protocol", "both",
             "--aggregators", "llm", "reasoningbank", "expel", "expelbank",
             "--bases", "rule", "prob", "--resume", "--skip-preflight"],
            stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    log(f"==== pass {attempt} rc={rc} done={done()}/{EXPECTED} at {time.strftime('%H:%M:%S')} ====")
log(f"==== conformal ALL DONE done={done()}/{EXPECTED} at {time.strftime('%H:%M:%S')} ====")
