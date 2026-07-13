"""Detached: random-partition control (R21), matched tray+random, 3 LLM methods + FedAvg ref, 3 seeds.
Console-less pythonw via a Windows Scheduled Task; multi-pass --resume self-heal. The FedAvg cells
(12) are typically already present from a --fedavg-only pass; this fills the 18 live LLM cells.
Writes 00_eda/random_partition_control.json (+ .log)."""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "00_eda", "random_partition_control.log")
FULL = os.path.join(ROOT, "00_eda", "random_partition_control.json")
EXPECTED = 30          # 2 partitions x (2 FedAvg + 3 LLM) x 3 seeds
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


log(f"==== random-partition start {time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} exe={sys.executable} ====")
env = dict(os.environ)
env["PYTHONPATH"] = ROOT
for attempt in range(MAX_PASSES):
    if done() >= EXPECTED:
        log(f"==== all {EXPECTED} cells present before pass {attempt} ====")
        break
    with open(LOG, "a", encoding="utf-8") as f:
        rc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "run_random_partition.py"),
             "--seeds", "3", "--resume", "--skip-preflight"],
            stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    log(f"==== pass {attempt} rc={rc} done={done()}/{EXPECTED} at {time.strftime('%H:%M:%S')} ====")
log(f"==== random-partition ALL DONE done={done()}/{EXPECTED} at {time.strftime('%H:%M:%S')} ====")
