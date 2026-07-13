"""Detached: the UNIFIED BENCHMARK (R24) live LLM arm. Console-less pythonw via a Windows Scheduled Task;
multi-pass --resume self-heal. Dense/ref/hybrid cells (60) are typically already present from a --no-llm
pass; this fills the 36 live LLM cells (reasoningbank/cot_llm/expelbank x 4 protocols x 3 seeds).
Writes 00_eda/unified_benchmark.json (+ .log)."""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "00_eda", "unified_benchmark.log")
FULL = os.path.join(ROOT, "00_eda", "unified_benchmark.json")
EXPECTED = 96          # 8 methods x 4 protocols x 3 seeds
MAX_PASSES = 6


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(m + "\n")


def done():
    try:
        with open(FULL, encoding="utf-8") as f:
            return len(json.load(f).get("cells", {}))
    except Exception:
        return 0


log(f"==== unified-benchmark start {time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} exe={sys.executable} ====")
env = dict(os.environ)
env["PYTHONPATH"] = ROOT
for attempt in range(MAX_PASSES):
    if done() >= EXPECTED:
        log(f"==== all {EXPECTED} cells present before pass {attempt} ====")
        break
    with open(LOG, "a", encoding="utf-8") as f:
        rc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "run_unified_benchmark.py"),
             "--seeds", "3", "--resume", "--skip-preflight"],
            stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    log(f"==== pass {attempt} rc={rc} done={done()}/{EXPECTED} at {time.strftime('%H:%M:%S')} ====")
log(f"==== unified-benchmark ALL DONE done={done()}/{EXPECTED} at {time.strftime('%H:%M:%S')} ====")
