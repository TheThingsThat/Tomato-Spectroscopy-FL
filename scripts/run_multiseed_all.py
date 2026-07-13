"""Detached orchestrator for the multiseed run: cold then in-fed, both --resume.

Launched by pythonw.exe (NO console) via a Windows Scheduled Task, so it survives BOTH
Claude Code session teardown AND the console CTRL+C that killed the earlier powershell
wrapper (0xC000013A). Idempotent + checkpointed — safe to fire repeatedly (the task's
restart-on-failure self-heals).
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "00_eda", "multiseed_detached.log")


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(m + "\n")


log(f"==== orchestrator start {time.strftime('%H:%M:%S')} pid={os.getpid()} exe={sys.executable} ====")
env = dict(os.environ)
env["PYTHONPATH"] = ROOT
for script in ("run_multiseed.py", "run_arnab_multiseed.py"):
    with open(LOG, "a", encoding="utf-8") as f:
        rc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", script),
             "--resume", "--skip-preflight", "--seeds", "3"],
            stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    log(f"==== {script} exited rc={rc} at {time.strftime('%H:%M:%S')} ====")
log(f"==== orchestrator ALL DONE {time.strftime('%H:%M:%S')} ====")
