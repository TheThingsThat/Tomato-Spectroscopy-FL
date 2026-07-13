"""Live progress monitor for the detached multiseed run (reads the JSON checkpoints).

Run in your own terminal (no PYTHONPATH needed):
    python scripts/watch_progress.py        # Ctrl+C to stop

Refreshes every 15s. Shows, per aggregator, how many seeds are done vs expected, the
cell currently running, and the scheduled-task state.
"""
import json
import os
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "00_eda")

SPECS = [
    ("multiseed.json", "COLD (LOTO)", "mean", "folds",
     {"cluster": 5, "hybrid": 5, "llm": 5, "expel": 5, "reasoningbank": 3, "expelbank": 3}),
    ("arnab_multiseed.json", "IN-FED", "general_acc", None,
     {"cluster": 3, "hybrid": 3, "llm": 3, "expel": 3, "reasoningbank": 3, "expelbank": 3,
      "fedavg_logistic": 3}),
]


def bar(done, total, width=12):
    n = int(round(width * done / total)) if total else 0
    return "[" + "#" * n + "." * (width - n) + "]"


while True:
    os.system("cls" if os.name == "nt" else "clear")
    print(f"=== Tomato multiseed — live progress   {time.strftime('%H:%M:%S')} ===")
    grand_done = grand_tot = 0
    for fn, label, donekey, partkey, expected in SPECS:
        f = os.path.join(ROOT, fn)
        print(f"\n--- {label} ---")
        cells = {}
        if os.path.exists(f):
            try:
                cells = json.load(open(f)).get("cells", {})
            except Exception:
                print("  (checkpoint mid-write, retrying next tick)")
        for agg, exp in expected.items():
            done = sum(1 for k, v in cells.items()
                       if k.rsplit("_s", 1)[0] == agg and donekey in v)
            running = ""
            if partkey:
                for k, v in cells.items():
                    if k.rsplit("_s", 1)[0] == agg and donekey not in v and v.get(partkey):
                        running = f"  <- running {k} ({len(v[partkey])}/4 folds)"
            grand_done += min(done, exp); grand_tot += exp
            print(f"  {agg:15s} {bar(done, exp)} {done}/{exp}{running}")
    pct = 100 * grand_done / grand_tot if grand_tot else 0
    print(f"\n  OVERALL: {grand_done}/{grand_tot} cells  ({pct:.0f}%)")
    print("  (refresh 15s — Ctrl+C to stop)")
    time.sleep(15)
