"""Generate the multiseed visualizations:
  1. training_trajectory.png/svg — per-round validation accuracy (the loop's training
     signal) for each aggregator, mean +/- SD over seeds (in-federation runs, which
     carry per-round history).
  2. multiseed_comparison.png/svg — final mean +/- SD per aggregator, cold + in-fed,
     vs the FedAvg-logistic bar.
"""
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDA = os.path.join(ROOT, "00_eda")
FIG = os.path.join(EDA, "figures")
os.makedirs(FIG, exist_ok=True)

AGGS = ["cluster", "hybrid", "llm", "expel", "reasoningbank", "expelbank"]
COL = dict(zip(AGGS, ["#9e9e9e", "#ff9800", "#2196f3", "#4caf50", "#e91e63", "#7b1fa2"]))

cold = json.load(open(os.path.join(EDA, "multiseed.json")))
infed = json.load(open(os.path.join(EDA, "arnab_multiseed.json")))["cells"]

# ---------- 1. training trajectory (per-round val_acc) ----------
fig, ax = plt.subplots(figsize=(8.5, 5.2))
for a in AGGS:
    per_round = defaultdict(list)
    for k, c in infed.items():
        if k.startswith(a + "_s") and c.get("history"):
            for h in c["history"]:
                per_round[h["round"]].append(h["val_acc"])
    rounds = sorted(per_round)
    if not rounds:
        continue
    mean = np.array([np.mean(per_round[r]) for r in rounds])
    sd = np.array([np.std(per_round[r]) for r in rounds])
    ax.plot(rounds, mean, marker="o", color=COL[a], label=a, lw=2)
    ax.fill_between(rounds, mean - sd, mean + sd, color=COL[a], alpha=0.13)
ax.set_xlabel("refinement round")
ax.set_ylabel("validation accuracy (loop's per-round training signal)")
ax.set_title("Training trajectory — per-round accuracy by aggregator\n(in-federation, mean ± SD over seeds)")
ax.set_xticks(range(1, 5))
ax.grid(alpha=0.3)
ax.legend(title="aggregator", ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "training_trajectory.png"), dpi=140)
plt.savefig(os.path.join(FIG, "training_trajectory.svg"))
plt.close()

# ---------- 2. final mean +/- SD comparison (cold + in-fed) ----------
def cold_stats(a):
    ms = [c["mean"] for k, c in cold["cells"].items() if k.startswith(a + "_s") and "mean" in c]
    return (np.mean(ms), np.std(ms)) if ms else (np.nan, 0)

def infed_stats(a):
    v = [c["general_acc"] for k, c in infed.items() if k.startswith(a + "_s") and "general_acc" in c]
    return (np.mean(v), np.std(v)) if v else (np.nan, 0)

x = np.arange(len(AGGS)); w = 0.38
cm = [cold_stats(a) for a in AGGS]; im = [infed_stats(a) for a in AGGS]
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.bar(x - w / 2, [m for m, _ in cm], w, yerr=[s for _, s in cm], capsize=3,
       color="#90caf9", label="cold LOTO (headline)")
ax.bar(x + w / 2, [m for m, _ in im], w, yerr=[s for _, s in im], capsize=3,
       color="#a5d6a7", label="in-federation")
ax.axhline(0.738, ls="--", color="#1565c0", lw=1.4, label="FedAvg-logistic cold (0.738)")
ax.axhline(0.836, ls=":", color="#2e7d32", lw=1.4, label="FedAvg-logistic in-fed (0.836)")
ax.set_xticks(x); ax.set_xticklabels(AGGS, rotation=15)
ax.set_ylabel("accuracy (mean ± SD over seeds)")
ax.set_ylim(0.45, 0.9)
ax.set_title("Multiseed aggregator comparison — cold vs in-federation")
ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "multiseed_comparison.png"), dpi=140)
plt.savefig(os.path.join(FIG, "multiseed_comparison.svg"))
plt.close()

print("wrote:", os.path.join(FIG, "training_trajectory.png"))
print("wrote:", os.path.join(FIG, "multiseed_comparison.png"))
