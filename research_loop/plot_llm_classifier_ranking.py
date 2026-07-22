"""Standalone figure: every LLM-as-classifier method tried, ranked.

Scope is strictly "the LLM produces the prediction", in one of two ways:
  direct  -- the LLM reads feature values in context and emits the label itself
  rules   -- the LLM emits rules / a decision policy that a light model then applies
             (this is where the agent frameworks live: ExpeL, ReasoningBank, ExpeLBank,
             Mixture-of-Agents, OPRO, chain-of-thought, show-your-work)

Deliberately EXCLUDED (these are not the LLM classifying):
  - LLM feature generation feeding a classical head (exp_038 / llm_bank_svm)
  - the LUMIR 28-feature representation (a representation, not a classifier)
  - FedAvg / federated arms that merely ran inside an agent harness

One row per distinct method, taking that method's BEST cold-transfer score across harnesses,
which is the most charitable reading: even at its best, no variant reaches the classical ceiling.

Values are read from research_loop/inventory/method_inventory_full.csv so they stay traceable.
Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/plot_llm_classifier_ranking.py [outdir]
"""
from __future__ import annotations

import csv
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "research_loop", "inventory", "method_inventory_full.csv")
FIGS = os.path.join(ROOT, "paper", "figures")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 9,
    "axes.linewidth": 0.6, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0, "axes.titlesize": 10.5, "axes.axisbelow": True,
    "figure.dpi": 230, "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "pdf.fonttype": 42,
})
C_DIRECT, C_RULES, C_GOOD = "#7e57c2", "#b39ddb", "#2f8f9d"

TOM_MAJORITY = 0.54      # tomato is ~54% diseased -> predicting all-diseased scores this
TOM_CLASSICAL = 0.8887   # best classical cold transfer (B-spline + linear SVM)

# (exact CSV name, short label, tier). "rules" = LLM writes the rule, light model applies it.
SELECT = [
    ("llm_showwork (Zhou-style 4-replicate client split)", "Show-your-work rules", "rules"),
    ("expelbank (arnab harness)", "ExpeLBank (ExpeL & ReasoningBank)", "rules"),
    ("reasoningbank (arnab harness)", "ReasoningBank", "rules"),
    ("hybrid (rules+FedAvg hybrid aggregator)", "LLM rules & FedAvg hybrid", "rules"),
    ("rb_showwork (indices feature source)", "ReasoningBank show-your-work", "rules"),
    ("reasoningbank + OPRO prompt optimization", "ReasoningBank & OPRO", "rules"),
    ("expel (ExpeL aggregator)", "ExpeL", "rules"),
    ("llm + OPRO / token prompt optimization", "LLM & OPRO prompt opt.", "rules"),
    ("llm (LLMAggregator, Mixture-of-Agents)", "Mixture-of-Agents", "rules"),
    ("cluster (LLM cluster aggregator)", "LLM cluster aggregator", "rules"),
    ("rule_verification (ReasoningBank proposes -> federated logistic coefficients verify)",
     "ReasoningBank rule verification", "rules"),
    ("cot_llm (chain-of-thought LLM rule aggregator)", "Chain-of-thought aggregator", "rules"),
    ("llm_nofeat (LLM with no feature menu at all)", "In-context, no feature menu", "direct"),
    ("llm_icl_fewshot (LLM as direct in-context classifier)", "In-context, few-shot", "direct"),
    ("LUMIR base ICL head (SNV -> PCA-5, gpt-oss-120b few-shot)", "LUMIR in-context head", "direct"),
    ("Enhanced-LUMIR ICL head (28-rep all-engines, gpt-oss-120b few-shot)",
     "Enhanced-LUMIR in-context head", "direct"),
    ("llm_icl (in-context-learning LLM classifier)", "In-context, zero-shot", "direct"),
]


def load():
    by = {}
    for r in csv.DictReader(io.open(CSV, encoding="utf-8")):
        if r["tomato_acc"] not in ("", "None"):
            by.setdefault(r["name"], []).append(float(r["tomato_acc"]))
    out = []
    for name, lab, tier in SELECT:
        if name not in by:
            print("  !! not found in inventory:", name[:70])
            continue
        out.append((lab, max(by[name]), tier))       # best score for that method
    return sorted(out, key=lambda t: t[1])


def main(outdir=FIGS):
    data = load()
    labs = [d[0] for d in data]
    vals = [d[1] for d in data]
    cols = [C_DIRECT if d[2] == "direct" else C_RULES for d in data]
    y = np.arange(len(data))

    fig, ax = plt.subplots(figsize=(7.2, 0.30 * len(data) + 1.5))
    ax.axvspan(0.44, TOM_MAJORITY, color="#d9534f", alpha=0.075, zorder=0)
    ax.hlines(y, 0.44, vals, color="#d2d2d2", lw=1.0, zorder=1)
    ax.scatter(vals, y, s=52, color=cols, zorder=3, edgecolor="white", linewidth=0.7)
    for yi, v in zip(y, vals):
        ax.text(v + 0.006, yi, "%.3f" % v, va="center", fontsize=7.4, color="#3a3a3a")

    ax.axvline(TOM_MAJORITY, color="#b0413e", ls=(0, (4, 3)), lw=1.0, zorder=2)
    ax.axvline(TOM_CLASSICAL, color=C_GOOD, ls=(0, (4, 3)), lw=1.2, zorder=2)
    top = len(data) - 0.35
    ax.text(TOM_MAJORITY - 0.007, top, "majority class (0.54)", fontsize=7.6, color="#b0413e",
            ha="right", va="center")
    ax.text(TOM_CLASSICAL - 0.007, top, "best classical (0.889)", fontsize=7.6, color=C_GOOD,
            ha="right", va="center")

    ax.set_yticks(y); ax.set_yticklabels(labs)
    ax.set_xlim(0.44, 0.95); ax.set_ylim(-0.9, len(data) - 0.1)
    ax.set_xlabel("tomato cold-transfer accuracy (leave-one-tray-out)")
    ax.set_title("Every LLM-as-classifier method fails to reach the classical baseline")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=C_RULES, ms=7,
               label="LLM emits rules, a light model applies them"),
        Line2D([], [], marker="o", ls="", color=C_DIRECT, ms=7,
               label="LLM does the predicting itself (in context)")],
        frameon=False, loc="lower right", handletextpad=0.4, borderpad=0.3,
        bbox_to_anchor=(1.0, 0.015))

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#555555")
    ax.tick_params(length=3, width=0.6, colors="#333333")
    ax.grid(axis="x", color="#9aa0a6", alpha=0.22, linewidth=0.6)
    ax.set_axisbelow(True)

    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "fig_llm_classifier_ranking.%s" % ext)
        fig.savefig(p); print("wrote", p)
    plt.close(fig)
    nd = sum(1 for d in data if d[2] == "direct")
    print("methods: %d (direct=%d, rules=%d)" % (len(data), nd, len(data) - nd))
    print("best LLM-as-classifier %.4f vs best classical %.4f (gap %.4f)"
          % (max(vals), TOM_CLASSICAL, TOM_CLASSICAL - max(vals)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
