"""Figure: the LLM-as-classifier fails across every variant tried, not just one.

(a) ACROSS THE BOARD -- every LLM-as-classifier variant in the project inventory, ranked. Two tiers:
    when the LLM emits RULES that a classical model applies it is mediocre; when the LLM does the
    predicting ITSELF (in-context) it falls to the majority-class baseline. No variant reaches the
    classical ceiling.
(b) IT IS NOT THE FEATURES -- the same LLM feature values, read by 8 classical heads, score far higher.
(c) THE MECHANISM -- with more target labels the in-context classifier's recall goes to zero and its
    specificity to one: it stops predicting the positive class at all.

Numbers: method_inventory_full.csv (verified inventory), exp_006 metrics, 00_eda/fewshot_curve.json.
Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/plot_icl_failure_broad.py [outdir]
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "paper", "figures")
CSV = os.path.join(ROOT, "research_loop", "inventory", "method_inventory_full.csv")
EXP6 = os.path.join(ROOT, "research_loop", "experiments", "exp_006_classifiers_on_llm_feats")
EDA = os.path.join(ROOT, "00_eda")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 8,
    "axes.linewidth": 0.5, "axes.labelsize": 8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8, "axes.titlesize": 8.6, "axes.axisbelow": True,
    "figure.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})
C_GOOD, C_BAD, C_NEUT = "#2f8f9d", "#8a63b8", "#9aa0a6"
C_RULES = "#b39ddb"          # LLM emits rules -> lighter purple
KS = [0, 2, 5, 10, 20]

# curated short labels; values still come from the CSV so they stay traceable
SHORT = {
    "llm_nofeat (LLM with no feature menu at all)": "no feature menu",
    "llm_icl_fewshot (LLM as direct in-context classifier)": "in-context few-shot",
    "LUMIR base ICL head (SNV -> PCA-5, gpt-oss-120b few-shot)": "LUMIR ICL head",
    "Enhanced-LUMIR ICL head (28-rep all-engines, gpt-oss-120b few-shot)": "Enhanced-LUMIR ICL",
    "llm_icl (in-context-learning LLM classifier)": "in-context, zero-shot",
    "llm_showwork (Zhou-style 4-replicate client split)": "show-your-work (Zhou split)",
    "llm_showwork (PRI-anchored)": "show-your-work (PRI)",
    "rule verification (transfer-safe rule filter)": "rule-verification filter",
    "llm_showwork (indices feature source)": "show-your-work (indices)",
    "hybrid (rules+FedAvg hybrid aggregator)": "rules + FedAvg hybrid",
    "rb_showwork (indices feature source)": "ReasoningBank (indices)",
    "llm_showwork (static feature menu)": "show-your-work (static)",
    "rb_showwork (disease-specific static features)": "ReasoningBank (disease-specific)",
    "llm + OPRO / token prompt optimization": "LLM + OPRO prompt opt.",
    "llm (pure LLM rule aggregator)": "pure LLM rule aggregator",
    "cluster (LLM cluster aggregator)": "LLM cluster aggregator",
    "rb_showwork (static menu)": "ReasoningBank (static)",
    "llm_cot (random_partition_control)": "chain-of-thought (rand. part.)",
    "cot_llm (chain-of-thought LLM rule aggregator)": "chain-of-thought aggregator",
}
DIRECT = re.compile(r"\bicl\b|in-context|nofeat|no feature menu", re.I)

TOM_MAJORITY = 0.54     # tomato is ~54% diseased -> all-diseased scores this
TOM_CLASSICAL = 0.8887  # best classical cold-transfer (B-spline + linear SVM)


def _clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#555555")
    ax.tick_params(length=2.5, width=0.5, colors="#333333")
    if grid:
        ax.grid(axis=grid, color="#9aa0a6", alpha=0.22, linewidth=0.5)
        ax.set_axisbelow(True)


def load_variants():
    """Distinct LLM-as-classifier variants with a cold-transfer tomato accuracy."""
    rows = list(csv.DictReader(io.open(CSV, encoding="utf-8")))
    out, seen = [], set()
    for r in rows:
        if (r.get("family") or "") != "llm-classifier":
            continue
        if r["tomato_acc"] in ("", "None") or "cold" not in (r.get("protocol") or "").lower():
            continue
        lab = SHORT.get(r["name"])
        if lab is None or lab in seen:          # skip duplicate aliases of the same method
            continue
        seen.add(lab)
        out.append((lab, float(r["tomato_acc"]), "direct" if DIRECT.search(r["name"]) else "rules"))
    return sorted(out, key=lambda t: t[1])


def main(outdir):
    variants = load_variants()
    d6 = {t: json.load(open(os.path.join(EXP6, "metrics_%s.json" % t))) for t in ("milk", "tomato")}
    cells = json.load(open(os.path.join(EDA, "fewshot_curve.json")))["cells"]
    def g(m, f):
        return [cells["%s|Tray1|k%d" % (m, k)][f]["mean"] for k in KS]

    fig = plt.figure(figsize=(7.6, 3.15))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.42, 1.0], height_ratios=[1, 1],
                          wspace=0.42, hspace=1.05)
    ax = fig.add_subplot(gs[:, 0])       # (a) spans both rows
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])

    # ---------------------------------------------------------------- (a) across the board
    y = np.arange(len(variants))
    labs = [v[0] for v in variants]
    vals = [v[1] for v in variants]
    cols = [C_BAD if v[2] == "direct" else C_RULES for v in variants]
    ax.axvspan(0.44, TOM_MAJORITY, color="#d9534f", alpha=0.07, zorder=0)
    ax.hlines(y, 0.44, vals, color="#cfcfcf", lw=0.8, zorder=1)
    ax.scatter(vals, y, s=26, color=cols, zorder=3, edgecolor="white", linewidth=0.5)
    ax.axvline(TOM_MAJORITY, color="#b0413e", ls=(0, (4, 3)), lw=0.8, zorder=2)
    ax.axvline(TOM_CLASSICAL, color=C_GOOD, ls=(0, (4, 3)), lw=1.0, zorder=2)
    ax.text(TOM_MAJORITY - 0.006, len(variants) - 0.4, "majority class", fontsize=6.2,
            color="#b0413e", ha="right", va="center")
    ax.text(TOM_CLASSICAL - 0.008, len(variants) - 0.4, "best classical (0.889)", fontsize=6.2,
            color=C_GOOD, ha="right", va="center")
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=5.9)
    ax.set_xlim(0.44, 0.94); ax.set_ylim(-0.8, len(variants) - 0.2)
    ax.set_xlabel("tomato cold-transfer accuracy")
    ax.set_title("(a) Every LLM-as-classifier variant tried ($n=%d$)" % len(variants))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C_RULES, ms=5,
                              label="LLM emits rules, classical model applies them"),
                       Line2D([], [], marker="o", ls="", color=C_BAD, ms=5,
                              label="LLM does the predicting itself")],
              frameon=False, loc="lower right", handletextpad=0.3, borderpad=0.2,
              bbox_to_anchor=(1.0, 0.02))
    _clean(ax, grid="x")

    # ---------------------------------------------------------------- (b) not the features
    for i, task in enumerate(("milk", "tomato")):
        pk = "cold_auc" if task == "milk" else "cold_acc"
        cls = [r[pk] for r in d6[task]["rows"] if r["family"] == "classical" and r[pk] is not None]
        icl = [r[pk] for r in d6[task]["rows"] if r["family"] == "LLM"][0]
        ax2.scatter(i + np.linspace(-0.07, 0.07, len(cls)), cls, s=13, facecolor="none",
                    edgecolor=C_NEUT, linewidth=0.85, zorder=3,
                    label="classical head, same features" if i == 0 else None)
        ax2.scatter([i], [icl], s=40, marker="X", color=C_BAD, zorder=4,
                    label="LLM in context" if i == 0 else None)
        ax2.annotate("", xy=(i + 0.24, max(cls)), xytext=(i + 0.24, icl),
                     arrowprops=dict(arrowstyle="<->", color="#6b6b6b", lw=0.7))
        ax2.text(i + 0.28, (max(cls) + icl) / 2, "$-$%.2f" % (max(cls) - icl), fontsize=6.2,
                 color="#4a4a4a", va="center")
    ax2.axhline(0.5, color="#c0c0c0", ls=(0, (4, 3)), lw=0.7)
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["milk\n(AUC)", "tomato\n(acc)"], fontsize=6.6)
    ax2.set_xlim(-0.45, 1.62); ax2.set_ylim(0.45, 0.82)
    ax2.set_ylabel("score", fontsize=7.2)
    ax2.set_title("(b) It is not the features", fontsize=8.0)
    ax2.legend(frameon=False, fontsize=5.9, loc="upper center", bbox_to_anchor=(0.5, -0.30),
               handletextpad=0.2, borderpad=0.15, ncol=1, labelspacing=0.25)
    _clean(ax2)

    # ---------------------------------------------------------------- (c) mechanism
    mk = dict(ms=3.2, lw=1.3, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
    ax3.plot(KS, g("llm_icl", "recall"), marker="s", color=C_BAD, label="LLM recall", **mk)
    ax3.plot(KS, g("llm_icl", "specificity"), marker="o", color=C_BAD, ls=(0, (3, 2)),
             label="LLM specificity", **mk)
    ax3.plot(KS, g("local_logit", "recall"), marker="o", color=C_GOOD, label="logistic recall", **mk)
    ax3.annotate("recall $\\to$ 0", xy=(20, 0.0), xytext=(12.5, 0.23), fontsize=6.2, color="#4a4a4a",
                 ha="center", arrowprops=dict(arrowstyle="->", color="#6b6b6b", lw=0.7))
    ax3.set_xticks(KS); ax3.set_ylim(-0.07, 1.12)
    ax3.set_xlabel("target labels revealed $k$", fontsize=7.2)
    ax3.set_ylabel("rate", fontsize=7.2)
    ax3.set_title("(c) It collapses to the majority class", fontsize=8.0)
    ax3.legend(frameon=False, fontsize=5.9, loc="center right", handletextpad=0.3, borderpad=0.15)
    _clean(ax3)

    os.makedirs(outdir, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(outdir, "llm_classifier_fails_across_board.%s" % ext)
        fig.savefig(p)
        print("wrote", p)
    plt.close(fig)
    print("variants plotted: %d (direct=%d, rules=%d)" % (
        len(variants), sum(1 for v in variants if v[2] == "direct"),
        sum(1 for v in variants if v[2] == "rules")))
    print("best LLM-as-classifier: %.4f  vs best classical %.4f" % (max(v[1] for v in variants), TOM_CLASSICAL))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
