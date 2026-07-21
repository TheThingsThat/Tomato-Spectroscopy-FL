"""Figure: how the LLM-as-classifier fails. Reads only saved artifacts (0-API, fully regenerable).

Three panels, one question each:
  (a) is it the features?  -> no: 8 classical heads read the SAME LLM feature values far better
  (b) is it the labels?    -> no: given up to 20 target labels it stays at chance while a logistic climbs
  (c) so what does it do?  -> it collapses to the majority class (recall -> 0, specificity -> 1)

Sources: research_loop/experiments/exp_006_classifiers_on_llm_feats/metrics_{milk,tomato}.json
         00_eda/fewshot_curve.json  (cells: {method}|Tray1|k{0,2,5,10,20})

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/plot_icl_failure.py [outdir]
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "research_loop", "experiments", "exp_006_classifiers_on_llm_feats")
EDA = os.path.join(ROOT, "00_eda")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8,
    "axes.linewidth": 0.5, "axes.labelsize": 8, "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
    "legend.fontsize": 7.0, "axes.titlesize": 8.6, "axes.axisbelow": True,
    "figure.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
})
C_GOOD, C_BAD, C_NEUT = "#2f8f9d", "#8a63b8", "#9aa0a6"
KS = [0, 2, 5, 10, 20]


def _clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#555555")
    ax.tick_params(length=2.5, width=0.5, colors="#333333")
    ax.grid(axis=grid, color="#9aa0a6", alpha=0.22, linewidth=0.5)
    ax.set_axisbelow(True)


def load_heads():
    """(task, primary key) -> (classical scores, icl score)."""
    out = {}
    for task, pk in (("milk", "cold_auc"), ("tomato", "cold_acc")):
        d = json.load(open(os.path.join(EXP, "metrics_%s.json" % task)))
        cls = [r[pk] for r in d["rows"] if r["family"] == "classical" and r[pk] is not None]
        icl = [r[pk] for r in d["rows"] if r["family"] == "LLM"][0]
        out[task] = (sorted(cls), icl, pk)
    return out


def load_curve():
    cells = json.load(open(os.path.join(EDA, "fewshot_curve.json")))["cells"]
    def g(method, field):
        return [cells["%s|Tray1|k%d" % (method, k)][field]["mean"] for k in KS]
    return g


def main(outdir):
    heads, g = load_heads(), load_curve()
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.25), gridspec_kw={"width_ratios": [1.0, 1.05, 1.05]})

    # ---------------------------------------------------------------- (a) same features, different reader
    ax = axes[0]
    for i, task in enumerate(("milk", "tomato")):
        cls, icl, pk = heads[task]
        x = i + np.zeros(len(cls))
        ax.scatter(x + np.linspace(-0.07, 0.07, len(cls)), cls, s=16, facecolor="none",
                   edgecolor=C_NEUT, linewidth=0.9, zorder=3,
                   label="classical head on the same features" if i == 0 else None)
        ax.scatter([i], [icl], s=48, marker="X", color=C_BAD, zorder=4,
                   label="LLM classifies in context" if i == 0 else None)
        ax.annotate("", xy=(i + 0.26, max(cls)), xytext=(i + 0.26, icl),
                    arrowprops=dict(arrowstyle="<->", color="#6b6b6b", lw=0.7))
        ax.text(i + 0.30, (max(cls) + icl) / 2, "$-$%.2f" % (max(cls) - icl), fontsize=7,
                color="#4a4a4a", va="center")
    ax.axhline(0.5, color="#c0c0c0", ls=(0, (4, 3)), lw=0.7, zorder=1)
    ax.text(-0.42, 0.508, "chance", fontsize=6.4, color="#8a8a8a")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["milk\n(AUC)", "tomato\n(accuracy)"])
    ax.set_xlim(-0.5, 1.65); ax.set_ylim(0.44, 0.82)
    ax.set_ylabel("cold-transfer score")
    ax.set_title("(a) It is not the features")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), handletextpad=0.3)
    _clean(ax)

    # ---------------------------------------------------------------- (b) target labels do not help
    ax2 = axes[1]
    mk = dict(ms=3.6, lw=1.5, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
    ax2.plot(KS, g("local_logit", "acc"), marker="o", color=C_GOOD, label="logistic on the same labels", **mk)
    ax2.plot(KS, g("llm_icl", "acc"), marker="s", color=C_BAD, label="LLM in context", **mk)
    ax2.plot(KS, g("global", "acc"), marker="^", color=C_NEUT, label="no adaptation", **mk)
    ax2.axhline(0.5, color="#c0c0c0", ls=(0, (4, 3)), lw=0.7, zorder=1)
    ax2.set_xticks(KS); ax2.set_ylim(0.42, 0.92)
    ax2.set_xlabel("labels revealed from the shifted client $k$"); ax2.set_ylabel("accuracy")
    ax2.set_title("(b) It is not the labels")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), handletextpad=0.3)
    _clean(ax2)

    # ---------------------------------------------------------------- (c) majority-class collapse
    ax3 = axes[2]
    ax3.plot(KS, g("llm_icl", "recall"), marker="s", color=C_BAD, label="LLM recall", **mk)
    ax3.plot(KS, g("llm_icl", "specificity"), marker="o", color=C_BAD, ls=(0, (3, 2)),
             label="LLM specificity", **mk)
    ax3.plot(KS, g("local_logit", "recall"), marker="o", color=C_GOOD, label="logistic recall", **mk)
    ax3.annotate("labels every sample\n\"healthy\"", xy=(20, 0.0), xytext=(11.4, 0.20), fontsize=6.6,
                 color="#4a4a4a", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#6b6b6b", lw=0.7))
    ax3.set_xticks(KS); ax3.set_ylim(-0.06, 1.08)
    ax3.set_xlabel("labels revealed from the shifted client $k$"); ax3.set_ylabel("rate")
    ax3.set_title("(c) It collapses to the majority class")
    ax3.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), handletextpad=0.3, ncol=1)
    _clean(ax3)

    fig.tight_layout(pad=0.4, w_pad=1.6)
    os.makedirs(outdir, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(outdir, "llm_classifier_failure.%s" % ext)
        fig.savefig(p)
        print("wrote", p)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "Desktop"))
