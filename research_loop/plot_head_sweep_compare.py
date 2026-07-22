"""Figure: the SAME 23 downstream heads, run on LLM band-math features vs on the B-spline basis.

This is the apples-to-apples test the adversarial review asked for. In the paper, classical
representations were allowed the best head from a 23-model sweep while the LLM bank was locked to a
linear SVM, so the comparison was not symmetric. Here both representations get the identical roster,
identical protocol (exp_020 cold leave-one-client-out, 5 seeds).

Each point is one downstream model. Above the diagonal means that head does better reading the LLM's
features; below means it does better reading B-spline coefficients.

Result: the two tasks disagree. On milk the LLM bank wins for most heads and lifts the ceiling
(0.767 vs 0.720); on tomato B-spline wins and the gap is large (0.889 vs 0.803). So "the LLM's
features are worse" was partly an artifact of the fixed head -- but only on milk.

Sources: exp_038_llm_model_sweep/bench_{task}_llmbank.json, exp_020_model_benchmark/bench_{task}_bspline.json
Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/plot_head_sweep_compare.py [outdir]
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
LLM = os.path.join(ROOT, "research_loop", "experiments", "exp_038_llm_model_sweep")
BSP = os.path.join(ROOT, "research_loop", "experiments", "exp_020_model_benchmark")
FIGS = os.path.join(ROOT, "paper", "figures")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.linewidth": 0.6, "axes.labelsize": 8.8, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4, "axes.titlesize": 9.4, "axes.axisbelow": True,
    "figure.dpi": 230, "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "pdf.fonttype": 42,
})
C_LLM, C_BSP, C_TIE = "#8a63b8", "#2f8f9d", "#9aa0a6"

TASKS = [("milk", "cold_auc", "AUC"), ("tomato", "cold_acc", "accuracy")]
NICE = {"svm_linear": "linear SVM", "calibrated_svm": "calibrated SVM", "plsda": "PLS-DA",
        "lda": "LDA", "ridge": "Ridge", "logistic_l2": "logistic", "mlp_torch": "MLP",
        "cnn1d_torch": "1-D CNN", "rf": "rand. forest", "hgb": "HistGB", "voting_soft": "voting"}


def load(task, pk):
    l = {r["model"]: r[pk] for r in json.load(open(os.path.join(LLM, "bench_%s_llmbank.json" % task)))["rows"]}
    b = {r["model"]: r[pk] for r in json.load(open(os.path.join(BSP, "bench_%s_bspline.json" % task)))["rows"]}
    common = sorted(set(l) & set(b))
    return common, np.array([b[m] for m in common]), np.array([l[m] for m in common])


def main(outdir=FIGS):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.55))
    for ax, (task, pk, mname) in zip(axes, TASKS):
        models, xb, yl = load(task, pk)
        lo = min(xb.min(), yl.min()) - 0.03
        hi = max(xb.max(), yl.max()) + 0.04

        ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=C_LLM, alpha=0.06, zorder=0)
        ax.plot([lo, hi], [lo, hi], color="#8a8a8a", ls=(0, (4, 3)), lw=0.9, zorder=2)
        above = yl > xb
        ax.scatter(xb[above], yl[above], s=34, color=C_LLM, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(xb[~above], yl[~above], s=34, color=C_TIE, edgecolor="white", linewidth=0.6, zorder=3)

        # mark the best head on each representation
        ib, il = int(np.argmax(xb)), int(np.argmax(yl))
        for idx, col, tag in ((ib, C_BSP, "best B-spline"), (il, C_LLM, "best LLM bank")):
            ax.scatter([xb[idx]], [yl[idx]], s=95, facecolor="none", edgecolor=col,
                       linewidth=1.3, zorder=4)
            ax.annotate("%s\n%s" % (tag, NICE.get(models[idx], models[idx])),
                        (xb[idx], yl[idx]), textcoords="offset points",
                        xytext=(6, -16 if tag.endswith("bank") else 8),
                        fontsize=6.6, color=col, ha="left")

        ax.text(0.035, 0.965, "LLM features better", transform=ax.transAxes, fontsize=7.0,
                color=C_LLM, va="top")
        ax.text(0.965, 0.035, "B-spline better", transform=ax.transAxes, fontsize=7.0,
                color="#6b6b6b", ha="right")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("head on B-spline basis (10 feats)")
        ax.set_ylabel("head on LLM band-math bank")
        ax.set_title("%s (%s): LLM better on %d/%d heads" % (
            task, mname, int(above.sum()), len(models)))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#555555")
        ax.tick_params(length=3, width=0.6, colors="#333333")
        ax.grid(color="#9aa0a6", alpha=0.20, linewidth=0.5)
        ax.set_axisbelow(True)

    fig.suptitle("Same 23 downstream heads, two representations (cold transfer, 5 seeds)",
                 fontsize=10.0, y=1.005)
    fig.tight_layout(pad=0.5, w_pad=1.8)
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "fig_head_sweep_llm_vs_bspline.%s" % ext)
        fig.savefig(p); print("wrote", p)
    plt.close(fig)
    for task, pk, _ in TASKS:
        models, xb, yl = load(task, pk)
        print("%-7s LLM best %.4f (%s) | B-spline best %.4f (%s) | LLM wins %d/%d" % (
            task, yl.max(), models[int(np.argmax(yl))], xb.max(), models[int(np.argmax(xb))],
            int((yl > xb).sum()), len(models)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
