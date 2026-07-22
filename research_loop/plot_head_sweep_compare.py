"""Figure: the SAME 23 downstream heads, on LLM band-math features vs on the B-spline basis.

Paired horizontal bars: one bar per representation, the two grouped under their head type, head
types ordered by the mean of their two bars (low to high). One panel per task.

This is the apples-to-apples test the adversarial review asked for. In the paper the classical
representations were allowed the best head from a 23-model sweep while the LLM bank was locked to a
linear SVM, so the comparison was not symmetric. Here both get the identical roster and the identical
exp_020 protocol (cold leave-one-client-out, 5 seeds); only the representation differs.

The x axis starts at 0.5 -- chance for AUC, and just under the majority-class rate for tomato
accuracy -- so the bars are not zero-based. Stated on the figure.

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
    "axes.linewidth": 0.6, "axes.labelsize": 8.8, "xtick.labelsize": 7.6, "ytick.labelsize": 7.4,
    "legend.fontsize": 7.8, "axes.titlesize": 9.6, "axes.axisbelow": True,
    "figure.dpi": 230, "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "pdf.fonttype": 42,
})
C_LLM, C_LLM_E = "#e8898c", "#c25055"      # LLM band-math bank -- light red
C_BSP, C_BSP_E = "#84b3dc", "#4a86b8"      # B-spline basis     -- light blue

TASKS = [("milk", "cold_auc", "AUC"), ("tomato", "cold_acc", "accuracy")]
BASE = 0.50
# Flagged, not dropped. On milk the linear SVM fits an all-negative solution (0 predicted positives on
# every held-out client) and its decision function is near-constant (sd ~0.000), so there is no ranking
# left and AUC lands at chance. Verified directly, not assumed: logistic_l2 on the SAME B-spline features
# keeps score spread (sd 0.105) and reaches AUC 0.701. So this is a hinge-loss/class-imbalance failure of
# that head at default C, not evidence about the representation -- and NOT the "uncalibrated SVC scores"
# explanation asserted elsewhere in this repo, which does not survive checking.
NONCOMP = {("milk", "svm_linear")}
NICE = {"svm_linear": "linear SVM", "calibrated_svm": "calibrated SVM", "plsda": "PLS-DA",
        "lda": "LDA", "qda": "QDA", "ridge": "Ridge", "logistic_l1": "logistic L1",
        "logistic_l2": "logistic L2", "mlp_torch": "MLP", "cnn1d_torch": "1-D CNN",
        "rf": "random forest", "hgb": "HistGB", "extra_trees": "extra trees",
        "gradient_boosting": "grad. boosting", "adaboost": "AdaBoost", "bagging": "bagging",
        "voting_soft": "soft voting", "knn": "kNN", "gaussian_nb": "Gaussian NB",
        "nearest_centroid": "nearest centroid", "sgd_log": "SGD-logistic",
        "passive_aggressive": "passive-aggr.", "svm_rbf": "RBF SVM"}


def load(task, pk):
    l = {r["model"]: r[pk] for r in json.load(open(os.path.join(LLM, "bench_%s_llmbank.json" % task)))["rows"]}
    b = {r["model"]: r[pk] for r in json.load(open(os.path.join(BSP, "bench_%s_bspline.json" % task)))["rows"]}
    rows = [(m, l[m], b[m]) for m in sorted(set(l) & set(b))]
    rows.sort(key=lambda t: (t[1] + t[2]) / 2.0)          # order by the mean of the pair, low -> high
    return rows


def main(outdir=FIGS):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 6.9))
    for ax, (task, pk, mname) in zip(axes, TASKS):
        rows = load(task, pk)
        y = np.arange(len(rows))
        h = 0.38
        llm = np.array([r[1] for r in rows])
        bsp = np.array([r[2] for r in rows])

        ax.barh(y + h / 2, llm - BASE, h, left=BASE, color=C_LLM, edgecolor=C_LLM_E,
                linewidth=0.5, label="LLM band-math bank", zorder=3)
        ax.barh(y - h / 2, bsp - BASE, h, left=BASE, color=C_BSP, edgecolor=C_BSP_E,
                linewidth=0.5, label="B-spline basis (10 feats)", zorder=3)
        for yi, v in zip(y + h / 2, llm):
            ax.text(v + 0.004, yi, "%.3f" % v, va="center", fontsize=5.6, color=C_LLM_E, zorder=4)
        for yi, v in zip(y - h / 2, bsp):
            ax.text(v + 0.004, yi, "%.3f" % v, va="center", fontsize=5.6, color=C_BSP_E, zorder=4)

        hi = max(llm.max(), bsp.max())
        ax.set_yticks(y)
        ax.set_yticklabels([NICE.get(r[0], r[0]) + ("*" if (task, r[0]) in NONCOMP else "")
                            for r in rows])
        if any((task, r[0]) in NONCOMP for r in rows):
            ax.text(0.0, -0.085, "* SVM collapses to an all-negative fit here: near-constant decision "
                                 "scores, so AUC falls to chance.\n   Not a feature effect -- other linear "
                                 "heads on the same B-spline features reach 0.70-0.72.",
                    transform=ax.transAxes, fontsize=6.2, color="#4a4a4a", va="top")
        ax.set_xlim(BASE, hi + 0.055)
        ax.set_ylim(-0.75, len(rows) - 0.25)
        ax.set_xlabel("cold-transfer %s  (axis starts at %.2f)" % (mname, BASE))
        wins = int((llm > bsp).sum())
        ax.set_title("%s: LLM features win on %d of %d heads" % (task, wins, len(rows)))
        ax.legend(frameon=False, loc="lower right", handlelength=1.4, borderpad=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#555555")
        ax.tick_params(length=3, width=0.6, colors="#333333")
        ax.grid(axis="x", color="#9aa0a6", alpha=0.22, linewidth=0.5)
        ax.set_axisbelow(True)

    fig.suptitle("Same 23 downstream heads, two representations (cold transfer, 5 seeds); "
                 "heads ordered by the mean of their pair", fontsize=9.8, y=0.995)
    fig.tight_layout(pad=0.6, w_pad=2.6, rect=(0, 0, 1, 0.985))
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "fig_head_sweep_llm_vs_bspline.%s" % ext)
        fig.savefig(p); print("wrote", p)
    plt.close(fig)
    for task, pk, _ in TASKS:
        rows = load(task, pk)
        llm = [r[1] for r in rows]; bsp = [r[2] for r in rows]
        bl = max(rows, key=lambda r: r[1]); bb = max(rows, key=lambda r: r[2])
        print("%-7s LLM best %.4f (%s) | B-spline best %.4f (%s) | LLM wins %d/%d"
              % (task, bl[1], bl[0], bb[2], bb[0], sum(1 for a, b in zip(llm, bsp) if a > b), len(rows)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
