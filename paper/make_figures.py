"""Generate the Results figures (vector PDF) for the paper from the canonical run numbers.
    python paper/make_figures.py   -> paper/figures/*.pdf
Numbers are the logged results (RESULTS_LOG R44-R49 + the federated benchmark); kept inline so the
figure set is reproducible and self-contained.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "serif", "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True, "figure.dpi": 150})
C = {"infed": "#4C72B0", "cold": "#C44E52", "third": "#55A868", "gray": "#8C8C8C"}


def fig_partition():
    """In-fed vs cold-LOTO per federated method (28-feature rep) + the random-split ceiling."""
    methods = ["FedAvg-\nlogistic", "FedProx-\nMLP", "Fed-SVM\n(SV-agg)", "RuleFit\n(fed L1)"]
    infed = [0.898, np.nan, 0.905, np.nan]          # in-fed computed for fedavg/fedsvm on 28-rep
    cold = [0.834, 0.799, 0.777, 0.776]
    x = np.arange(len(methods)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(x - w / 2, [v if v == v else 0 for v in infed], w, label="in-federation",
           color=C["infed"], edgecolor="black", linewidth=0.4)
    ax.bar(x + w / 2, cold, w, label="cold-transfer (LOTO)", color=C["cold"], edgecolor="black", linewidth=0.4)
    ax.axhline(0.966, ls="--", color=C["gray"], lw=1.3)
    ax.text(len(methods) - 0.5, 0.972, "centralized RBF-SVM, random split (0.966)",
            ha="right", va="bottom", fontsize=8.5, color=C["gray"])
    ax.axhline(0.5, ls=":", color="k", lw=0.8); ax.text(-0.45, 0.51, "chance", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(methods)
    ax.set_ylabel("accuracy"); ax.set_ylim(0.45, 1.0)
    ax.set_title("Federation is nearly free; the partition is what costs", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.9)
    for xi, v in zip(x + w / 2, cold):
        ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_partition.pdf")); plt.close(fig)


def fig_pertray():
    """Per-tray cold-LOTO accuracy: Tray1 collapses for every method; Tray4/5 transfer fine."""
    trays = ["Tray1\n(inverted)", "Tray3", "Tray4", "Tray5"]
    data = {"FedAvg-logistic": [0.575, 0.910, 0.971, 0.879],
            "Fed-SVM (SV-agg)": [0.542, 0.748, 0.971, 0.849],
            "rb_showwork (rules)": [0.575, None, None, None],  # PRI rule; per-tray only Tray1 highlighted
            "centralized RBF-SVM": [0.517, 0.631, 0.971, 0.869]}
    # use the three with full per-tray data
    keys = ["FedAvg-logistic", "Fed-SVM (SV-agg)", "centralized RBF-SVM"]
    x = np.arange(len(trays)); w = 0.26
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    cols = [C["infed"], C["cold"], C["gray"]]
    for i, k in enumerate(keys):
        ax.bar(x + (i - 1) * w, data[k], w, label=k, color=cols[i], edgecolor="black", linewidth=0.4)
    ax.axhline(0.5, ls=":", color="k", lw=0.8); ax.text(3.35, 0.51, "chance", fontsize=8)
    ax.axvspan(-0.5, 0.5, color="red", alpha=0.06)
    ax.set_xticks(x); ax.set_xticklabels(trays)
    ax.set_ylabel("cold-transfer accuracy"); ax.set_ylim(0.3, 1.0); ax.set_xlim(-0.5, 3.5)
    ax.set_title("The concept-inverted tray is the wall (method-invariant)", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_pertray.pdf")); plt.close(fig)


def fig_representation():
    """Enhanced (28-D) vs base (PCA-5) rep x classical/ICL head x in-fed/cold."""
    groups = ["classical\nin-fed", "classical\ncold", "ICL\nin-fed", "ICL\ncold"]
    enh = [0.909, 0.747, 0.705, 0.550]      # 28-feature all-engines rep
    base = [0.841, 0.663, 0.727, 0.571]     # SNV -> PCA-5
    x = np.arange(len(groups)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(x - w / 2, enh, w, label="enhanced rep (28-D)", color=C["third"], edgecolor="black", linewidth=0.4)
    ax.bar(x + w / 2, base, w, label="base rep (PCA-5)", color=C["gray"], edgecolor="black", linewidth=0.4)
    ax.axhline(0.5, ls=":", color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("accuracy"); ax.set_ylim(0.45, 1.0)
    ax.set_title("Richer features help the classical head, not the LLM (ICL)", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_representation.pdf")); plt.close(fig)


def fig_interpretability():
    """Interpretability (rule/parameter count, log) vs cold-transfer accuracy."""
    pts = [("Fed-SVM\n(66 support vectors)", 66, 0.777, C["cold"]),
           ("RuleFit\n(19 rules)", 19, 0.776, C["third"]),
           ("rb_showwork\n(1 rule)", 1, 0.713, C["infed"])]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for name, n, acc, col in pts:
        ax.scatter(n, acc, s=90, color=col, edgecolor="black", zorder=3)
        ax.annotate(name, (n, acc), textcoords="offset points", xytext=(8, -4), fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("model complexity  (support vectors / rules, log scale)")
    ax.set_ylabel("cold-transfer accuracy")
    ax.set_ylim(0.68, 0.80); ax.set_xlim(0.7, 120)
    ax.set_title("Interpretability costs almost nothing", fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_interpretability.pdf")); plt.close(fig)


if __name__ == "__main__":
    fig_partition(); fig_pertray(); fig_representation(); fig_interpretability()
    print("wrote figures to", FIG, ":", sorted(os.listdir(FIG)))
