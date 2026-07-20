"""make_figs.py — regenerate all paper figures as vector PDF from experiment artifacts.

Outputs (figures/):
  fig_pipeline.pdf     schematic of the LLM-in-the-loop pipeline (LLM on the critical path)
  fig_repmatch.pdf     representation-match crossover: band-math vs smooth/B-spline, milk (AUC) & tomato (acc)
  fig_modelsweep.pdf   cold-transfer by model family, both tasks (deep/tree collapse on tomato)
  fig_conceptshift.pdf (a) per-tray sign inversion of B-spline features; (b) few-shot lifts only shifted trays

All numeric content is read from research_loop/experiments/**; the concept-shift correlation panel is a
descriptive statistic recomputed from the tomato data with the same featurizer as exp_016 (verified to
reproduce its sign-flip set).

Run: PYTHONPATH="Tomato Data FL" .venv-nvflare/Scripts/python.exe paper/scripts/make_figs.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
    "axes.linewidth": 0.6, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.6, "axes.titlesize": 8.5, "figure.dpi": 200, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "research_loop", "experiments")
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(FIG, exist_ok=True)

# colors
C_LLM = "#B33A3A"; C_BOX = "#EEECE6"; C_EDGE = "#3A3A3A"
FAM = {"latent/linear": "#2E7D6F", "kernel": "#D98A29", "tree/ensemble": "#9C4A3C",
       "deep net": "#5B4B8A", "instance/naive": "#8A8A8A"}


def load(*p):
    with open(os.path.join(EXP, *p)) as f:
        return json.load(f)


def load_eda(name):
    with open(os.path.join(ROOT, "00_eda", name)) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    prev = os.environ.get("FIGPNG")
    if prev:
        os.makedirs(prev, exist_ok=True)
        fig.savefig(os.path.join(prev, name + ".png"), dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.1, 1.05))
    ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    x0, w, gap = 2.0, 15.5, 3.625   # equal gaps between all five blocks
    xs = [x0 + i * (w + gap) for i in range(5)]
    boxes = [
        (xs[0], "VIS/NIR\nspectra", "(per client)", C_BOX),
        (xs[1], "SNV scatter\ncorrection", "row-wise", C_BOX),
        (xs[2], "LLM feature\ngenerator", "gpt-oss-120b", C_LLM),
        (xs[3], "Feature bank", "train-fit only", C_BOX),
        (xs[4], "Linear head", "SVM / PLS-DA", C_BOX),
    ]
    h, y = 13, 9
    centers = []
    for x, title, sub, col in boxes:
        fc = col; tc = "white" if col == C_LLM else "#1a1a1a"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    linewidth=1.0 if col != C_LLM else 1.6,
                                    edgecolor=C_LLM if col == C_LLM else C_EDGE, facecolor=fc, zorder=2))
        ax.text(x + w / 2, y + h * 0.60, title, ha="center", va="center", color=tc, fontsize=8.2,
                fontweight="bold" if col == C_LLM else "normal", zorder=3)
        ax.text(x + w / 2, y + h * 0.24, sub, ha="center", va="center", color=tc, fontsize=6.4,
                style="italic", zorder=3)
        centers.append((x + w, x, y + h / 2))
    # arrows between boxes
    xr = [b[0] for b in boxes]
    for i in range(len(boxes) - 1):
        x0 = xr[i] + w; x1 = xr[i + 1]
        ax.add_patch(FancyArrowPatch((x0, y + h / 2), (x1, y + h / 2), arrowstyle="-|>",
                                     mutation_scale=9, linewidth=1.0, color=C_EDGE, zorder=1))
    # prompt annotation into the LLM box
    lx = boxes[2][0] + w / 2
    ax.add_patch(FancyArrowPatch((lx, y + h + 6.6), (lx, y + h + 0.4), arrowstyle="-|>",
                                 mutation_scale=8, linewidth=0.9, color=C_LLM, zorder=1))
    ax.text(lx, y + h + 7.6, "prompt: physics & task\n(data-independent)", ha="center", va="bottom",
            fontsize=6.4, color=C_LLM)
    # output arrow to evaluation
    ax.add_patch(FancyArrowPatch((xr[4] + w, y + h / 2), (98, y + h / 2), arrowstyle="-|>",
                                 mutation_scale=9, linewidth=1.0, color=C_EDGE, zorder=1))
    ax.text(98.4, y + h / 2, "cold-transfer\n& in-fed\nevaluation", ha="left", va="center", fontsize=6.6)
    # classical-baseline note under the LLM box
    ax.text(lx, y - 2.2, "classical baselines: fixed featurizers\n(B-spline, literature indices) in place of the LLM",
            ha="center", va="top", fontsize=6.0, color="#555555")
    save(fig, "fig_pipeline")


# ------------------------------------------------- Fig 2: federation is free; the shift is the wall
def fig_wall():
    """(a) tomato: no-shift vs cross-client (pooled vs federated) -- the shift costs, federation does not.
       (b) milk: week vs cow-disjoint partition per representation -- the week split leaks within-cow."""
    fed = load_eda("allengines_fed.json")
    cells = fed["cells"]
    grp = load("exp_035_milk_grouping", "metrics.json")["reps"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.42), gridspec_kw={"width_ratios": [1.0, 1.25]})
    # (a) federation-is-free bars
    ax = axes[0]
    names = ["Random\nsplit", "Pooled\n(cold)", "FedAvg\n(cold)", "FedProx\n(cold)"]
    vals = [fed["centralized_svm_random_split"], cells["centralized_logistic"]["MEAN_acc"],
            cells["fedavg_logistic"]["MEAN_acc"], cells["nn_fedprox"]["MEAN_acc"]]
    cols = ["#8A8A8A", "#3A6B8A", "#2E7D6F", "#5B4B8A"]
    ax.bar(range(4), vals, color=cols, edgecolor="#333", linewidth=0.5, width=0.7)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.006, "%.3f" % v, ha="center", va="bottom", fontsize=6.4)
    # annotate the two gaps
    ax.annotate("", xy=(0, vals[0]), xytext=(1, vals[1]), arrowprops=dict(arrowstyle="<->", color=C_LLM, lw=1.0))
    ax.text(0.5, (vals[0] + vals[1]) / 2 + 0.01, "shift\n%.2f" % (vals[0] - vals[1]), color=C_LLM, fontsize=6.2, ha="center")
    ax.annotate("", xy=(1, vals[1]), xytext=(2, vals[2]), arrowprops=dict(arrowstyle="<->", color="#2E7D6F", lw=1.0))
    ax.text(1.5, vals[1] + 0.03, "fed.\n%.3f" % (vals[1] - vals[2]), color="#2E7D6F", fontsize=6.2, ha="center")
    ax.set_title("(a) Tomato: the shift is the wall,\nfederation is nearly free")
    ax.set_ylim(0.5, 1.02); ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=6.6); ax.set_ylabel("cold-transfer accuracy")
    # (b) milk week vs cow bars
    ax2 = axes[1]
    reps = ["raw", "known", "smooth", "bspline", "dsl_bank", "llm_bandmath"]
    labels = ["Raw", "Indices", "Smooth", "B-spl.", "Band-\nmath", "LLM\nb-math"]
    week = [grp[r]["week"] for r in reps]; cow = [grp[r]["cow"] for r in reps]
    x = np.arange(len(reps)); w = 0.38
    ax2.bar(x - w / 2, week, w, label="by week (same cows recur)", color="#BFC7CC", edgecolor="#333", linewidth=0.4)
    ax2.bar(x + w / 2, cow, w, label="by cow (disjoint)", color="#B33A3A", edgecolor="#333", linewidth=0.4, alpha=0.85)
    ax2.set_title("(b) Milk: week partition inflates\ncross-client AUC by $\\sim$0.08")
    ax2.set_ylim(0.5, 0.85); ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=6.4)
    ax2.set_ylabel("cold-transfer AUC"); ax2.legend(frameon=False, loc="upper left", fontsize=6.0)
    for a in (ax, ax2):
        a.tick_params(length=2); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, "fig_wall")


# ---------------------------------------------------------------- Fig 3: model-family sweep
def fig_modelsweep():
    bm = {r["model"]: r["cold_auc"] for r in load("exp_020_model_benchmark", "bench_milk_bspline.json")["rows"]}
    bt = {r["model"]: r["cold_acc"] for r in load("exp_020_model_benchmark", "bench_tomato_bspline.json")["rows"]}
    # representative set (excludes svm_linear: its uncalibrated SVC scores make milk AUC non-comparable)
    sel = [("plsda", "PLS-DA", "latent/linear"), ("lda", "LDA", "latent/linear"),
           ("ridge", "Ridge", "latent/linear"), ("logistic_l2", "Logistic", "latent/linear"),
           ("svm_rbf", "SVM-RBF", "kernel"),
           ("gradient_boosting", "GradBoost", "tree/ensemble"), ("hgb", "HistGB", "tree/ensemble"),
           ("rf", "RandForest", "tree/ensemble"),
           ("mlp_torch", "MLP", "deep net"), ("cnn1d_torch", "1D-CNN", "deep net"),
           ("knn", "kNN", "instance/naive"), ("gaussian_nb", "GaussNB", "instance/naive")]
    names = [s[1] for s in sel]; cols = [FAM[s[2]] for s in sel]
    tvals = [bt[s[0]] for s in sel]; mvals = [bm[s[0]] for s in sel]
    yy = np.arange(len(sel))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.62), sharey=True)
    axes[0].barh(yy, tvals, color=cols, edgecolor="#333", linewidth=0.4)
    axes[0].set_title("Tomato — cold-transfer accuracy"); axes[0].set_xlim(0.5, 0.92)
    axes[0].axvline(0.889, color="#333", ls=":", lw=0.8)
    axes[1].barh(yy, mvals, color=cols, edgecolor="#333", linewidth=0.4)
    axes[1].set_title("Milk — cold-transfer AUC"); axes[1].set_xlim(0.5, 0.75)
    axes[1].axvline(0.720, color="#333", ls=":", lw=0.8)
    axes[0].set_yticks(yy); axes[0].set_yticklabels(names)
    for a in axes:
        a.tick_params(length=2); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, edgecolor="#333", label=k) for k, c in FAM.items()]
    axes[0].legend(handles=handles, loc="lower right", frameon=False, handlelength=1.0, borderpad=0.2)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    save(fig, "fig_modelsweep")


# ---------------------------------------------------------------- Fig 4: concept shift
def fig_conceptshift():
    import sys
    sys.path.insert(0, ROOT)
    from tomato_fl.bspline_features import compute_bspline_matrix
    from tomato_fl.domain import TomatoSpectraDomain
    dom = TomatoSpectraDomain(clip_saturation=False)
    X, y, g, meta = dom.load()
    X = np.asarray(X, float); y = np.asarray(y).astype(int); g = np.asarray(g)
    wl = np.asarray(meta["wavelengths"], float)
    dual = [c for c in np.unique(g) if len(np.unique(y[g == c])) == 2]
    F, _ = compute_bspline_matrix(X, wl, n_basis=10, spectrum_norm="mean")
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.zeros((F.shape[1], len(dual)))
    for jt, t in enumerate(dual):
        for jf in range(F.shape[1]):
            c = np.corrcoef(F[g == t][:, jf], y[g == t])[0, 1]
            corr[jf, jt] = 0.0 if np.isnan(c) else c
    # verify flip set matches exp_016
    flips = [jf for jf in range(F.shape[1])
             if len(set(np.sign(corr[jf]))) > 1 and all(abs(v) > 0.1 for v in corr[jf])]
    exp16 = load("exp_016_tomato_concept_shift", "metrics.json")["sign_flip_features"]
    assert set(flips) == set(int(x) for x in exp16), "flip set %s != exp_016 %s" % (flips, exp16)

    few = load("exp_017_tomato_fewshot", "metrics.json")["by_k"]
    ks = sorted(few, key=lambda k: int(k))

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.3), gridspec_kw={"width_ratios": [1.05, 1.0]})
    # (a) heatmap
    ax = axes[0]
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(dual))); ax.set_xticklabels([t.replace("Tray", "T") for t in dual])
    ax.set_yticks(range(F.shape[1])); ax.set_yticklabels(["f%d" % i for i in range(F.shape[1])])
    ax.set_title("(a) Per-tray class correlation\nof B-spline features")
    for jf in range(F.shape[1]):
        for jt in range(len(dual)):
            ax.text(jt, jf, "%+.2f" % corr[jf, jt], ha="center", va="center", fontsize=5.2,
                    color="white" if abs(corr[jf, jt]) > 0.55 else "#222")
    for jf in flips:  # mark the inverting features
        ax.add_patch(plt.Rectangle((-0.5, jf - 0.5), len(dual), 1, fill=False, edgecolor="#111", lw=1.3))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
    cb.set_label("corr(feature, disease)", fontsize=6.4)
    # (b) few-shot curve
    ax2 = axes[1]
    trays = list(few[ks[0]]["perfold"].keys())
    marks = {"Tray1": "o", "Tray3": "s", "Tray4": "^", "Tray5": "D"}
    for t in trays:
        ys = [few[k]["perfold"][t] for k in ks]
        shifted = t in ("Tray1", "Tray3")
        ax2.plot([int(k) for k in ks], ys, marker=marks.get(t, "o"), ms=3.5, lw=1.4 if shifted else 1.0,
                 color=("#B33A3A" if t == "Tray1" else "#D98A29" if t == "Tray3" else "#2E7D6F" if t == "Tray4" else "#5B4B8A"),
                 label=t.replace("Tray", "Tray "))
    ax2.set_xlabel("labeled target samples $k$"); ax2.set_ylabel("per-tray accuracy")
    ax2.set_title("(b) Few-shot lifts only the\ninverted trays (T1, T3)")
    ax2.set_ylim(0.78, 0.99); ax2.legend(frameon=False, ncol=2, handlelength=1.2, columnspacing=1.0)
    ax2.tick_params(length=2); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, "fig_conceptshift")
    print("  concept-shift flip set reproduces exp_016:", sorted(flips))


if __name__ == "__main__":
    fig_pipeline(); print("wrote fig_pipeline.pdf")
    fig_wall(); print("wrote fig_wall.pdf")
    fig_modelsweep(); print("wrote fig_modelsweep.pdf")
    fig_conceptshift(); print("wrote fig_conceptshift.pdf")
