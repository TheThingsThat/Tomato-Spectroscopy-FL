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
    # Match the paper body (newtx / Times) so figures read as part of the text, not pasted in.
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5,
    "axes.linewidth": 0.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6, "axes.titlesize": 8.0, "axes.axisbelow": True,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "research_loop", "experiments")
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(FIG, exist_ok=True)

# colors
C_LLM = "#B33A3A"; C_BOX = "#EEECE6"; C_EDGE = "#3A3A3A"
# harmonious 3-tone palette (BeautifulFigures-inspired): teal = works, purple = fails, grey = neutral baseline
C_GOOD = "#2f8f9d"; C_BAD = "#8a63b8"; C_NEUT = "#9aa0a6"
FAM = {"latent/linear": "#2E7D6F", "kernel": "#D98A29", "tree/ensemble": "#9C4A3C",
       "deep net": "#5B4B8A", "instance/naive": "#8A8A8A"}


def _clean(ax, grid="y"):
    """Strip chartjunk: drop the top/right spines, soften the rest, lay a faint grid behind the data."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#555555")
    ax.tick_params(length=2.5, width=0.5, colors="#333333")
    if grid:
        ax.grid(axis=grid, color="#9aa0a6", alpha=0.22, linewidth=0.5)
        ax.set_axisbelow(True)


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
    """Five blocks, the LLM on the critical path.

    Title and subtitle sit at fixed offsets from the box centre rather than at fractions of the box
    height, and every title is two lines, so the vertical rhythm is identical in all five blocks. A
    measured pass at the end checks that no label crosses its own box edge or its sibling: the
    earlier version placed subtitles at 0.24*h, which put them on the bottom border.
    """
    fig, ax = plt.subplots(figsize=(7.1, 1.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
    x0, w, gap = 2.0, 15.5, 3.625   # equal gaps between all five blocks
    xs = [x0 + i * (w + gap) for i in range(5)]
    boxes = [
        (xs[0], "VIS/NIR\nspectra", "per client", C_BOX),
        (xs[1], "SNV scatter\ncorrection", "row-wise", C_BOX),
        (xs[2], "LLM feature\ngenerator", "gpt-oss-120b", C_LLM),
        (xs[3], "Feature\nbank", "train-fit only", C_BOX),
        (xs[4], "Linear\nhead", "SVM / PLS-DA", C_BOX),
    ]
    h, y = 17, 13
    cy = y + h / 2.0
    probe = []
    for x, title, sub, col in boxes:
        fc = col; tc = "white" if col == C_LLM else "#1a1a1a"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    linewidth=1.0 if col != C_LLM else 1.6,
                                    edgecolor=C_LLM if col == C_LLM else C_EDGE, facecolor=fc, zorder=2))
        t = ax.text(x + w / 2, cy + 2.3, title, ha="center", va="center", color=tc, fontsize=8.2,
                    linespacing=1.25, fontweight="bold" if col == C_LLM else "normal", zorder=3)
        s = ax.text(x + w / 2, cy - 5.0, sub, ha="center", va="center", color=tc, fontsize=6.4,
                    style="italic", zorder=3)
        probe.append((title.replace("\n", " "), t, s))
    # arrows between boxes
    for i in range(len(boxes) - 1):
        ax.add_patch(FancyArrowPatch((xs[i] + w, cy), (xs[i + 1], cy), arrowstyle="-|>",
                                     mutation_scale=9, linewidth=1.0, color=C_EDGE, zorder=1))
    # prompt annotation into the LLM box
    lx = xs[2] + w / 2
    ax.add_patch(FancyArrowPatch((lx, y + h + 5.8), (lx, y + h + 0.5), arrowstyle="-|>",
                                 mutation_scale=8, linewidth=0.9, color=C_LLM, zorder=1))
    ax.text(lx, y + h + 6.8, "prompt: physics & task (data-independent)", ha="center", va="bottom",
            fontsize=6.4, color=C_LLM)
    # output arrow to evaluation
    ax.add_patch(FancyArrowPatch((xs[4] + w, cy), (98, cy), arrowstyle="-|>",
                                 mutation_scale=9, linewidth=1.0, color=C_EDGE, zorder=1))
    ax.text(98.4, cy, "cold-transfer\n& in-fed\nevaluation", ha="left", va="center", fontsize=6.6,
            linespacing=1.25)
    # classical-baseline note under the boxes
    ax.text(lx, y - 2.0, "classical baselines: fixed featurizers\n(B-spline, literature indices) in place of the LLM",
            ha="center", va="top", fontsize=6.0, color="#555555", linespacing=1.25)

    # ---- measured pass: every label must clear its own box edge and its sibling
    fig.canvas.draw()
    inv = ax.transData.inverted()

    def yspan(t):
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        (_, y0), (_, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return y0, y1

    bad = []
    for name, t, s in probe:
        (t0, t1), (s0, s1) = yspan(t), yspan(s)
        if t1 > y + h - 0.3:
            bad.append("%s title top %.1f vs box top %.1f" % (name, t1, y + h))
        if s0 < y + 0.3:
            bad.append("%s subtitle bottom %.1f vs box bottom %.1f" % (name, s0, y))
        if t0 - s1 < 0.4:
            bad.append("%s title/subtitle gap %.2f" % (name, t0 - s1))
    print("  fig_pipeline: %s" % ("; ".join(bad) if bad else "all 5 blocks clear"))
    save(fig, "fig_pipeline")


# ------------------------------------------------- Fig 1: the cross-client wall (tomato + milk)
def fig_wall():
    """(a) tomato: per-tray sign inversion of B-spline features (concept shift).
       (b) milk: week vs cow-disjoint partition -- the week split leaks within-cow identity."""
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
    flips = [jf for jf in range(F.shape[1])
             if len(set(np.sign(corr[jf]))) > 1 and all(abs(v) > 0.1 for v in corr[jf])]
    exp16 = load("exp_016_tomato_concept_shift", "metrics.json")["sign_flip_features"]
    assert set(flips) == set(int(x) for x in exp16), "flip set %s != exp_016 %s" % (flips, exp16)
    grp = load("exp_035_milk_grouping", "metrics.json")["reps"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.38), gridspec_kw={"width_ratios": [1.0, 1.12]})
    # (a) concept-shift heatmap: color carries the sign; boxes flag the features that invert across trays.
    ax = axes[0]
    # bilinear interpolation lets neighbouring cells blend softly; no white separators, no boxes
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", interpolation="bilinear")
    ax.set_xticks(range(len(dual))); ax.set_xticklabels([t.replace("Tray", "T") for t in dual])
    ax.set_yticks(range(F.shape[1]))
    ax.set_yticklabels(["$f_{%d}$" % i for i in range(F.shape[1])], fontsize=6.4)
    # the features that invert sign across trays are marked by bold row labels (replaces the old boxes)
    for jf in flips:
        ax.get_yticklabels()[jf].set_fontweight("bold")
    ax.set_title("(a) Tomato: the strongest B-spline features\ninvert sign across trays (bold rows)")
    # print the correlation in each cell: white text on saturated colours, dark on pale ones
    for jf in range(F.shape[1]):
        for jt in range(len(dual)):
            v = corr[jf, jt]
            ax.text(jt, jf, "%+.2f" % v, ha="center", va="center", fontsize=4.8,
                    color="white" if abs(v) > 0.5 else "#222222")
    ax.tick_params(which="both", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_linewidth(0.4)
    cb.set_label("corr(feature, disease)", fontsize=6.2)
    # (b) milk week vs cow bars: the honest cow-disjoint split is the solid teal bar
    ax2 = axes[1]
    reps = ["raw", "known", "smooth", "bspline", "dsl_bank", "llm_bandmath"]
    labels = ["Raw", "Indices", "Smooth", "B-spl.", "Band-\nmath", "LLM\nb-math"]
    week = [grp[r]["week"] for r in reps]; cow = [grp[r]["cow"] for r in reps]
    x = np.arange(len(reps)); w = 0.4
    ax2.bar(x - w / 2, week, w, label="by week (cows recur)", color="#c8ccd1", edgecolor="#8a8f98", linewidth=0.5)
    ax2.bar(x + w / 2, cow, w, label="by cow (disjoint)", color=C_GOOD, edgecolor="#1f6b74", linewidth=0.5)
    ax2.set_title("(b) Milk: the week split inflates AUC\nby $\\sim$0.081 (it leaks cow identity)")
    ax2.set_ylim(0.5, 0.84); ax2.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=6.4)
    ax2.set_ylabel("cold-transfer AUC")
    ax2.legend(frameon=False, loc="upper left", fontsize=5.9, handlelength=1.1, borderpad=0.2, labelspacing=0.3)
    _clean(ax2, grid="y")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, "fig_wall")


# ---------------------------------------------------------------- Fig 3: model-family sweep
def fig_modelsweep():
    bm = {r["model"]: r["cold_auc"] for r in load("exp_020_model_benchmark", "bench_milk_bspline.json")["rows"]}
    bt = {r["model"]: r["cold_acc"] for r in load("exp_020_model_benchmark", "bench_tomato_bspline.json")["rows"]}
    # representative set (excludes svm_linear: on milk it fits an all-negative solution with a
    # near-constant decision function, so its AUC lands at chance -- a hinge-loss/imbalance failure
    # of that head at default C, not the "uncalibrated scores" story, which does not survive checking)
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


# ------------------------------------------------- Fig 2: label-efficient recovery of the shifted client
def fig_labeleff():
    """(a) recovering the concept-shifted client vs #target labels: no-adaptation stays at the wall,
       a plain local re-fit recovers, the LLM in-context never does.  (b) which points to label: a label-free
       feature-coverage selection recovers with far fewer labels than random; uncertainty sampling fails."""
    cells = load_eda("fewshot_curve.json")["cells"]
    def fs(m, t, k):
        return cells["%s|%s|k%d" % (m, t, k)]["acc"]["mean"]
    ks = [0, 2, 5, 10, 20]
    act = load("exp_037_labeleff_active", "metrics.json")["recovery"]
    sel_ks = [2, 3, 5, 8, 10]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.36), gridspec_kw={"width_ratios": [1.0, 1.0]})
    mk_kw = dict(ms=2.0, lw=0.85, markeredgecolor="white", markeredgewidth=0.3, zorder=3)
    # (a) recovery curves on the shifted client (Tray1): who can use the labels
    ax = axes[0]
    series = [("local_logit", "local re-fit (plain)", C_GOOD, "o"),
              ("llm_icl", "LLM in-context", C_BAD, "s"),
              ("global", "no adaptation", C_NEUT, "^")]
    for m, lab, c, mk in series:
        ax.plot(ks, [fs(m, "Tray1", k) for k in ks], marker=mk, color=c, label=lab, **mk_kw)
    ax.axhline(0.5, color="#c0c0c0", ls=(0, (4, 3)), lw=0.7, zorder=1)
    ax.set_title("(a) A few labels recover the shifted\nclient, but not via the LLM")
    ax.set_xlabel("labeled target samples $k$"); ax.set_ylabel("accuracy")
    ax.set_xticks(ks); ax.set_ylim(0.44, 0.9); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.legend(frameon=False, fontsize=6.2, loc="center right", handlelength=1.4, labelspacing=0.3)
    # (b) which points to label: coverage-based selection vs random vs uncertainty
    ax2 = axes[1]
    ssel = [("diverse", "coverage (diverse)", C_GOOD, "o"),
            ("random", "random", C_NEUT, "^"),
            ("uncertainty", "uncertainty", C_BAD, "s")]
    for name, lab, c, mk in ssel:
        ax2.plot(sel_ks, [act[name][str(k)][0] for k in sel_ks], marker=mk, color=c, label=lab, **mk_kw)
    # annotate the ~4x: coverage reaches at k=2 the level random needs k=8 for
    d2 = act["diverse"]["2"][0]
    ax2.annotate("", xy=(2, d2), xytext=(8, d2),
                 arrowprops=dict(arrowstyle="<->", color="#6b6b6b", lw=0.7, shrinkA=0, shrinkB=0))
    ax2.text(5, d2 + 0.008, "$\\sim$4$\\times$ fewer labels", color="#5a5a5a", fontsize=6.0, ha="center", va="bottom")
    ax2.set_title("(b) Coverage selection needs\n$\\sim$4$\\times$ fewer labels than random")
    ax2.set_xlabel("labeled target samples $k$"); ax2.set_ylabel("accuracy")
    ax2.set_xticks(sel_ks); ax2.set_ylim(0.52, 0.88); ax2.set_yticks([0.6, 0.7, 0.8])
    ax2.legend(frameon=False, fontsize=6.2, loc="lower right", handlelength=1.4, labelspacing=0.3)
    for a in (ax, ax2):
        _clean(a, grid="y")
    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, "fig_labeleff")


if __name__ == "__main__":
    fig_wall(); print("wrote fig_wall.pdf")
    fig_labeleff(); print("wrote fig_labeleff.pdf")
