"""Schematic: how the LLM proposes spectral features.

Five stages, left to right, plus a worked example and the guarantees that make the pipeline legal in
a federated setting. Every count is from the milk run (exp_003, seed 0): 6 calls x 16 requested = 96
proposals, 89 unique programs surviving the filters.

The point the schematic has to carry: the LLM writes PROGRAMS, never predictions, and never sees a
spectrum or a label. Scoring happens outside it, on numpy.

Run: PYTHONPATH=. .venv-nvflare/Scripts/python.exe research_loop/plot_llm_pipeline.py [outdir]
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP3 = os.path.join(ROOT, "research_loop", "experiments", "exp_003_milk_llm", "metrics.json")
W = os.path.join(ROOT, "research_loop", "experiments", "exp_030_interpret", "wavelength_overlap.json")
FIGS = os.path.join(ROOT, "paper", "figures")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8,
    "figure.dpi": 230, "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "pdf.fonttype": 42,
})
C_BOX, C_EDGE, C_ACC, C_ACC_E = "#f2f0ec", "#4a4a4a", "#d9646a", "#a83a41"
C_NOTE, C_GOOD = "#5f96c8", "#2f8f9d"


def main(outdir=FIGS):
    m = json.load(open(EXP3))
    wl = json.load(open(W))["milk"]
    req = int(m["llm_calls"]) * int(m["n_per"])
    kept = int(m["n_llm_features"])
    hit = int(round(wl["frac_near_known"] * 100))
    null = int(round(wl["null_known_mean"] * 100))

    fig, ax = plt.subplots(figsize=(9.4, 4.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    stages = [
        ("Prompt", ["task + instrument window", "physics: chromophore bands",
                    "avoid known indices", "grammar (DSL) spec"], C_BOX),
        ("%s" % m["model"], ["temperature 0.8", "%d calls $\\times$ %d asked"
                             % (m["llm_calls"], m["n_per"]), "returns a JSON array", "of program trees"], C_ACC),
        ("Parse & validate", ["JSON $\\rightarrow$ program tree", "bands inside window",
                                "nesting depth $\\leq$ 6", "continuum needs lo $<$ c $<$ hi"], C_BOX),
        ("Filter", ["drop duplicates", "drop constant columns",
                    "row-independence check", "(nothing dropped on score)"], C_BOX),
        ("Feature bank", ["%d programs kept" % kept, "compile $\\rightarrow$ matrix",
                          "standardize on train", "$\\rightarrow$ linear SVM"], C_BOX),
    ]
    w, gap, y, h = 15.6, 4.0, 26.0, 15.0
    xs = [2.0 + i * (w + gap) for i in range(5)]
    for x, (title, subs, col) in zip(xs, stages):
        acc = col == C_ACC
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.45,rounding_size=1.1",
                                    linewidth=1.5 if acc else 1.0,
                                    edgecolor=C_ACC_E if acc else C_EDGE, facecolor=col, zorder=2))
        ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="center", fontsize=9.2,
                color="white" if acc else "#1a1a1a", fontweight="bold", zorder=3)
        for j, s in enumerate(subs):
            ax.text(x + w / 2, y + h - 6.4 - j * 2.7, s, ha="center", va="center", fontsize=6.9,
                    color="white" if acc else "#333333", zorder=3)
    for i in range(4):
        ax.add_patch(FancyArrowPatch((xs[i] + w, y + h / 2), (xs[i + 1], y + h / 2),
                                     arrowstyle="-|>", mutation_scale=11, linewidth=1.2,
                                     color=C_EDGE, zorder=1))

    # the funnel: requested -> kept (plain caption; an arc arrow here struck through its own text)
    ax.text((xs[0] + xs[4] + w) / 2, y - 3.6,
            "%d proposals requested   $\\rightarrow$   %d unique programs kept   "
            "(nothing removed on the basis of score)" % (req, kept),
            ha="center", fontsize=7.8, color=C_GOOD)

    # what the model may not see
    ax.add_patch(FancyBboxPatch((xs[0], y + h + 2.2), w, 6.2,
                                boxstyle="round,pad=0.35,rounding_size=0.9",
                                linewidth=1.0, edgecolor="#b0413e", facecolor="#fdf0ef", zorder=2))
    ax.text(xs[0] + w / 2, y + h + 5.3, "never enters the prompt", ha="center", fontsize=7.2,
            color="#b0413e", fontweight="bold")
    ax.text(xs[0] + w / 2, y + h + 3.4, "no spectra $\\cdot$ no labels $\\cdot$ no scores",
            ha="center", fontsize=6.9, color="#b0413e")

    # worked example
    ax.add_patch(FancyBboxPatch((2.0, 2.0), 44.0, 16.5, boxstyle="round,pad=0.45,rounding_size=1.1",
                                linewidth=1.0, edgecolor=C_EDGE, facecolor="#f7f7f5", zorder=2))
    ax.text(4.0, 15.6, "One emitted program, verbatim", fontsize=8.2, fontweight="bold", color="#1a1a1a")
    ax.text(4.0, 12.2, 'ratio( curvature(1420,1450,1480), ratio(1500,1450) )',
            fontsize=8.0, family="monospace", color=C_ACC_E)
    ax.text(4.0, 8.6, "compiles to  $(r_{1420}-2r_{1450}+r_{1480}) \\;/\\; (r_{1500}/r_{1450})$",
            fontsize=7.8, color="#333333")
    ax.text(4.0, 5.0, "reads as: curvature of the water O–H band, normalised by a\nprotein N–H"
                      " to water ratio", fontsize=7.2, color="#555555")

    # guarantees
    ax.add_patch(FancyBboxPatch((49.0, 2.0), 49.0, 16.5, boxstyle="round,pad=0.45,rounding_size=1.1",
                                linewidth=1.0, edgecolor=C_NOTE, facecolor="#eef4fa", zorder=2))
    ax.text(51.0, 15.6, "Why this is safe to run federated", fontsize=8.2, fontweight="bold",
            color="#1b4a7d")
    for j, s in enumerate([
        "a program is a function of wavelength alone, so no label can leak into it",
        "row-independence is verified: $f(X)_i = f(x_i)$, so features may be",
        "     computed before the train/test split without contaminating it",
        "only a few lines of JSON cross the network, never a spectrum",
        "%d%% of emitted bands land on known chromophores (random null %d%%)" % (hit, null),
    ]):
        ax.text(51.6, 12.4 - j * 2.35, ("$\\bullet$ " if not s.startswith("  ") else "") + s,
                fontsize=7.0, color="#1b4a7d")

    fig.tight_layout(pad=0.3)
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "fig_llm_feature_pipeline.%s" % ext)
        fig.savefig(p); print("wrote", p)
    plt.close(fig)
    print("requested %d -> kept %d | band hit %d%% vs null %d%%" % (req, kept, hit, null))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else FIGS)
